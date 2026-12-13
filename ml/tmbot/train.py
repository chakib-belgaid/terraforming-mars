"""Trains `PolicyValueNet` by imitation, AWR, or clipped PPO, and predicts game outcomes.

    python -m tmbot.train data/shards --out models/imitation --epochs 4
    python -m tmbot.train runs/ppo/work-01/shards --out runs/ppo/iter-01 --init runs/ppo/iter-00 --ppo-clip 0.2

The last shards (about `--validation` of the data) are held out. Shards are built from whole
log files in order, so held-out decisions come from games the model never saw.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_unflatten
import numpy as np

from tmbot.cards import CardTable
from tmbot.dataset import DecisionDataset
from tmbot.encode import MAX_PLAYERS
from tmbot.model import NEG_INF, ModelConfig, PolicyValueNet, save, to_mx

VALUE_WEIGHT = 0.5
MARGIN_WEIGHT = 0.25
RANK_WEIGHT = 0.35
MAX_WEIGHT = 20.0
GRAD_CLIP_NORM = 1.0


def awr_weights(advantage: np.ndarray, beta: float | None, scale: float = 1.0) -> np.ndarray | None:
    """Advantage-weighted regression weights `exp(advantage / (beta * scale))`, capped; None for plain imitation."""
    if beta is None:
        return None
    return np.minimum(np.exp(advantage / (beta * scale)), MAX_WEIGHT).astype(np.float32)


def normalize_advantages_by_players(advantage: np.ndarray, state_globals: np.ndarray) -> np.ndarray:
    """Standardizes advantages to zero mean and unit std separately for each table size (2p..5p)."""
    out = advantage.astype(np.float32, copy=True)
    sizes = np.round(state_globals[:, 6] * MAX_PLAYERS).astype(np.int32)
    for size in np.unique(sizes):
        mask = sizes == size
        if int(mask.sum()) < 2:
            continue
        vals = out[mask]
        std = float(vals.std())
        if std > 1e-6:
            out[mask] = (vals - float(vals.mean())) / std
        else:
            out[mask] = vals - float(vals.mean())
    return out


def _value_losses_from_pred(
    value: mx.array, batch: Mapping[str, mx.array],
) -> tuple[mx.array, mx.array, mx.array]:
    won = nn.losses.binary_cross_entropy(value[:, 0], batch["won"], with_logits=True).mean()
    margin = nn.losses.mse_loss(value[:, 1], batch["margin"] / 20)
    rank_target = batch["rank"] if "rank" in batch else batch["won"]
    rank = nn.losses.binary_cross_entropy(value[:, 2], rank_target, with_logits=True).mean()
    return won, margin, rank


def value_only_loss(model: PolicyValueNet, batch: Mapping[str, mx.array]) -> mx.array:
    """Value-head loss computed from state tensors alone, skipping choice attention."""
    value = model.forward_value(batch)
    won, margin, rank = _value_losses_from_pred(value, batch)
    return VALUE_WEIGHT * won + MARGIN_WEIGHT * margin + RANK_WEIGHT * rank


def _prune_value_only_grads(grads: Mapping[str, Any]) -> Any:
    """Drops policy-only leaves (and deduplicates shared CardEncoder) so MLX AdamW never steps
    unused parameters with stale momentum or extra weight decay on value-only replay batches."""
    flat = dict(nn.utils.tree_flatten(grads))
    for suffix in ("embedding.weight", "project.weight", "project.bias"):
        sk = f"state_encoder.cards.{suffix}"
        ck = f"choice_encoder.cards.{suffix}"
        if sk in flat and ck in flat:
            flat[ck] = flat[ck] + flat.pop(sk)
    kept = [
        (k, v)
        for k, v in flat.items()
        if not (
            k.startswith(("choice_blocks.", "scorer.", "scorer_norm."))
            or (k.startswith("choice_encoder.") and not k.startswith("choice_encoder.cards."))
            or k.startswith((
                "state_encoder.mem_role.",
                "state_encoder.hand_mem_",
                "state_encoder.my_tab_mem_",
                "state_encoder.pending_mem_",
                "state_encoder.board_mem_",
            ))
        )
    ]
    return tree_unflatten(kept)


def _policy_loss_and_stats(
    logits: mx.array,
    batch: Mapping[str, mx.array],
    ppo_clip: float | None = None,
    entropy_coef: float = 0.0,
    policy_temperature: float = 1.0,
) -> tuple[mx.array, dict[str, mx.array]]:
    if policy_temperature <= 0:
        raise ValueError(f"policy_temperature must be positive, got {policy_temperature}")
    policy_mask = batch["policy_mask"] if "policy_mask" in batch else mx.ones((logits.shape[0],), dtype=mx.float32)
    choice_mask = batch["choice_mask"]
    stats: dict[str, mx.array] = {}

    if ppo_clip is not None and ppo_clip > 0:
        scaled = logits if policy_temperature == 1.0 else mx.where(choice_mask > 0, logits / policy_temperature, NEG_INF)
        log_probs = scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)
        probs = mx.exp(log_probs) * choice_mask
        entropy = -(probs * mx.where(choice_mask > 0, log_probs, 0.0)).sum(axis=-1)
        idx = mx.arange(logits.shape[0])
        logp_new = log_probs[idx, batch["target"]]
        log_ratio = mx.clip(logp_new - batch["logp"], -10.0, 10.0)
        ratio = mx.exp(log_ratio)
        adv = batch["advantage"]
        surr1 = ratio * adv
        surr2 = mx.clip(ratio, 1.0 - ppo_clip, 1.0 + ppo_clip) * adv
        per_sample = -mx.minimum(surr1, surr2) - entropy_coef * entropy
        policy = (per_sample * policy_mask).mean()
        mask_denom = mx.maximum(policy_mask.sum(), 1.0)
        approx_kl = (ratio - 1.0) - log_ratio
        clipped = (mx.abs(ratio - 1.0) > ppo_clip).astype(mx.float32)
        stats = {
            "kl": mx.stop_gradient((approx_kl * policy_mask).sum() / mask_denom),
            "clip_frac": mx.stop_gradient((clipped * policy_mask).sum() / mask_denom),
            "entropy": mx.stop_gradient((entropy * policy_mask).sum() / mask_denom),
            "ratio": mx.stop_gradient((ratio * policy_mask).sum() / mask_denom),
        }
    else:
        ce = nn.losses.cross_entropy(logits, batch["target"])
        w = batch["weight"] * policy_mask if "weight" in batch else policy_mask
        denom = mx.maximum(w.sum(), 1e-6) if "weight" in batch else mx.array(float(logits.shape[0]))
        policy = (ce * w).sum() / denom
        if entropy_coef > 0:
            log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            probs = mx.exp(log_probs) * choice_mask
            entropy = -(probs * mx.where(choice_mask > 0, log_probs, 0.0)).sum(axis=-1)
            policy = policy - entropy_coef * (entropy * policy_mask).mean()
    return policy, stats


def losses(
    model: PolicyValueNet,
    batch: Mapping[str, mx.array],
    ppo_clip: float | None = None,
    entropy_coef: float = 0.0,
    policy_temperature: float = 1.0,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Policy, win, margin, and rank losses.

    Supports plain imitation, AWR (`batch["weight"]`), and clipped PPO (`ppo_clip` with
    `batch["advantage"]` and `batch["logp"]`). Optional `batch["policy_mask"]` restricts policy
    updates to on-policy samples while still training the value head on replay samples.
    """
    logits, value = model(batch)
    policy, _ = _policy_loss_and_stats(
        logits, batch, ppo_clip=ppo_clip, entropy_coef=entropy_coef, policy_temperature=policy_temperature,
    )
    won, margin, rank = _value_losses_from_pred(value, batch)
    return policy, won, margin, rank


def total_loss(
    model: PolicyValueNet,
    batch: Mapping[str, mx.array],
    ppo_clip: float | None = None,
    entropy_coef: float = 0.0,
    policy_temperature: float = 1.0,
) -> mx.array:
    policy, won, margin, rank = losses(
        model, batch, ppo_clip=ppo_clip, entropy_coef=entropy_coef, policy_temperature=policy_temperature,
    )
    return policy + VALUE_WEIGHT * won + MARGIN_WEIGHT * margin + RANK_WEIGHT * rank


def evaluate(model: PolicyValueNet, data: DecisionDataset, batch_size: int = 512) -> dict[str, float]:
    """Policy accuracy and loss, win-prediction accuracy, and the trivial baselines to compare with."""
    model.eval()
    correct = first = uniform = won_correct = 0.0
    policy_loss = 0.0
    n = len(data)
    for start in range(0, n, batch_size):
        indices = np.arange(start, min(start + batch_size, n))
        raw = data.batch(indices)
        batch = to_mx(raw)
        logits, value = model(batch)
        ce_sum = nn.losses.cross_entropy(logits, batch["target"]).sum()
        predicted = np.array(mx.argmax(logits, axis=-1))
        correct += float((predicted == raw["target"]).sum())
        first += float((raw["target"] == 0).sum())
        uniform += float((1 / raw["choice_mask"].sum(axis=1)).sum())
        won_correct += float(((np.array(value[:, 0]) > 0) == (raw["won"] > 0.5)).sum())
        policy_loss += float(ce_sum.item())
    model.train()
    return {
        "accuracy": correct / n,
        "policy_loss": policy_loss / n,
        "win_accuracy": won_correct / n,
        "baseline_first": first / n,
        "baseline_uniform": uniform / n,
    }


def load_train_val_split(
    shard_dir: Path | Sequence[Path],
    validation: float,
    value_only_dirs: Sequence[Path] = (),
) -> tuple[DecisionDataset, DecisionDataset | None, DecisionDataset, Path]:
    """Loads on-policy shards, optional separate value-only replay shards, and held-out validation shards."""
    dirs = [Path(shard_dir)] if isinstance(shard_dir, (str, Path)) else [Path(d) for d in shard_dir]
    first_dir = dirs[0]
    shards = [path for d in dirs for path in sorted(d.glob("shard-*.npz"))]
    held_out = max(1, round(len(shards) * validation)) if len(shards) > 1 else 0
    on_policy_shards = shards[:len(shards) - held_out] or shards
    val_shards = shards[len(shards) - held_out:] or shards
    replay_shards = [path for d in value_only_dirs for path in sorted(Path(d).glob("shard-*.npz"))]
    replay_data = DecisionDataset(replay_shards) if replay_shards else None
    return DecisionDataset(on_policy_shards), replay_data, DecisionDataset(val_shards), first_dir


def load_train_val(
    shard_dir: Path | Sequence[Path],
    validation: float,
    value_only_dirs: Sequence[Path] = (),
) -> tuple[DecisionDataset, DecisionDataset, Path]:
    """Loads on-policy shards (splitting the tail for validation) plus optional value-only replay shards."""
    dirs = [Path(shard_dir)] if isinstance(shard_dir, (str, Path)) else [Path(d) for d in shard_dir]
    first_dir = dirs[0]
    shards = [path for d in dirs for path in sorted(d.glob("shard-*.npz"))]
    held_out = max(1, round(len(shards) * validation)) if len(shards) > 1 else 0
    on_policy_shards = shards[:len(shards) - held_out] or shards
    val_shards = shards[len(shards) - held_out:] or shards
    replay_shards = [path for d in value_only_dirs for path in sorted(Path(d).glob("shard-*.npz"))]
    train_shards = [*on_policy_shards, *replay_shards]
    policy_flags = [1.0] * len(on_policy_shards) + [0.0] * len(replay_shards) if replay_shards else None
    return DecisionDataset(train_shards, policy_flags=policy_flags), DecisionDataset(val_shards), first_dir


def train(
    shard_dir: Path | Sequence[Path],
    out_dir: Path,
    epochs: int = 4,
    batch_size: int = 256,
    learning_rate: float = 3e-4,
    validation: float = 0.05,
    dim: int = 128,
    hidden: int = 256,
    seed: int = 0,
    log_every: int = 200,
    init: Path | None = None,
    awr_beta: float | None = None,
    normalize_advantages: bool = False,
    ppo_clip: float | None = None,
    entropy_coef: float = 0.0,
    value_only_dirs: Sequence[Path] = (),
    policy_temperature: float = 1.0,
) -> dict[str, float]:
    """Trains a model on the shards in `shard_dir` and saves it to `out_dir` after each epoch."""
    train_data, replay_data, val_data, first_dir = load_train_val_split(shard_dir, validation, value_only_dirs)
    cards = CardTable.load(first_dir / "cards.json")

    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    if init is not None:
        config = ModelConfig.load(Path(init) / "config.json")
    else:
        config = ModelConfig(n_cards=len(cards), card_features=cards.features.shape[1], dim=dim, hidden=hidden)
    model = PolicyValueNet(config, cards.features)
    if init is not None:
        model.load_weights(str(Path(init) / "model.safetensors"))
    mx.eval(model.parameters())

    n_policy_batches = len(train_data) // batch_size
    n_replay_batches = (len(replay_data) // batch_size) if replay_data is not None else 0
    steps = epochs * (n_policy_batches + n_replay_batches)
    schedule = optim.cosine_decay(learning_rate, max(steps, 1), learning_rate * 0.05)
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=0.01)

    use_ppo = ppo_clip is not None and ppo_clip > 0

    def policy_loss_fn(m: PolicyValueNet, b: Mapping[str, mx.array]) -> tuple[mx.array, dict[str, mx.array]]:
        logits, value = m(b)
        policy, stats = _policy_loss_and_stats(
            logits, b, ppo_clip=ppo_clip if use_ppo else None, entropy_coef=entropy_coef,
            policy_temperature=policy_temperature,
        )
        won, margin, rank = _value_losses_from_pred(value, b)
        return policy + VALUE_WEIGHT * won + MARGIN_WEIGHT * margin + RANK_WEIGHT * rank, stats

    policy_step_fn = nn.value_and_grad(model, policy_loss_fn)
    value_step_fn = nn.value_and_grad(model, value_only_loss)

    if normalize_advantages and "advantage" in train_data.arrays:
        raw_std = float(train_data.arrays["advantage"].std()) or 1.0
        train_data.arrays["advantage"] = normalize_advantages_by_players(
            train_data.arrays["advantage"], train_data.arrays["state_globals"],
        )
        print(f"normalized advantages per table size (std {raw_std:.4f})")

    params = sum(v.size for _, v in nn.utils.tree_flatten(model.trainable_parameters()))
    replay_note = f", {len(replay_data)} value-replay" if replay_data is not None else ""
    print(f"train {len(train_data)} samples{replay_note}, validate {len(val_data)}, {params / 1e6:.2f}M parameters")
    step = 0
    started = time.time()
    ppo_init_stats: dict[str, float] = {}
    last_ppo_stats: dict[str, float] = {}
    metrics: dict[str, float] = {}

    for epoch in range(epochs):
        policy_batches = train_data.bucketed_batches(batch_size, rng)
        batch_plan: list[tuple[bool, np.ndarray]] = [(False, idx) for idx in policy_batches]
        if replay_data is not None and n_replay_batches > 0:
            r_order = rng.permutation(len(replay_data))
            for s in range(0, n_replay_batches * batch_size, batch_size):
                batch_plan.append((True, r_order[s:s + batch_size]))
        plan_order = rng.permutation(len(batch_plan))
        if epoch == 0 and len(policy_batches) > 0:
            # Ensure the very first batch of epoch 0 is on-policy so ppo_init_ratio measures unmodified init weights.
            first_pol = next(i for i, idx in enumerate(plan_order) if not batch_plan[idx][0])
            if first_pol != 0:
                plan_order[0], plan_order[first_pol] = plan_order[first_pol], plan_order[0]

        running = 0.0
        kl_sum = clip_sum = ent_sum = 0.0
        ppo_steps = 0
        for p_idx in plan_order:
            is_replay, indices = batch_plan[p_idx]
            if is_replay:
                assert replay_data is not None
                batch = to_mx(replay_data.batch_state_only(indices))
                loss, grads = value_step_fn(model, batch)
                grads = _prune_value_only_grads(grads)
                stats: dict[str, mx.array] = {}
            else:
                raw = train_data.batch(indices)
                if not use_ppo and awr_beta is not None:
                    weights = awr_weights(raw.get("advantage", np.zeros(len(raw["target"]))), awr_beta, 1.0)
                    if weights is not None:
                        raw["weight"] = weights
                batch = to_mx(raw)
                (loss, stats), grads = policy_step_fn(model, batch)
            grads, _ = optim.clip_grad_norm(grads, max_norm=GRAD_CLIP_NORM)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state, loss, *stats.values())
            running += float(loss.item())
            if stats:
                kl_val = float(stats["kl"].item())
                clip_val = float(stats["clip_frac"].item())
                ent_val = float(stats["entropy"].item())
                if not ppo_init_stats:
                    ppo_init_stats = {
                        "ppo_init_ratio": float(stats["ratio"].item()),
                        "ppo_init_kl": kl_val,
                        "ppo_init_clip_frac": clip_val,
                    }
                    print(
                        f"ppo init check: ratio {ppo_init_stats['ppo_init_ratio']:.4f}, "
                        f"kl {kl_val:.5f}, clip_frac {clip_val:.4f}"
                    )
                kl_sum += kl_val
                clip_sum += clip_val
                ent_sum += ent_val
                ppo_steps += 1
            step += 1
            if step % log_every == 0:
                print(f"epoch {epoch} step {step}/{steps} loss {running / log_every:.3f} ({time.time() - started:.0f}s)")
                running = 0.0
        metrics = evaluate(model, val_data)
        if ppo_steps > 0:
            last_ppo_stats = {
                "ppo_kl": kl_sum / ppo_steps,
                "ppo_clip_frac": clip_sum / ppo_steps,
                "ppo_entropy": ent_sum / ppo_steps,
            }
            metrics.update(last_ppo_stats)
            metrics.update(ppo_init_stats)
        print(f"epoch {epoch} validation " + ", ".join(f"{k} {v:.3f}" for k, v in metrics.items()))
        save(model, first_dir / "cards.json", out_dir)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("shards", type=Path, nargs="+", help="one or more shard directories")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--init", type=Path, help="start from this saved model")
    parser.add_argument("--awr-beta", type=float, help="train by advantage-weighted regression with this temperature")
    parser.add_argument("--ppo-clip", type=float, help="train by clipped PPO with this epsilon (e.g. 0.2)")
    parser.add_argument("--entropy", type=float, default=0.0, help="entropy bonus coefficient")
    parser.add_argument("--policy-temperature", type=float, default=1.0,
                        help="softmax temperature matching self-play logp during PPO")
    parser.add_argument("--normalize", action="store_true", help="normalize advantages per table size")
    args = parser.parse_args()
    train(args.shards, args.out, args.epochs, args.batch_size, args.lr, dim=args.dim, hidden=args.hidden,
          init=args.init, awr_beta=args.awr_beta, normalize_advantages=args.normalize,
          ppo_clip=args.ppo_clip, entropy_coef=args.entropy, policy_temperature=args.policy_temperature)


if __name__ == "__main__":
    main()
