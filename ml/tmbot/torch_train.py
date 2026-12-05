"""`tmbot.train` in PyTorch: the same losses (imitation, AWR, clipped PPO), schedule, options and
model directories, on CUDA, MPS or the CPU.

    python -m tmbot.torch_train data/shards --out models/imitation --epochs 4
    python -m tmbot.torch_train runs/ppo/work-01/shards --out runs/ppo/iter-01 --init runs/ppo/iter-00 --ppo-clip 0.2

Models it writes play, serve, export to ONNX, and self-play with the MLX code.
Needs the `torch` extra: `uv sync --extra torch`.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from tmbot.cards import CardTable
from tmbot.dataset import DecisionDataset
from tmbot.model import NEG_INF, ModelConfig
from tmbot.torch_model import PolicyValueNet, default_device, load_weights, save, to_torch
from tmbot.train import (
    GRAD_CLIP_NORM, MARGIN_WEIGHT, RANK_WEIGHT, VALUE_WEIGHT, awr_weights, load_train_val_split,
    normalize_advantages_by_players,
)


def _value_losses_from_pred(
    value: torch.Tensor, batch: Mapping[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    value_f = value.float()
    won = F.binary_cross_entropy_with_logits(value_f[:, 0], batch["won"])
    margin = F.mse_loss(value_f[:, 1], batch["margin"] / 20)
    rank_target = batch["rank"] if "rank" in batch else batch["won"]
    rank = F.binary_cross_entropy_with_logits(value_f[:, 2], rank_target)
    return won, margin, rank


def value_only_loss(
    model: PolicyValueNet, batch: Mapping[str, torch.Tensor], amp_enabled: bool = False,
) -> torch.Tensor:
    """Value-head loss computed from state tensors alone, skipping choice attention."""
    device_type = batch["prompt"].device.type
    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp_enabled):
        value = model.forward_value(batch)
    won, margin, rank = _value_losses_from_pred(value, batch)
    return VALUE_WEIGHT * won + MARGIN_WEIGHT * margin + RANK_WEIGHT * rank


def _policy_loss_and_stats(
    logits: torch.Tensor,
    batch: Mapping[str, torch.Tensor],
    ppo_clip: float | None = None,
    entropy_coef: float = 0.0,
    policy_temperature: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if policy_temperature <= 0:
        raise ValueError(f"policy_temperature must be positive, got {policy_temperature}")
    logits_f = logits.float()
    policy_mask = (
        batch["policy_mask"]
        if "policy_mask" in batch
        else torch.ones((logits_f.shape[0],), dtype=torch.float32, device=logits_f.device)
    )
    choice_mask = batch["choice_mask"]
    stats: dict[str, torch.Tensor] = {}

    if ppo_clip is not None and ppo_clip > 0:
        scaled = (
            logits_f
            if policy_temperature == 1.0
            else torch.where(choice_mask > 0, logits_f / policy_temperature, torch.full_like(logits_f, NEG_INF))
        )
        log_probs = F.log_softmax(scaled, dim=-1)
        probs = log_probs.exp() * choice_mask
        entropy = -(probs * torch.where(choice_mask > 0, log_probs, torch.zeros_like(log_probs))).sum(dim=-1)
        idx = torch.arange(logits_f.shape[0], device=logits_f.device)
        logp_new = log_probs[idx, batch["target"].long()]
        log_ratio = (logp_new - batch["logp"]).clamp(-10.0, 10.0)
        ratio = log_ratio.exp()
        adv = batch["advantage"]
        surr1 = ratio * adv
        surr2 = ratio.clamp(1.0 - ppo_clip, 1.0 + ppo_clip) * adv
        per_sample = -torch.minimum(surr1, surr2) - entropy_coef * entropy
        policy = (per_sample * policy_mask).mean()
        with torch.no_grad():
            mask_denom = policy_mask.sum().clamp(min=1.0)
            approx_kl = (ratio - 1.0) - log_ratio
            clipped = ((ratio - 1.0).abs() > ppo_clip).float()
            stats = {
                "kl": (approx_kl * policy_mask).sum() / mask_denom,
                "clip_frac": (clipped * policy_mask).sum() / mask_denom,
                "entropy": (entropy * policy_mask).sum() / mask_denom,
                "ratio": (ratio * policy_mask).sum() / mask_denom,
            }
    else:
        ce = F.cross_entropy(logits_f, batch["target"].long(), reduction="none")
        w = batch["weight"] * policy_mask if "weight" in batch else policy_mask
        denom = w.sum().clamp(min=1e-6) if "weight" in batch else float(logits_f.shape[0])
        policy = (ce * w).sum() / denom
        if entropy_coef > 0:
            log_probs = F.log_softmax(logits_f, dim=-1)
            probs = log_probs.exp() * choice_mask
            entropy = -(probs * torch.where(choice_mask > 0, log_probs, torch.zeros_like(log_probs))).sum(dim=-1)
            policy = policy - entropy_coef * (entropy * policy_mask).mean()
    return policy, stats


def losses(
    model: PolicyValueNet,
    batch: Mapping[str, torch.Tensor],
    ppo_clip: float | None = None,
    entropy_coef: float = 0.0,
    policy_temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Policy, win, margin, and rank losses matching `tmbot.train.losses`."""
    logits, value = model(batch)
    policy, _ = _policy_loss_and_stats(
        logits, batch, ppo_clip=ppo_clip, entropy_coef=entropy_coef, policy_temperature=policy_temperature,
    )
    won, margin, rank = _value_losses_from_pred(value, batch)
    return policy, won, margin, rank


def total_loss(
    model: PolicyValueNet,
    batch: Mapping[str, torch.Tensor],
    ppo_clip: float | None = None,
    entropy_coef: float = 0.0,
    policy_temperature: float = 1.0,
) -> torch.Tensor:
    policy, won, margin, rank = losses(
        model, batch, ppo_clip=ppo_clip, entropy_coef=entropy_coef, policy_temperature=policy_temperature,
    )
    return policy + VALUE_WEIGHT * won + MARGIN_WEIGHT * margin + RANK_WEIGHT * rank


def cosine_decay(steps: int, end_fraction: float):
    """The learning-rate factor of MLX's `cosine_decay`: 1 at step 0, `end_fraction` from step `steps` on."""
    def factor(step: int) -> float:
        decay = 0.5 * (1 + math.cos(math.pi * min(step, steps) / steps))
        return end_fraction + decay * (1 - end_fraction)
    return factor


def _supports_bf16(device: torch.device) -> bool:
    if device.type == "mps":
        return True
    if device.type == "cuda":
        return bool(torch.cuda.is_bf16_supported())
    return False


@torch.no_grad()
def evaluate(
    model: PolicyValueNet,
    data: DecisionDataset,
    device: torch.device,
    batch_size: int = 512,
    amp: bool = False,
) -> dict[str, float]:
    """Policy accuracy and loss, win-prediction accuracy, and the trivial baselines to compare with."""
    model.eval()
    amp_enabled = amp and _supports_bf16(device)
    correct = first = uniform = won_correct = 0.0
    policy_loss = 0.0
    n = len(data)
    for start in range(0, n, batch_size):
        indices = np.arange(start, min(start + batch_size, n))
        raw = data.batch(indices)
        batch = to_torch(raw, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            logits, value = model(batch)
        logits_f = logits.float()
        value_f = value.float()
        ce_sum = F.cross_entropy(logits_f, batch["target"].long(), reduction="sum")
        predicted = logits_f.argmax(dim=-1).cpu().numpy()
        correct += float((predicted == raw["target"]).sum())
        first += float((raw["target"] == 0).sum())
        uniform += float((1 / raw["choice_mask"].sum(axis=1)).sum())
        won_correct += float(((value_f[:, 0].cpu().numpy() > 0) == (raw["won"] > 0.5)).sum())
        policy_loss += float(ce_sum.item())
    model.train()
    return {
        "accuracy": correct / n,
        "policy_loss": policy_loss / n,
        "win_accuracy": won_correct / n,
        "baseline_first": first / n,
        "baseline_uniform": uniform / n,
    }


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
    device: torch.device | str | None = None,
    policy_temperature: float = 1.0,
    amp: bool = True,
) -> dict[str, float]:
    """Trains a model on the shards in `shard_dir` and saves it to `out_dir` after each epoch."""
    device = torch.device(device) if device is not None else default_device()
    amp_enabled = amp and _supports_bf16(device)
    train_data, replay_data, val_data, first_dir = load_train_val_split(shard_dir, validation, value_only_dirs)
    cards = CardTable.load(first_dir / "cards.json")

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if init is not None:
        config = ModelConfig.load(Path(init) / "config.json")
    else:
        config = ModelConfig(n_cards=len(cards), card_features=cards.features.shape[1], dim=dim, hidden=hidden)
    model = PolicyValueNet(config, cards.features)
    if init is not None:
        load_weights(model, Path(init) / "model.safetensors")
    model.to(device).train()

    n_policy_batches = len(train_data) // batch_size
    n_replay_batches = (len(replay_data) // batch_size) if replay_data is not None else 0
    steps = epochs * (n_policy_batches + n_replay_batches)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, cosine_decay(max(steps, 1), 0.05))
    use_ppo = ppo_clip is not None and ppo_clip > 0

    if normalize_advantages and "advantage" in train_data.arrays:
        raw_std = float(train_data.arrays["advantage"].std()) or 1.0
        train_data.arrays["advantage"] = normalize_advantages_by_players(
            train_data.arrays["advantage"], train_data.arrays["state_globals"],
        )
        print(f"normalized advantages per table size (std {raw_std:.4f})")

    params = sum(p.numel() for p in model.parameters())
    replay_note = f", {len(replay_data)} value-replay" if replay_data is not None else ""
    amp_note = " (bf16)" if amp_enabled else ""
    print(f"train {len(train_data)} samples{replay_note}, validate {len(val_data)}, {params / 1e6:.2f}M parameters on {device}{amp_note}")
    step = 0
    started = time.time()
    ppo_init_stats: dict[str, float] = {}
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

        running_loss = torch.zeros((), dtype=torch.float32, device=device)
        kl_sum = torch.zeros((), dtype=torch.float32, device=device)
        clip_sum = torch.zeros((), dtype=torch.float32, device=device)
        ent_sum = torch.zeros((), dtype=torch.float32, device=device)
        ppo_steps = 0

        for p_idx in plan_order:
            is_replay, indices = batch_plan[p_idx]
            optimizer.zero_grad(set_to_none=True)
            if is_replay:
                assert replay_data is not None
                batch = to_torch(replay_data.batch_state_only(indices), device)
                loss = value_only_loss(model, batch, amp_enabled=amp_enabled)
                stats: dict[str, torch.Tensor] = {}
            else:
                raw = train_data.batch(indices)
                if not use_ppo and awr_beta is not None:
                    weights = awr_weights(raw.get("advantage", np.zeros(len(raw["target"]))), awr_beta, 1.0)
                    if weights is not None:
                        raw["weight"] = weights
                batch = to_torch(raw, device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    logits, value = model(batch)
                policy, stats = _policy_loss_and_stats(
                    logits, batch, ppo_clip=ppo_clip if use_ppo else None, entropy_coef=entropy_coef,
                    policy_temperature=policy_temperature,
                )
                won, margin, rank = _value_losses_from_pred(value, batch)
                loss = policy + VALUE_WEIGHT * won + MARGIN_WEIGHT * margin + RANK_WEIGHT * rank
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
            schedule.step()
            running_loss = running_loss + loss.detach()
            if stats:
                if not ppo_init_stats:
                    ppo_init_stats = {
                        "ppo_init_ratio": float(stats["ratio"].item()),
                        "ppo_init_kl": float(stats["kl"].item()),
                        "ppo_init_clip_frac": float(stats["clip_frac"].item()),
                    }
                    print(
                        f"ppo init check: ratio {ppo_init_stats['ppo_init_ratio']:.4f}, "
                        f"kl {ppo_init_stats['ppo_init_kl']:.5f}, clip_frac {ppo_init_stats['ppo_init_clip_frac']:.4f}"
                    )
                kl_sum = kl_sum + stats["kl"]
                clip_sum = clip_sum + stats["clip_frac"]
                ent_sum = ent_sum + stats["entropy"]
                ppo_steps += 1
            step += 1
            if step % log_every == 0:
                print(
                    f"epoch {epoch} step {step}/{steps} loss {float(running_loss.item()) / log_every:.3f} "
                    f"({time.time() - started:.0f}s)"
                )
                running_loss = torch.zeros((), dtype=torch.float32, device=device)
        metrics = evaluate(model, val_data, device, amp=amp_enabled)
        if ppo_steps > 0:
            metrics["ppo_kl"] = float(kl_sum.item()) / ppo_steps
            metrics["ppo_clip_frac"] = float(clip_sum.item()) / ppo_steps
            metrics["ppo_entropy"] = float(ent_sum.item()) / ppo_steps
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
    parser.add_argument("--init", type=Path, help="start from this saved model (from either backend)")
    parser.add_argument("--awr-beta", type=float, help="train by advantage-weighted regression with this temperature")
    parser.add_argument("--ppo-clip", type=float, help="train by clipped PPO with this epsilon (e.g. 0.2)")
    parser.add_argument("--entropy", type=float, default=0.0, help="entropy bonus coefficient")
    parser.add_argument("--policy-temperature", type=float, default=1.0,
                        help="softmax temperature matching self-play logp during PPO")
    parser.add_argument("--normalize", action="store_true", help="normalize advantages per table size")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True,
                        help="use bfloat16 autocast on CUDA/MPS (default: enabled)")
    parser.add_argument("--device", help="cuda, mps or cpu; default: the first available in that order")
    args = parser.parse_args()
    train(args.shards, args.out, args.epochs, args.batch_size, args.lr, dim=args.dim, hidden=args.hidden,
          init=args.init, awr_beta=args.awr_beta, normalize_advantages=args.normalize,
          ppo_clip=args.ppo_clip, entropy_coef=args.entropy, device=args.device,
          policy_temperature=args.policy_temperature, amp=args.amp)


if __name__ == "__main__":
    main()
