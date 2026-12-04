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
from tmbot.model import ModelConfig
from tmbot.torch_model import PolicyValueNet, default_device, load_weights, save, to_torch
from tmbot.train import (
    GRAD_CLIP_NORM, MARGIN_WEIGHT, RANK_WEIGHT, VALUE_WEIGHT, awr_weights, load_train_val,
    normalize_advantages_by_players,
)


def losses(
    model: PolicyValueNet,
    batch: Mapping[str, torch.Tensor],
    ppo_clip: float | None = None,
    entropy_coef: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Policy, win, margin, and rank losses matching `tmbot.train.losses`."""
    logits, value = model(batch)
    policy_mask = (
        batch["policy_mask"]
        if "policy_mask" in batch
        else torch.ones((logits.shape[0],), dtype=torch.float32, device=logits.device)
    )
    choice_mask = batch["choice_mask"]

    if ppo_clip is not None and ppo_clip > 0:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp() * choice_mask
        entropy = -(probs * torch.where(choice_mask > 0, log_probs, torch.zeros_like(log_probs))).sum(dim=-1)
        idx = torch.arange(logits.shape[0], device=logits.device)
        logp_new = log_probs[idx, batch["target"].long()]
        ratio = (logp_new - batch["logp"]).clamp(-10.0, 10.0).exp()
        adv = batch["advantage"]
        surr1 = ratio * adv
        surr2 = ratio.clamp(1.0 - ppo_clip, 1.0 + ppo_clip) * adv
        per_sample = -torch.minimum(surr1, surr2) - entropy_coef * entropy
        # Normalize by batch size (not policy_mask.sum()) so adding value-replay shards
        # never amplifies the effective policy learning rate or step variance.
        policy = (per_sample * policy_mask).mean()
    else:
        ce = F.cross_entropy(logits, batch["target"].long(), reduction="none")
        w = batch["weight"] * policy_mask if "weight" in batch else policy_mask
        denom = w.sum().clamp(min=1e-6) if "weight" in batch else float(logits.shape[0])
        policy = (ce * w).sum() / denom
        if entropy_coef > 0:
            log_probs = F.log_softmax(logits, dim=-1)
            probs = log_probs.exp() * choice_mask
            entropy = -(probs * torch.where(choice_mask > 0, log_probs, torch.zeros_like(log_probs))).sum(dim=-1)
            policy = policy - entropy_coef * (entropy * policy_mask).mean()

    won = F.binary_cross_entropy_with_logits(value[:, 0], batch["won"])
    margin = F.mse_loss(value[:, 1], batch["margin"] / 20)
    rank_target = batch["rank"] if "rank" in batch else batch["won"]
    rank = F.binary_cross_entropy_with_logits(value[:, 2], rank_target)
    return policy, won, margin, rank


def total_loss(
    model: PolicyValueNet,
    batch: Mapping[str, torch.Tensor],
    ppo_clip: float | None = None,
    entropy_coef: float = 0.0,
) -> torch.Tensor:
    policy, won, margin, rank = losses(model, batch, ppo_clip=ppo_clip, entropy_coef=entropy_coef)
    return policy + VALUE_WEIGHT * won + MARGIN_WEIGHT * margin + RANK_WEIGHT * rank


def cosine_decay(steps: int, end_fraction: float):
    """The learning-rate factor of MLX's `cosine_decay`: 1 at step 0, `end_fraction` from step `steps` on."""
    def factor(step: int) -> float:
        decay = 0.5 * (1 + math.cos(math.pi * min(step, steps) / steps))
        return end_fraction + decay * (1 - end_fraction)
    return factor


@torch.no_grad()
def evaluate(model: PolicyValueNet, data: DecisionDataset, device: torch.device,
             batch_size: int = 512) -> dict[str, float]:
    """Policy accuracy and loss, win-prediction accuracy, and the trivial baselines to compare with."""
    model.eval()
    correct = first = uniform = won_correct = 0.0
    policy_loss = 0.0
    n = len(data)
    for start in range(0, n, batch_size):
        indices = np.arange(start, min(start + batch_size, n))
        raw = data.batch(indices)
        batch = to_torch(raw, device)
        logits, value = model(batch)
        policy, _, _, _ = losses(model, batch)
        predicted = logits.argmax(dim=-1).cpu().numpy()
        correct += float((predicted == raw["target"]).sum())
        first += float((raw["target"] == 0).sum())
        uniform += float((1 / raw["choice_mask"].sum(axis=1)).sum())
        won_correct += float(((value[:, 0].cpu().numpy() > 0) == (raw["won"] > 0.5)).sum())
        policy_loss += float(policy.item()) * len(indices)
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
) -> dict[str, float]:
    """Trains a model on the shards in `shard_dir` and saves it to `out_dir` after each epoch."""
    device = torch.device(device) if device is not None else default_device()
    train_data, val_data, first_dir = load_train_val(shard_dir, validation, value_only_dirs)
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
    steps = epochs * (len(train_data) // batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, cosine_decay(max(steps, 1), 0.05))
    use_ppo = ppo_clip is not None and ppo_clip > 0

    if normalize_advantages and "advantage" in train_data.arrays:
        if "policy_mask" in train_data.arrays:
            on_pol = train_data.arrays["policy_mask"] > 0.5
            normed = train_data.arrays["advantage"].copy()
            normed[on_pol] = normalize_advantages_by_players(
                train_data.arrays["advantage"][on_pol], train_data.arrays["state_globals"][on_pol],
            )
            train_data.arrays["advantage"] = normed
            raw_std = float(train_data.arrays["advantage"][on_pol].std()) if on_pol.any() else 1.0
        else:
            raw_std = float(train_data.arrays["advantage"].std()) or 1.0
            train_data.arrays["advantage"] = normalize_advantages_by_players(
                train_data.arrays["advantage"], train_data.arrays["state_globals"],
            )
        print(f"normalized advantages per table size (std {raw_std:.4f})")

    params = sum(p.numel() for p in model.parameters())
    print(f"train {len(train_data)} samples, validate {len(val_data)}, {params / 1e6:.2f}M parameters on {device}")
    step = 0
    started = time.time()
    for epoch in range(epochs):
        order = rng.permutation(len(train_data))
        running = 0.0
        for start in range(0, len(order) - batch_size + 1, batch_size):
            raw = train_data.batch(order[start:start + batch_size])
            if not use_ppo and awr_beta is not None:
                weights = awr_weights(raw.get("advantage", np.zeros(len(raw["target"]))), awr_beta, 1.0)
                if weights is not None:
                    raw["weight"] = weights
            loss = total_loss(
                model, to_torch(raw, device), ppo_clip=ppo_clip if use_ppo else None, entropy_coef=entropy_coef,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
            schedule.step()
            running += loss.item()
            step += 1
            if step % log_every == 0:
                print(f"epoch {epoch} step {step}/{steps} loss {running / log_every:.3f} ({time.time() - started:.0f}s)")
                running = 0.0
        metrics = evaluate(model, val_data, device)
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
    parser.add_argument("--normalize", action="store_true", help="normalize advantages per table size")
    parser.add_argument("--device", help="cuda, mps or cpu; default: the first available in that order")
    args = parser.parse_args()
    train(args.shards, args.out, args.epochs, args.batch_size, args.lr, dim=args.dim, hidden=args.hidden,
          init=args.init, awr_beta=args.awr_beta, normalize_advantages=args.normalize,
          ppo_clip=args.ppo_clip, entropy_coef=args.entropy, device=args.device)


if __name__ == "__main__":
    main()
