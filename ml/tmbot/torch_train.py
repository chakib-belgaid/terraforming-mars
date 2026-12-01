"""`tmbot.train` in PyTorch: the same losses, schedule, options and model directories, on CUDA, MPS or the CPU.

    python -m tmbot.torch_train data/shards --out models/imitation --epochs 4
    python -m tmbot.torch_train runs/awr/work-01/shards --out runs/awr/iter-01 --init runs/awr/iter-00 --awr-beta 0.5

Models it writes play, serve and self-play with the MLX code, and it fine-tunes models the MLX
code wrote. One difference: PyTorch's AdamW corrects the moments' startup bias and MLX's does not
by default, so the first steps differ slightly. Needs the `torch` extra: `uv sync --extra torch`.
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
from tmbot.train import MARGIN_WEIGHT, VALUE_WEIGHT, awr_weights


def losses(model: PolicyValueNet, batch: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Policy, win and margin losses. The policy loss is weighted by `batch["weight"]` when present."""
    logits, value = model(batch)
    policy = F.cross_entropy(logits, batch["target"], reduction="none")
    if "weight" in batch:
        policy = (policy * batch["weight"]).sum() / batch["weight"].sum().clamp(min=1e-6)
    else:
        policy = policy.mean()
    won = F.binary_cross_entropy_with_logits(value[:, 0], batch["won"])
    margin = F.mse_loss(value[:, 1], batch["margin"] / 20)
    return policy, won, margin


def total_loss(model: PolicyValueNet, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
    policy, won, margin = losses(model, batch)
    return policy + VALUE_WEIGHT * won + MARGIN_WEIGHT * margin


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
        policy, _, _ = losses(model, batch)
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
    device: torch.device | str | None = None,
) -> dict[str, float]:
    """Trains a model on the shards in `shard_dir` and saves it to `out_dir` after each epoch.

    Takes the arguments of `tmbot.train.train`, plus `device` (default: CUDA, then MPS, then the CPU).
    """
    device = torch.device(device) if device is not None else default_device()
    dirs = [Path(shard_dir)] if isinstance(shard_dir, (str, Path)) else [Path(d) for d in shard_dir]
    shard_dir = dirs[0]
    shards = [path for d in dirs for path in sorted(d.glob("shard-*.npz"))]
    held_out = max(1, round(len(shards) * validation)) if len(shards) > 1 else 0
    train_data = DecisionDataset(shards[:len(shards) - held_out] or shards)
    val_data = DecisionDataset(shards[len(shards) - held_out:] or shards)
    cards = CardTable.load(shard_dir / "cards.json")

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

    scale = 1.0
    if normalize_advantages and "advantage" in train_data.arrays:
        scale = float(train_data.arrays["advantage"].std()) or 1.0
        print(f"advantage std {scale:.4f}")
    params = sum(p.numel() for p in model.parameters())
    print(f"train {len(train_data)} samples, validate {len(val_data)}, {params / 1e6:.2f}M parameters on {device}")
    step = 0
    started = time.time()
    for epoch in range(epochs):
        order = rng.permutation(len(train_data))
        running = 0.0
        for start in range(0, len(order) - batch_size + 1, batch_size):
            raw = train_data.batch(order[start:start + batch_size])
            weights = awr_weights(raw.get("advantage", np.zeros(len(raw["target"]))), awr_beta, scale)
            if weights is not None:
                raw["weight"] = weights
            loss = total_loss(model, to_torch(raw, device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            running += loss.item()
            step += 1
            if step % log_every == 0:
                print(f"epoch {epoch} step {step}/{steps} loss {running / log_every:.3f} ({time.time() - started:.0f}s)")
                running = 0.0
        metrics = evaluate(model, val_data, device)
        print(f"epoch {epoch} validation " + ", ".join(f"{k} {v:.3f}" for k, v in metrics.items()))
        save(model, shard_dir / "cards.json", out_dir)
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
    parser.add_argument("--normalize", action="store_true", help="scale advantages to unit standard deviation")
    parser.add_argument("--device", help="cuda, mps or cpu; default: the first available in that order")
    args = parser.parse_args()
    train(args.shards, args.out, args.epochs, args.batch_size, args.lr, dim=args.dim, hidden=args.hidden,
          init=args.init, awr_beta=args.awr_beta, normalize_advantages=args.normalize, device=args.device)


if __name__ == "__main__":
    main()
