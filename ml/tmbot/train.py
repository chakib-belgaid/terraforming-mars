"""Trains `PolicyValueNet` to imitate the choices in a dataset and to predict game outcomes.

    python -m tmbot.train data/shards --out models/imitation --epochs 4

The last shards (about `--validation` of the data) are held out. Shards are built from whole
log files in order, so held-out decisions come from games the model never saw.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Mapping, Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from tmbot.cards import CardTable
from tmbot.dataset import DecisionDataset
from tmbot.model import ModelConfig, PolicyValueNet, save, to_mx

VALUE_WEIGHT = 0.5
MARGIN_WEIGHT = 0.25


def losses(model: PolicyValueNet, batch: Mapping[str, mx.array]) -> tuple[mx.array, mx.array, mx.array]:
    """Policy, win and margin losses. The policy loss is weighted by `batch["weight"]` when present."""
    logits, value = model(batch)
    policy = nn.losses.cross_entropy(logits, batch["target"])
    if "weight" in batch:
        policy = (policy * batch["weight"]).sum() / mx.maximum(batch["weight"].sum(), 1e-6)
    else:
        policy = policy.mean()
    won = nn.losses.binary_cross_entropy(value[:, 0], batch["won"], with_logits=True).mean()
    margin = nn.losses.mse_loss(value[:, 1], batch["margin"] / 20)
    return policy, won, margin


def total_loss(model: PolicyValueNet, batch: Mapping[str, mx.array]) -> mx.array:
    policy, won, margin = losses(model, batch)
    return policy + VALUE_WEIGHT * won + MARGIN_WEIGHT * margin


MAX_WEIGHT = 20.0


def awr_weights(advantage: np.ndarray, beta: float | None, scale: float = 1.0) -> np.ndarray | None:
    """Advantage-weighted regression weights `exp(advantage / (beta * scale))`, capped; None for plain imitation."""
    if beta is None:
        return None
    return np.minimum(np.exp(advantage / (beta * scale)), MAX_WEIGHT).astype(np.float32)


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
        policy, _, _ = losses(model, batch)
        predicted = np.array(mx.argmax(logits, axis=-1))
        correct += float((predicted == raw["target"]).sum())
        first += float((raw["target"] == 0).sum())
        uniform += float((1 / raw["choice_mask"].sum(axis=1)).sum())
        won_correct += float(((np.array(value[:, 0]) > 0) == (raw["won"] > 0.5)).sum())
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
) -> dict[str, float]:
    """Trains a model on the shards in `shard_dir` and saves it to `out_dir` after each epoch.

    `shard_dir` may be several directories; their shards are pooled, the last directory's last
    shards are held out, and the first directory's `cards.json` is used.

    `init` starts from a saved model instead of random weights. `awr_beta` switches the policy
    loss from imitation to advantage-weighted regression on the shards' `advantage`.
    `normalize_advantages` divides advantages by their standard deviation over the training data,
    so `awr_beta` means the same whatever their scale (small GAE advantages, for instance).
    """
    dirs = [Path(shard_dir)] if isinstance(shard_dir, (str, Path)) else [Path(d) for d in shard_dir]
    shard_dir = dirs[0]
    shards = [path for d in dirs for path in sorted(d.glob("shard-*.npz"))]
    held_out = max(1, round(len(shards) * validation)) if len(shards) > 1 else 0
    train_data = DecisionDataset(shards[:len(shards) - held_out] or shards)
    val_data = DecisionDataset(shards[len(shards) - held_out:] or shards)
    cards = CardTable.load(shard_dir / "cards.json")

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
    steps = epochs * (len(train_data) // batch_size)
    schedule = optim.cosine_decay(learning_rate, max(steps, 1), learning_rate * 0.05)
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=0.01)
    step_fn = nn.value_and_grad(model, total_loss)

    scale = 1.0
    if normalize_advantages and "advantage" in train_data.arrays:
        scale = float(train_data.arrays["advantage"].std()) or 1.0
        print(f"advantage std {scale:.4f}")
    params = sum(v.size for _, v in nn.utils.tree_flatten(model.trainable_parameters()))
    print(f"train {len(train_data)} samples, validate {len(val_data)}, {params / 1e6:.2f}M parameters")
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
            batch = to_mx(raw)
            loss, grads = step_fn(model, batch)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state, loss)
            running += loss.item()
            step += 1
            if step % log_every == 0:
                print(f"epoch {epoch} step {step}/{steps} loss {running / log_every:.3f} ({time.time() - started:.0f}s)")
                running = 0.0
        metrics = evaluate(model, val_data)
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
    parser.add_argument("--init", type=Path, help="start from this saved model")
    parser.add_argument("--awr-beta", type=float, help="train by advantage-weighted regression with this temperature")
    parser.add_argument("--normalize", action="store_true", help="scale advantages to unit standard deviation")
    args = parser.parse_args()
    train(args.shards, args.out, args.epochs, args.batch_size, args.lr, dim=args.dim, hidden=args.hidden,
          init=args.init, awr_beta=args.awr_beta, normalize_advantages=args.normalize)


if __name__ == "__main__":
    main()
