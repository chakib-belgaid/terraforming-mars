"""Builds training shards from harness decision logs and loads them back in batches.

Each sample is one decision: the encoded state, the encoded choices, the index chosen, and how
the game ended for the player who decided (win share, VP margin, normalized placement rank,
GAE advantage, and behavior policy log-probability). Choices are stored ragged (all choices of
all samples in one array, with offsets) and padded per batch.

    python -m tmbot.dataset data/raw/*.jsonl.gz --out data/shards
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np

from tmbot.cards import CardTable
from tmbot.encode import ChoiceEncoder, StateEncoder, decision_context, prompt_id

MAX_CHOICES = 256
OUTCOME_KEYS = ("won", "margin", "vp", "rank", "advantage", "logp")


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def composite_reward(won: float, margin: float, rank: float) -> float:
    """Dense multiplayer terminal reward in (0, 1): 70% win share, 20% placement rank, 10% smooth margin."""
    return 0.7 * won + 0.2 * rank + 0.1 * sigmoid(margin / 10.0)


def read_log(path: Path) -> Iterator[dict[str, Any]]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as lines:
        for line in lines:
            if line.strip():
                yield json.loads(line)


def outcomes(result: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """How the game ended for each color: win share, VP margin over the best opponent, VP, and normalized rank."""
    players = result["players"]
    winners = result["winners"]
    n = len(players)
    # Rank by (victoryPoints, megacredits) descending, averaging tied positions into [0, 1].
    keys = [(p["victoryPoints"], p.get("megacredits", 0)) for p in players]
    ranks: list[float] = []
    for k in keys:
        better = sum(1 for other in keys if other > k)
        equal = sum(1 for other in keys if other == k)
        avg_pos = better + (equal - 1) / 2.0  # 0 is best, n - 1 is worst
        ranks.append(1.0 if n <= 1 else 1.0 - avg_pos / (n - 1))

    by_color = {}
    for player, rank in zip(players, ranks):
        others = [p["victoryPoints"] for p in players if p is not player]
        won = 1.0 / len(winners) if player["color"] in winners else 0.0
        by_color[player["color"]] = {
            "won": won,
            "margin": float(player["victoryPoints"] - max(others)) if others else 0.0,
            "vp": float(player["victoryPoints"]),
            "rank": float(won if n <= 1 else rank),
        }
    return by_color


def gae(values: Sequence[float], reward: float, lam: float) -> list[float]:
    """Generalized advantage estimates for one player's decisions in a game, in order.

    `values` are the model's expected outcome estimates at each decision and `reward` is the final
    outcome; there is no discount. `lam` = 1 gives every decision `reward - value`. `lam` = 0 gives
    each decision the change in estimate by the player's next decision.
    """
    advantages = [0.0] * len(values)
    running = 0.0
    for t in reversed(range(len(values))):
        following = reward if t == len(values) - 1 else values[t + 1]
        running = (following - values[t]) + lam * running
        advantages[t] = running
    return advantages


def samples(
    paths: Iterable[Path], lam: float = 1.0, lam_long: float | None = None,
) -> Iterator[tuple[Mapping[str, Any], int, dict[str, float]]]:
    """Yields `(decision, choice, outcome)` for every decision of every finished game in `paths`.

    When the log recorded the model's own outcome estimates (self-play logs), `outcome["advantage"]`
    is the `gae` estimate with `lam` (or a 75/25 blend of `gae(lam)` and `gae(lam_long)` for
    multi-horizon credit assignment) over each player's decisions; otherwise it is 0. Decisions of
    abandoned games, and decisions logged without an observation, are skipped.
    """
    for path in paths:
        pending: dict[str, list[tuple[Mapping[str, Any], int, float | None, float]]] = defaultdict(list)
        undone: set[str] = set()
        for record in read_log(path):
            if record["type"] == "undo":
                game_id = record.get("gameId")
                if isinstance(game_id, str):
                    undone.add(game_id)
                    pending.pop(game_id, None)
            elif record["type"] == "decision":
                decision = record["decision"]
                if decision["gameId"] in undone:
                    continue
                pending[decision["gameId"]].append((
                    decision, record["choice"], record.get("value"), float(record.get("logp", 0.0)),
                ))
            elif record["type"] == "result":
                result = record["result"]
                decisions = pending.pop(result["gameId"], [])
                if result["gameId"] in undone or not result["finished"]:
                    continue
                by_color = outcomes(result)
                advantages = [0.0] * len(decisions)
                for color, outcome in by_color.items():
                    mine = [i for i, (d, _, v, _) in enumerate(decisions) if d["color"] == color and v is not None]
                    reward = composite_reward(outcome["won"], outcome["margin"], outcome["rank"])
                    vals = [decisions[i][2] for i in mine]
                    estimates = gae(vals, reward, lam)
                    if lam_long is not None and lam_long > 0:
                        long_est = gae(vals, reward, lam_long)
                        # Weight 75/25 so higher-variance long-horizon GAE balances ~50/50 by std with short-horizon GAE.
                        estimates = [0.75 * a + 0.25 * b for a, b in zip(estimates, long_est)]
                    for i, advantage in zip(mine, estimates):
                        advantages[i] = advantage
                for (decision, choice, _, logp), advantage in zip(decisions, advantages):
                    if decision.get("observation") is not None:
                        yield decision, choice, {**by_color[decision["color"]], "advantage": advantage, "logp": logp}


class ShardWriter:
    """Encodes samples and writes them to `out_dir` in compressed shards of `shard_size` samples."""

    def __init__(self, out_dir: Path, cards: CardTable, shard_size: int = 20000) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.states = StateEncoder(cards)
        self.choices = ChoiceEncoder(cards)
        self.shard_size = shard_size
        self.paths: list[Path] = []
        self.skipped = 0
        self._reset()

    def _reset(self) -> None:
        self._state: dict[str, list[np.ndarray]] = defaultdict(list)
        self._choice: dict[str, list[np.ndarray]] = defaultdict(list)
        self._counts: list[int] = []
        self._meta: dict[str, list[float]] = defaultdict(list)

    def add(self, decision: Mapping[str, Any], choice: int, outcome: Mapping[str, float]) -> None:
        choices = decision["choices"]
        if len(choices) > MAX_CHOICES or not 0 <= choice < len(choices):
            self.skipped += 1
            return
        for key, value in self.states.encode(decision["observation"], decision.get("pendingCards")).items():
            self._state[key].append(value)
        for key, value in self.choices.encode(choices, decision_context(decision)).items():
            self._choice[key].append(value)
        self._counts.append(len(choices))
        self._meta["target"].append(choice)
        self._meta["prompt"].append(prompt_id(decision["prompt"]))
        for key in OUTCOME_KEYS:
            self._meta[key].append(outcome.get(key, 0.0))
        if len(self._counts) >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self._counts:
            return
        arrays: dict[str, np.ndarray] = {}
        for key, values in self._state.items():
            arrays[f"state_{key}"] = np.stack(values)
        for key, values in self._choice.items():
            arrays[f"choice_{key}"] = np.concatenate(values)
        arrays["choice_offsets"] = np.concatenate([[0], np.cumsum(self._counts)]).astype(np.int64)
        arrays["target"] = np.asarray(self._meta["target"], dtype=np.int16)
        arrays["prompt"] = np.asarray(self._meta["prompt"], dtype=np.int16)
        for key in OUTCOME_KEYS:
            arrays[key] = np.asarray(self._meta[key], dtype=np.float32)
        path = self.out_dir / f"shard-{len(self.paths):05d}.npz"
        np.savez_compressed(path, **arrays)
        self.paths.append(path)
        self._reset()


def build(log_paths: Sequence[Path], out_dir: Path, cards: CardTable, shard_size: int = 20000,
          lam: float = 1.0, lam_long: float | None = None) -> ShardWriter:
    writer = ShardWriter(out_dir, cards, shard_size)
    for decision, choice, outcome in samples(log_paths, lam, lam_long=lam_long):
        writer.add(decision, choice, outcome)
    writer.flush()
    return writer


class DecisionDataset:
    """The samples of one or more shards, loaded into memory, served as padded batches."""

    def __init__(self, shard_paths: Sequence[Path], policy_flags: Sequence[float] | None = None) -> None:
        shards = [dict(np.load(path)) for path in shard_paths]
        if not shards:
            raise ValueError("no shards to load")
        self.arrays: dict[str, np.ndarray] = {}
        for key in shards[0]:
            if key == "choice_offsets":
                continue
            self.arrays[key] = np.concatenate([shard[key] for shard in shards])
        offsets = [shards[0]["choice_offsets"]]
        for shard in shards[1:]:
            offsets.append(shard["choice_offsets"][1:] + offsets[-1][-1])
        self.offsets = np.concatenate(offsets)
        if policy_flags is not None:
            flags = [
                np.full(len(shard["target"]), float(flag), dtype=np.float32)
                for shard, flag in zip(shards, policy_flags)
            ]
            self.arrays["policy_mask"] = np.concatenate(flags)

    def __len__(self) -> int:
        return len(self.offsets) - 1

    @property
    def counts(self) -> np.ndarray:
        """Number of legal choices for each sample."""
        return self.offsets[1:] - self.offsets[:-1]

    def bucketed_batches(
        self,
        batch_size: int,
        rng: np.random.Generator,
        megabatch_mult: int = 16,
    ) -> list[np.ndarray]:
        """Returns shuffled batches grouped by choice count within random megabatches.

        Grouping within megabatches keeps cross-epoch randomness while avoiding padding an entire
        batch to a single outlier decision's choice count.
        """
        n = len(self)
        usable = (n // batch_size) * batch_size
        if usable == 0:
            return []
        order = rng.permutation(n)[:usable]
        counts = self.counts
        mega = max(1, megabatch_mult) * batch_size
        batches: list[np.ndarray] = []
        for start in range(0, usable, mega):
            chunk = order[start:start + mega]
            # Stable sort preserves random order among equal choice counts.
            chunk = chunk[np.argsort(counts[chunk], kind="mergesort")]
            for pos in range(0, len(chunk), batch_size):
                batches.append(chunk[pos:pos + batch_size])
        batch_order = rng.permutation(len(batches))
        return [batches[i] for i in batch_order]

    def batch_state_only(self, indices: Sequence[int]) -> dict[str, np.ndarray]:
        """Gathers state and outcome arrays for `indices`, skipping choice arrays and padding."""
        indices = np.asarray(indices)
        out = {key: value[indices] for key, value in self.arrays.items() if key.startswith("state_")}
        for key in ("prompt", "won", "margin", "vp", "rank"):
            if key in self.arrays:
                out[key] = self.arrays[key][indices]
        return out

    def batch(self, indices: Sequence[int]) -> dict[str, np.ndarray]:
        """Gathers samples `indices`, padding choices to the batch's largest decision.

        `choice_mask` is 1 for real choices and 0 for padding.
        """
        indices = np.asarray(indices)
        out = {key: value[indices] for key, value in self.arrays.items() if key.startswith("state_")}
        for key in ("target", "prompt", "policy_mask", *OUTCOME_KEYS):
            if key in self.arrays:
                out[key] = self.arrays[key][indices]
        counts = self.offsets[indices + 1] - self.offsets[indices]
        width = int(counts.max())
        for key, value in self.arrays.items():
            if not key.startswith("choice_"):
                continue
            padded = np.zeros((len(indices), width, *value.shape[1:]), dtype=value.dtype)
            for row, (start, count) in enumerate(zip(self.offsets[indices], counts)):
                padded[row, :count] = value[start:start + count]
            out[key] = padded
        out["choice_mask"] = (np.arange(width)[None, :] < counts[:, None]).astype(np.float32)
        return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="+", type=Path, help="decision logs from the harness, made with --observe")
    parser.add_argument("--out", type=Path, required=True, help="directory for the shards and cards.json")
    parser.add_argument("--shard-size", type=int, default=20000)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cards = CardTable.export(args.out / "cards.json")
    writer = build(args.logs, args.out, cards, args.shard_size)
    total = sum(len(np.load(p)["target"]) for p in writer.paths)
    print(f"wrote {total} samples in {len(writer.paths)} shards to {args.out} (skipped {writer.skipped})")


if __name__ == "__main__":
    main()
