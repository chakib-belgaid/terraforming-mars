"""Plays games with a model, sampling its moves, and logs every model decision for training.

    python -m tmbot.selfplay --model models/imitation-v2 --games 200 --seed 5000000 \\
        --opponent self --out runs/raw/selfplay.jsonl.gz

Logs use the harness format, with each decision also carrying `value`: the model's own win
probability at that point, the baseline for advantage-weighted training.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any, Mapping

import mlx.core as mx
import numpy as np

from tmbot.encode import ChoiceEncoder, StateEncoder, decision_context, prompt_id
from tmbot.harness import Harness
from tmbot.model import PolicyValueNet, load, to_mx
from tmbot.play import opponent_seat


class RecordingPolicy:
    """Samples a choice from the model's softmax and writes each decision to `log`."""

    def __init__(self, model: PolicyValueNet, states: StateEncoder, choices: ChoiceEncoder,
                 log: Any, temperature: float = 1.0, seed: int = 0) -> None:
        self.model = model
        self.states = states
        self.choices = choices
        self.log = log
        self.temperature = temperature
        self.rng = np.random.default_rng(seed)

    def __call__(self, decision: Mapping[str, Any]) -> int:
        state = self.states.encode(decision["observation"])
        choices = self.choices.encode(decision["choices"], decision_context(decision))
        batch = {f"state_{k}": v[None] for k, v in state.items()}
        batch.update({f"choice_{k}": v[None] for k, v in choices.items()})
        batch["prompt"] = np.asarray([prompt_id(decision["prompt"])], dtype=np.int32)
        batch["choice_mask"] = np.ones((1, len(decision["choices"])), dtype=np.float32)
        logits, value = self.model(to_mx(batch))
        logits = np.array(logits[0], dtype=np.float64)
        win = float(mx.sigmoid(value[0, 0]).item())
        if self.temperature <= 0:
            choice = int(np.argmax(logits))
        else:
            z = (logits - logits.max()) / self.temperature
            p = np.exp(z) / np.exp(z).sum()
            choice = int(self.rng.choice(len(p), p=p))
        self.log.write(json.dumps({"type": "decision", "decision": decision, "choice": choice, "value": win}) + "\n")
        return choice


def play(model_dir: Path, games: int, seed: int, opponent: str, out_path: Path,
         temperature: float = 1.0, expansions: str = "corpera") -> int:
    """Plays `games` games and writes the log; against another policy the model takes each seat for half."""
    model, cards = load(model_dir)
    finished = 0
    with gzip.open(out_path, "wt") as log:
        policy = RecordingPolicy(model, StateEncoder(cards), ChoiceEncoder(cards), log, temperature, seed)
        if opponent == "self":
            sessions = [(["stdio", "stdio"], {0: policy, 1: policy}, games, seed)]
        else:
            other_seat, other_policy = opponent_seat(opponent)
            half = games // 2
            first = {0: policy} if other_policy is None else {0: policy, 1: other_policy}
            second = {1: policy} if other_policy is None else {1: policy, 0: other_policy}
            sessions = [
                (["stdio", other_seat], first, half, seed),
                ([other_seat, "stdio"], second, games - half, seed + half),
            ]
        for seats, policies, count, first_seed in sessions:
            if count <= 0:
                continue
            with Harness(seats=seats, games=count, seed=first_seed, expansions=(expansions,), observe=True) as harness:
                for result in harness.play(policies):
                    log.write(json.dumps({"type": "result", "result": result}) + "\n")
                    finished += bool(result["finished"])
    return finished


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--opponent", default="self",
                        help="'self', a harness policy such as heuristic:4, or model:PATH for a greedy saved model")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--expansions", default="corpera")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu",
                        help="batch-1 inference is usually faster on the CPU when many workers share the GPU")
    args = parser.parse_args()
    mx.set_default_device(mx.cpu if args.device == "cpu" else mx.gpu)
    play(args.model, args.games, args.seed, args.opponent, args.out, args.temperature, args.expansions)


if __name__ == "__main__":
    main()
