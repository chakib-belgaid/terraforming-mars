"""Plays games with a model, sampling its moves, and logs every model decision for training.

    python -m tmbot.selfplay --model models/imitation-v2 --games 200 --seed 5000000 \\
        --opponent self --out runs/raw/selfplay.jsonl.gz

Logs use the harness format, with each decision also carrying `value` (the model's composite
expected outcome matching `tmbot.dataset.composite_reward`) and `logp` (the behavior policy's
log-probability of the chosen action at `temperature`, or untempered when `temperature <= 0`).
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import mlx.core as mx
import numpy as np

from tmbot.dataset import composite_reward
from tmbot.encode import ChoiceEncoder, StateEncoder, decision_context, prompt_id
from tmbot.harness import Harness
from tmbot.model import PolicyValueNet, load, to_mx
from tmbot.play import opponent_seat, seatings


def sample_choice(logits: np.ndarray, temperature: float, rng: np.random.Generator) -> tuple[int, float]:
    """Samples a choice from `softmax(logits / temperature)`, or takes the argmax at temperature 0.

    When `temperature > 0`, returns the exact behavior policy log-probability at `temperature` so
    PPO training with matching `policy_temperature` starts at ratio 1 with zero off-policy bias.
    When `temperature <= 0` (greedy), returns the untempered log-probability.
    """
    z = logits - logits.max()
    if temperature <= 0:
        log_probs = z - np.log(np.exp(z).sum())
        choice = int(np.argmax(logits))
        return choice, float(log_probs[choice])
    zt = z / temperature
    log_probs = zt - np.log(np.exp(zt).sum())
    p = np.exp(log_probs)
    p /= p.sum()
    choice = int(rng.choice(len(p), p=p))
    return choice, float(log_probs[choice])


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
        state = self.states.encode(decision["observation"], decision.get("pendingCards"))
        choices = self.choices.encode(decision["choices"], decision_context(decision))
        batch = {f"state_{k}": v[None] for k, v in state.items()}
        batch.update({f"choice_{k}": v[None] for k, v in choices.items()})
        batch["prompt"] = np.asarray([prompt_id(decision["prompt"])], dtype=np.int32)
        batch["choice_mask"] = np.ones((1, len(decision["choices"])), dtype=np.float32)
        logits, value = self.model(to_mx(batch))
        logits = np.array(logits[0], dtype=np.float64)
        win = float(mx.sigmoid(value[0, 0]).item())
        margin = float(value[0, 1].item()) * 20.0
        rank = float(mx.sigmoid(value[0, 2]).item())
        expected_outcome = composite_reward(win, margin, rank)
        choice, logp = sample_choice(logits, self.temperature, self.rng)
        self.log.write(json.dumps({
            "type": "decision", "decision": decision, "choice": choice, "value": expected_outcome, "logp": logp,
        }) + "\n")
        return choice


def play(model_dir: Path, games: int, seed: int, opponent: str, out_path: Path,
         temperature: float = 1.0, expansions: str = "corpera", players: int = 2, draft: bool = False,
         boards: Sequence[str] = ("tharsis",)) -> int:
    """Plays `games` games and writes the log.

    Against another policy, the model takes each seat for an equal share of the games and the
    opponent fills every other seat.
    """
    model, cards = load(model_dir)
    finished = 0
    with gzip.open(out_path, "wt") as log:
        policy = RecordingPolicy(model, StateEncoder(cards), ChoiceEncoder(cards), log, temperature, seed)
        if opponent == "self":
            sessions = [(["stdio"] * players, {seat: policy for seat in range(players)}, games, seed)]
        else:
            other_seat, other_policy = opponent_seat(opponent)
            sessions = []
            first_seed = seed
            for table, (seats, policies, _) in enumerate(seatings(players, other_seat, policy, other_policy)):
                # The remainder goes to the last tables, as the two-seat split always did.
                count = games // players + (1 if table >= players - games % players else 0)
                sessions.append((seats, policies, count, first_seed))
                first_seed += count
        for seats, policies, count, first_seed in sessions:
            if count <= 0:
                continue
            with Harness(seats=seats, games=count, seed=first_seed, expansions=(expansions,), draft=draft,
                         boards=boards, observe=True) as harness:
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
    parser.add_argument("--players", type=int, default=2)
    parser.add_argument("--draft", action="store_true", help="use the draft variant")
    parser.add_argument("--boards", type=lambda text: tuple(b.strip() for b in text.split(",")), default=("tharsis",),
                        help="boards that the seeds take in turn")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu",
                        help="batch-1 inference is usually faster on the CPU when many workers share the GPU")
    args = parser.parse_args()
    mx.set_default_device(mx.cpu if args.device == "cpu" else mx.gpu)
    play(args.model, args.games, args.seed, args.opponent, args.out, args.temperature, args.expansions,
         args.players, args.draft, args.boards)


if __name__ == "__main__":
    main()
