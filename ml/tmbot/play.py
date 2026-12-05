"""Plays a trained model in real games and reports how it does against a harness policy.

    python -m tmbot.play models/imitation --games 100 --opponent heuristic
    python -m tmbot.play models/gae-1 --games 100 --opponent model:models/awr-2
    python -m tmbot.play models/exp-1 --players 3 --draft --expansions corpera,prelude,prelude2

The model plays each seed from every seat, so first-player advantage cancels out. Evaluation
seeds start at 1,000,000, away from the seeds used to generate training data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import mlx.core as mx
import numpy as np

from tmbot.cards import CardTable
from tmbot.encode import ChoiceEncoder, StateEncoder, decision_context, prompt_id
from tmbot.harness import Harness
from tmbot.model import PolicyValueNet, load, to_mx

EVAL_SEED = 1_000_000


class ModelPolicy:
    """Picks the choice the model scores highest, or samples with `temperature` > 0."""

    def __init__(self, model: PolicyValueNet, states: StateEncoder, choices: ChoiceEncoder,
                 temperature: float = 0.0, seed: int = 0) -> None:
        self.model = model
        self.states = states
        self.choices = choices
        self.temperature = temperature
        self.rng = np.random.default_rng(seed)

    def logits(self, decision: Mapping[str, Any]) -> np.ndarray:
        state = self.states.encode(decision["observation"], decision.get("pendingCards"))
        choices = self.choices.encode(decision["choices"], decision_context(decision))
        batch = {f"state_{k}": v[None] for k, v in state.items()}
        batch.update({f"choice_{k}": v[None] for k, v in choices.items()})
        batch["prompt"] = np.asarray([prompt_id(decision["prompt"])], dtype=np.int32)
        batch["choice_mask"] = np.ones((1, len(decision["choices"])), dtype=np.float32)
        logits, _ = self.model(to_mx(batch))
        return np.array(logits[0])

    def __call__(self, decision: Mapping[str, Any]) -> int:
        logits = self.logits(decision)
        if self.temperature <= 0:
            return int(np.argmax(logits))
        z = (logits - logits.max()) / self.temperature
        p = np.exp(z) / np.exp(z).sum()
        return int(self.rng.choice(len(p), p=p))


class OnnxModelPolicy:
    """Runs an exported ONNX model (`model.onnx` + `cards.json`), slicing trailing features if older."""

    def __init__(self, model_dir: Path, temperature: float = 0.0, seed: int = 0) -> None:
        import onnxruntime
        opts = onnxruntime.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(
            str(model_dir / "model.onnx"), sess_options=opts, providers=["CPUExecutionProvider"],
        )
        cards = CardTable.load(model_dir / "cards.json")
        self.states = StateEncoder(cards)
        self.choices = ChoiceEncoder(cards)
        self.input_specs = [(inp.name, inp.shape) for inp in self.session.get_inputs()]
        self.temperature = temperature
        self.rng = np.random.default_rng(seed)

    def logits(self, decision: Mapping[str, Any]) -> np.ndarray:
        state = self.states.encode(decision["observation"], decision.get("pendingCards"))
        choices = self.choices.encode(decision["choices"], decision_context(decision))
        batch: dict[str, np.ndarray] = {f"state_{k}": v[None] for k, v in state.items()}
        batch.update({f"choice_{k}": v[None] for k, v in choices.items()})
        batch["prompt"] = np.asarray([prompt_id(decision["prompt"])], dtype=np.int32)
        batch["choice_mask"] = np.ones((1, len(decision["choices"])), dtype=np.float32)
        feed: dict[str, np.ndarray] = {}
        for name, shape in self.input_specs:
            arr = batch[name]
            if np.issubdtype(arr.dtype, np.integer):
                arr = arr.astype(np.int32)
            # Backward-compatible slicing when evaluating an older ONNX model (e.g. v2) with newer encoders.
            slices = tuple(
                slice(0, dim) if isinstance(dim, int) and dim > 0 and arr.shape[axis] > dim else slice(None)
                for axis, dim in enumerate(shape)
            )
            feed[name] = np.ascontiguousarray(arr[slices])
        logits = self.session.run(["logits"], feed)[0]
        return np.array(logits[0])

    def __call__(self, decision: Mapping[str, Any]) -> int:
        logits = self.logits(decision)
        if self.temperature <= 0:
            return int(np.argmax(logits))
        z = (logits - logits.max()) / self.temperature
        p = np.exp(z) / np.exp(z).sum()
        return int(self.rng.choice(len(p), p=p))


def model_policy(model_dir: Path, temperature: float = 0.0, seed: int = 0) -> ModelPolicy:
    model, cards = load(model_dir)
    return ModelPolicy(model, StateEncoder(cards), ChoiceEncoder(cards), temperature, seed)


def opponent_seat(opponent: str) -> tuple[str, Callable[[Mapping[str, Any]], int] | None]:
    """The harness seat for `opponent`, and the policy to drive it when it is a saved model.

    `opponent` is a harness policy such as `heuristic` or `engine`, `model:PATH` for a greedy
    saved model, or `onnx:PATH` for an exported ONNX model (including older versions like v2).
    """
    if opponent.startswith("model:"):
        return "stdio", model_policy(Path(opponent[len("model:"):]))
    if opponent.startswith("onnx:"):
        return "stdio", OnnxModelPolicy(Path(opponent[len("onnx:"):]))
    return opponent, None


def seatings(players: int, other_seat: str, policy: Callable[[Mapping[str, Any]], int],
             other_policy: Callable[[Mapping[str, Any]], int] | None) -> list[tuple[list[str], dict[int, Any], int]]:
    """One table per seat the model can take, with the opponent in every other seat.

    Each table is the harness seats, the Python policy per stdio seat, and the model's seat.
    """
    tables = []
    for model_seat in range(players):
        seats = ["stdio" if seat == model_seat else other_seat for seat in range(players)]
        policies = {model_seat: policy}
        if other_policy is not None:
            policies.update({seat: other_policy for seat in range(players) if seat != model_seat})
        tables.append((seats, policies, model_seat))
    return tables


def evaluate(model_dir: Path, games: int = 100, opponent: str = "heuristic", expansions: str = "corpera",
             seed: int = EVAL_SEED, players: int = 2, draft: bool = False,
             boards: Sequence[str] = ("tharsis",)) -> dict[str, float]:
    """Plays `games` seeds from each seat, the opponent taking every other seat.

    With several `boards`, the seeds take them in turn.

    Returns the model's win share (1 / `players` is parity) and its average VP margin over the best opponent.
    """
    policy = model_policy(model_dir)
    other_seat, other_policy = opponent_seat(opponent)
    wins = margin = played = abandoned = 0.0
    for seats, policies, model_seat in seatings(players, other_seat, policy, other_policy):
        with Harness(seats=seats, games=games, seed=seed, expansions=(expansions,), draft=draft, boards=boards,
                     observe=True) as harness:
            for result in harness.play(policies):
                if not result["finished"]:
                    abandoned += 1
                    continue
                me = result["players"][model_seat]
                best_other = max(p["victoryPoints"] for i, p in enumerate(result["players"]) if i != model_seat)
                played += 1
                wins += 1 / len(result["winners"]) if me["color"] in result["winners"] else 0
                margin += me["victoryPoints"] - best_other
        mx.clear_cache()
    return {"games": played, "win_rate": wins / max(played, 1), "margin": margin / max(played, 1), "abandoned": abandoned}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("--games", type=int, default=100, help="seeds to play; each is played from both seats")
    parser.add_argument("--opponent", default="heuristic", help="a harness policy, or model:PATH for a saved model")
    parser.add_argument("--expansions", default="corpera")
    parser.add_argument("--seed", type=int, default=EVAL_SEED, help="first evaluation seed")
    parser.add_argument("--players", type=int, default=2, help="players per game; the opponent fills every other seat")
    parser.add_argument("--draft", action="store_true", help="use the draft variant")
    parser.add_argument("--boards", type=lambda text: tuple(b.strip() for b in text.split(",")), default=("tharsis",),
                        help='e.g. tharsis, or "tharsis,amazonis planitia" to take them in turn')
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu",
                        help="batch-1 inference is faster and exact on CPU")
    parser.add_argument("--json", action="store_true", help="print metrics as a single JSON line")
    args = parser.parse_args()
    mx.set_default_device(mx.cpu if args.device == "cpu" else mx.gpu)
    metrics = evaluate(args.model, args.games, args.opponent, args.expansions, args.seed, args.players, args.draft,
                       args.boards)
    if args.json:
        print(json.dumps(metrics))
    else:
        print(", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in metrics.items()))


if __name__ == "__main__":
    main()
