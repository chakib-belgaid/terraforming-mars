"""Improves a model by self-play with advantage-weighted regression (AWR).

    python -m tmbot.rl --init models/imitation-v2 --out runs/awr --iterations 5

Each iteration:
1. The current model plays `--games` games, sampling its moves, split across worker processes
   and opponents (itself, the heuristic, the jittered heuristic). Every model decision is logged
   with the model's own win estimate.
2. The logs become shards whose `advantage` is the GAE(`--lam`) estimate: with `--lam 1`, the
   game's win share minus that estimate; lower values credit changes in the estimate instead.
3. The model is fine-tuned on them: moves that did better than expected get more weight.
4. The new model plays the heuristic greedily from every seat, and the result is recorded.

`--players 3,4,5` mixes table sizes: workers take the sizes in turn, and each size is evaluated
on its own, with its metrics suffixed `_3p`, `_4p`, ... `--boards "tharsis,amazonis planitia"`
rotates boards game by game, in self-play and in evaluation.

`--backend torch` fine-tunes with PyTorch (CUDA, MPS or the CPU; needs the `torch` extra). Self-play
and evaluation run the model with MLX either way: both backends read and write the same files.

Seeds never repeat across iterations of a run, and never overlap the evaluation seeds. Give each
run its own `--seed` base.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

from tmbot.cards import CardTable
from tmbot.dataset import build
from tmbot.play import evaluate
from tmbot.train import train

SELFPLAY_SEED = 10_000_000
OPPONENTS = ("self", "heuristic", "heuristic:4")


def generate(model_dir: Path, out_dir: Path, games: int, workers: int, first_seed: int, temperature: float,
             opponents: Sequence[str] = OPPONENTS, expansions: str = "corpera", players: Sequence[int] = (2,),
             draft: bool = False, boards: Sequence[str] = ("tharsis",)) -> list[Path]:
    """Plays `games` games in `workers` processes, cycling through `opponents` and table sizes `players`,
    with the games taking `boards` in turn; returns the logs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    per_worker = -(-games // workers)
    processes, paths = [], []
    for worker in range(workers):
        count = min(per_worker, games - worker * per_worker)
        if count <= 0:
            break
        seed = first_seed + worker * per_worker
        # Each table size gets an equal share of workers, and its workers face different opponents.
        size = players[worker % len(players)]
        opponent = opponents[(worker // len(players) + worker % len(players)) % len(opponents)]
        label = Path(opponent[len("model:"):]).name if opponent.startswith("model:") else opponent.replace(":", "")
        path = out_dir / f"selfplay-{seed:08d}-{label}-{size}p.jsonl.gz"
        processes.append(subprocess.Popen([
            sys.executable, "-m", "tmbot.selfplay", "--model", str(model_dir), "--games", str(count),
            "--seed", str(seed), "--opponent", opponent, "--out", str(path), "--temperature", str(temperature),
            "--expansions", expansions, "--players", str(size), "--boards", ",".join(boards),
            *(["--draft"] if draft else []),
        ], stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True))
        paths.append(path)
    for process in processes:
        _, errors = process.communicate()
        if process.returncode != 0:
            raise RuntimeError(f"self-play worker failed:\n{errors}")
    return paths


def evaluate_tables(model_dir: Path, games: int, players: Sequence[int], opponent: str = "heuristic",
                    **table: Any) -> dict[str, float]:
    """`evaluate` at each table size in `players`. With several sizes, each key ends in `_<size>p`."""
    results = {}
    for size in players:
        suffix = "" if len(players) == 1 else f"_{size}p"
        metrics = evaluate(model_dir, games, opponent=opponent, players=size, **table)
        results.update({f"{key}{suffix}": value for key, value in metrics.items()})
    return results


def trainer(backend: str) -> Callable[..., dict[str, float]]:
    """The `train` function of `backend`, "mlx" or "torch"."""
    if backend == "torch":
        # Imported here: PyTorch is an optional extra.
        from tmbot.torch_train import train as torch_train
        return torch_train
    if backend != "mlx":
        raise ValueError(f"unknown backend {backend!r}")
    return train


def run(init: Path, out: Path, iterations: int, games: int, workers: int, epochs: int, learning_rate: float,
        beta: float, temperature: float, eval_games: int, seed: int = SELFPLAY_SEED, lam: float = 1.0,
        normalize: bool = False, league: bool = False, expansions: str = "corpera", players: Sequence[int] = (2,),
        draft: bool = False, boards: Sequence[str] = ("tharsis",), backend: str = "mlx") -> list[dict[str, float]]:
    """Runs the loop. With `league`, earlier checkpoints of this run join the opponents, and each
    new model is also scored head to head against the run's starting model."""
    fine_tune = trainer(backend)
    out.mkdir(parents=True, exist_ok=True)
    history_path = out / "history.jsonl"
    current = out / "iter-00"
    if not current.exists():
        shutil.copytree(init, current)
    history = []
    start = current
    table = {"expansions": expansions, "draft": draft, "boards": boards}
    baseline = evaluate_tables(current, eval_games, players, **table)
    print(f"iteration 0 (start): {baseline}", flush=True)
    history.append({"iteration": 0, **baseline})
    with history_path.open("a") as f:
        f.write(json.dumps(history[-1]) + "\n")
    for iteration in range(1, iterations + 1):
        work = out / f"work-{iteration:02d}"
        opponents: list[str] = list(OPPONENTS)
        if league:
            # The most recent earlier checkpoints, so the model keeps beating its own past styles.
            past = sorted(out.glob("iter-*"))[:-1][-3:] or [start]
            opponents = ["self", "heuristic", *(f"model:{p}" for p in past)]
        logs = generate(current, work / "raw", games, workers,
                        seed + iteration * 1_000_000, temperature, opponents, expansions, players, draft, boards)
        cards = CardTable.load(current / "cards.json")
        shards = work / "shards"
        build(logs, shards, cards, lam=lam)
        shutil.copy(current / "cards.json", shards / "cards.json")
        nxt = out / f"iter-{iteration:02d}"
        fine_tune(shards, nxt, epochs=epochs, learning_rate=learning_rate, init=current, awr_beta=beta,
                  validation=0.05, normalize_advantages=normalize)
        metrics = evaluate_tables(nxt, eval_games, players, **table)
        if league:
            versus_start = evaluate_tables(nxt, eval_games, players, opponent=f"model:{start}", **table)
            metrics.update({f"vs_start_{key}": value for key, value in versus_start.items()
                            if key.startswith(("win_rate", "margin"))})
        print(f"iteration {iteration}: {metrics}", flush=True)
        history.append({"iteration": iteration, **metrics})
        with history_path.open("a") as f:
            f.write(json.dumps(history[-1]) + "\n")
        shutil.rmtree(work / "raw")
        current = nxt
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--init", type=Path, required=True, help="model to start from, e.g. the imitation model")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--games", type=int, default=1800, help="self-play games per iteration")
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--beta", type=float, default=0.5, help="AWR temperature: lower trusts advantages more")
    parser.add_argument("--temperature", type=float, default=1.0, help="sampling temperature while playing")
    parser.add_argument("--eval-games", type=int, default=100, help="evaluation seeds, each played from both seats")
    parser.add_argument("--seed", type=int, default=SELFPLAY_SEED,
                        help="seed base for self-play; give each run its own, e.g. 20000000 for a second run")
    parser.add_argument("--lam", type=float, default=1.0,
                        help="GAE lambda: 1 credits every move with the final result, lower credits value changes")
    parser.add_argument("--normalize", action="store_true", help="scale advantages to unit standard deviation")
    parser.add_argument("--expansions", default="corpera",
                        help='expansions for self-play and evaluation; one ending in "?" is on in about half the games')
    parser.add_argument("--players", type=lambda text: tuple(int(n) for n in text.split(",")), default=(2,),
                        help="players per game in self-play and evaluation, or several sizes, e.g. 3,4,5")
    parser.add_argument("--draft", action="store_true", help="use the draft variant in self-play and evaluation")
    parser.add_argument("--boards", type=lambda text: tuple(b.strip() for b in text.split(",")), default=("tharsis",),
                        help='boards for self-play and evaluation, e.g. "tharsis,amazonis planitia"')
    parser.add_argument("--league", action="store_true",
                        help="also play recent checkpoints of this run, and score each model against the start")
    parser.add_argument("--backend", choices=("mlx", "torch"), default="mlx", help="what fine-tunes the model")
    args = parser.parse_args()
    run(args.init, args.out, args.iterations, args.games, args.workers, args.epochs, args.lr, args.beta,
        args.temperature, args.eval_games, args.seed, args.lam, args.normalize, args.league, args.expansions,
        args.players, args.draft, args.boards, args.backend)


if __name__ == "__main__":
    main()
