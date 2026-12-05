"""Improves a model by self-play with clipped PPO (or AWR) and dense multiplayer GAE.

    python -m tmbot.rl --init models/imitation-v2 --out runs/ppo --iterations 5

Each iteration:
1. The current model plays `--games` games, sampling its moves, split across worker processes,
   opponents (itself, the heuristic, league checkpoints) and table sizes (scaled to balance
   decision counts across 2p..5p). Every model decision is logged with its composite value
   estimate and behavior policy log-probability.
2. The logs become shards whose `advantage` is the GAE(`--lam`) estimate against the dense
   multiplayer terminal reward (win share + normalized placement rank + smooth VP margin).
3. The model is fine-tuned with clipped PPO (`--ppo-clip`, plus `--entropy` bonus and optional
   `--value-replay` sliding window of previous iterations' shards for value-head stability), or
   AWR when `--ppo-clip 0`.
4. The new model plays the heuristic (and the starting model under `--league`) greedily from
   every seat, and the result is recorded.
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


def _worker_game_counts(games: int, workers: int, players: Sequence[int]) -> list[int]:
    """Allocates `games` across `workers`, scaling larger tables up to balance decision counts."""
    weights = [1.0 + 0.4 * max(0, players[w % len(players)] - 2) for w in range(workers)]
    total_w = sum(weights)
    counts = [max(1, round(games * w / total_w)) for w in weights]
    # Trim or pad so the total stays close to `games` while keeping every worker active when games >= workers.
    if games < workers:
        return [1 if w < games else 0 for w in range(workers)]
    diff = games - sum(counts)
    idx = 0
    while diff != 0:
        w = idx % workers
        if diff > 0:
            counts[w] += 1
            diff -= 1
        elif counts[w] > 1:
            counts[w] -= 1
            diff += 1
        idx += 1
    return counts


def _worker_drafts(worker: int, sizes: int, opponents: int = 1) -> bool:
    """Whether `worker` plays with the draft under `--draft-mix`.

    Workers take the table sizes in turn, so each size's workers alternate draft and no draft.
    When `opponents` is even, the parity flips after each full pass through the opponents so
    each `(table_size, opponent)` pair sees both draft and no draft.
    """
    round_ = worker // sizes
    if opponents > 0 and opponents % 2 == 0:
        return ((round_ // opponents) + round_) % 2 == 0
    return round_ % 2 == 0


def generate(model_dir: Path, out_dir: Path, games: int, workers: int, first_seed: int, temperature: float,
             opponents: Sequence[str] = OPPONENTS, expansions: str = "corpera", players: Sequence[int] = (2,),
             draft: bool = False, boards: Sequence[str] = ("tharsis",), draft_mix: bool = False) -> list[Path]:
    """Plays `games` games in `workers` processes, cycling through `opponents` and table sizes `players`,
    with the games taking `boards` in turn; returns the logs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = _worker_game_counts(games, workers, players)
    processes, paths = [], []
    seed = first_seed
    for worker, count in enumerate(counts):
        if count <= 0:
            continue
        # Each table size gets an equal share of workers, and its workers face different opponents.
        size = players[worker % len(players)]
        opponent = opponents[(worker // len(players) + worker % len(players)) % len(opponents)]
        use_draft = _worker_drafts(worker, len(players), len(opponents)) if draft_mix else draft
        if opponent.startswith("model:"):
            label = Path(opponent[len("model:"):]).name
        elif opponent.startswith("onnx:"):
            label = "onnx_" + Path(opponent[len("onnx:"):]).name
        else:
            label = opponent.replace(":", "")
        path = out_dir / f"selfplay-{seed:08d}-{label}-{size}p.jsonl.gz"
        processes.append(subprocess.Popen([
            sys.executable, "-m", "tmbot.selfplay", "--model", str(model_dir), "--games", str(count),
            "--seed", str(seed), "--opponent", opponent, "--out", str(path), "--temperature", str(temperature),
            "--expansions", expansions, "--players", str(size), "--boards", ",".join(boards),
            *(["--draft"] if use_draft else []),
        ], stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True))
        paths.append(path)
        seed += count
    for process in processes:
        _, errors = process.communicate()
        if process.returncode != 0:
            raise RuntimeError(f"self-play worker failed:\n{errors}")
    return paths


def evaluate_tables(model_dir: Path, games: int, players: Sequence[int], opponent: str = "heuristic",
                    **table: Any) -> dict[str, float]:
    """`evaluate` at each table size in `players` (in parallel when multiple sizes are given)."""
    if len(players) <= 1:
        size = players[0]
        return evaluate(model_dir, games, opponent=opponent, players=size, **table)
    return _evaluate_parallel(model_dir, games, [(size, opponent, f"_{size}p") for size in players], **table)


def _evaluate_parallel(
    model_dir: Path,
    games: int,
    jobs: Sequence[tuple[int, str, str]],
    expansions: str = "corpera",
    draft: bool = False,
    boards: Sequence[str] = ("tharsis",),
    seed: int | None = None,
) -> dict[str, float]:
    """Runs `(players, opponent, key_suffix)` evaluations concurrently on CPU workers."""
    procs = []
    for size, opponent, suffix in jobs:
        cmd = [
            sys.executable, "-m", "tmbot.play", str(model_dir),
            "--games", str(games), "--opponent", opponent, "--expansions", expansions,
            "--players", str(size), "--boards", ",".join(boards), "--device", "cpu", "--json",
            *(["--seed", str(seed)] if seed is not None else []),
            *(["--draft"] if draft else []),
        ]
        procs.append((suffix, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))
    results: dict[str, float] = {}
    for suffix, proc in procs:
        out, err = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"evaluation worker failed:\n{err}")
        # Take the last JSON line (harness may write summary lines to stdout/stderr).
        metrics = json.loads([line for line in out.splitlines() if line.strip()][-1])
        prefix = "vs_start_" if suffix.startswith("vs_start_") else ""
        tail = suffix[len(prefix):]
        for key, value in metrics.items():
            if prefix and not key.startswith(("win_rate", "margin")):
                continue
            results[f"{prefix}{key}{tail}"] = value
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
        beta: float, temperature: float, eval_games: int, seed: int = SELFPLAY_SEED, lam: float = 0.8,
        normalize: bool = True, league: bool = False, expansions: str = "corpera", players: Sequence[int] = (2,),
        draft: bool = False, boards: Sequence[str] = ("tharsis",), backend: str = "mlx",
        ppo_clip: float = 0.2, entropy_coef: float = 0.01, value_replay: int = 2,
        batch_size: int = 256, lam_long: float | None = None,
        extra_opponents: Sequence[str] = (), draft_mix: bool = False) -> list[dict[str, float]]:
    """Runs the loop. With `league`, earlier checkpoints (plus the start anchor and any
    `extra_opponents`) join the opponents, and each new model is also scored head to head against
    the run's starting model."""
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
    recent_shards: list[Path] = []
    for iteration in range(1, iterations + 1):
        work = out / f"work-{iteration:02d}"
        opponents: list[str] = [*OPPONENTS, *extra_opponents]
        if league:
            # Keep the start anchor plus the two most recent checkpoints to avoid rock-paper-scissors cycling.
            all_past = sorted(out.glob("iter-*"))[:-1]
            past = ([start] + [p for p in all_past[-2:] if p != start]) if all_past else [start]
            opponents = ["self", "heuristic", *extra_opponents, *(f"model:{p}" for p in past)]
        logs = generate(current, work / "raw", games, workers,
                        seed + iteration * 1_000_000, temperature, opponents, expansions, players, draft, boards,
                        draft_mix=draft_mix)
        cards = CardTable.load(current / "cards.json")
        shards = work / "shards"
        build(logs, shards, cards, lam=lam, lam_long=lam_long)
        shutil.copy(current / "cards.json", shards / "cards.json")
        nxt = out / f"iter-{iteration:02d}"
        replay_dirs = recent_shards[-value_replay:] if value_replay > 0 else []
        fine_tune(
            shards, nxt, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, init=current,
            awr_beta=None if ppo_clip > 0 else beta,
            ppo_clip=ppo_clip if ppo_clip > 0 else None,
            entropy_coef=entropy_coef,
            validation=0.05, normalize_advantages=normalize,
            value_only_dirs=replay_dirs,
        )
        recent_shards.append(shards)
        jobs = [(size, "heuristic", "" if len(players) == 1 else f"_{size}p") for size in players]
        if league:
            jobs.extend(
                (size, f"model:{start}", "vs_start_" + ("" if len(players) == 1 else f"_{size}p"))
                for size in players
            )
        metrics = _evaluate_parallel(nxt, eval_games, jobs, **table)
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
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--beta", type=float, default=1.0, help="AWR temperature when --ppo-clip 0")
    parser.add_argument("--ppo-clip", type=float, default=0.2, help="PPO clip epsilon (0 to use AWR instead)")
    parser.add_argument("--entropy", type=float, default=0.01, help="policy entropy bonus coefficient")
    parser.add_argument("--value-replay", type=int, default=2, help="prior iterations used for value-head replay")
    parser.add_argument("--temperature", type=float, default=1.0, help="sampling temperature while playing")
    parser.add_argument("--eval-games", type=int, default=100, help="evaluation seeds, each played from both seats")
    parser.add_argument("--seed", type=int, default=SELFPLAY_SEED,
                        help="seed base for self-play; give each run its own, e.g. 20000000 for a second run")
    parser.add_argument("--lam", type=float, default=0.8,
                        help="GAE lambda: 1 credits every move with the final result, lower credits value changes")
    parser.add_argument("--lam-long", type=float, default=0.0,
                        help="Optional second long-horizon GAE lambda blended 75/25 with --lam (e.g. 0.95)")
    parser.add_argument("--extra-opponents", default="",
                        help="Comma-separated extra opponents for self-play (e.g. engine,engine:3,onnx:ml/models/v2-ppo-full)")
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=True,
                        help="normalize advantages per table size (default: enabled)")
    parser.add_argument("--expansions", default="corpera",
                        help='expansions for self-play and evaluation; one ending in "?" is on in about half the games')
    parser.add_argument("--players", type=lambda text: tuple(int(n) for n in text.split(",")), default=(2,),
                        help="players per game in self-play and evaluation, or several sizes, e.g. 3,4,5")
    parser.add_argument("--draft", action="store_true", help="use the draft variant in self-play and evaluation")
    parser.add_argument("--draft-mix", action="store_true", help="alternate draft and no-draft across self-play workers")
    parser.add_argument("--boards", type=lambda text: tuple(b.strip() for b in text.split(",")), default=("tharsis",),
                        help='boards for self-play and evaluation, e.g. "tharsis,amazonis planitia"')
    parser.add_argument("--league", action="store_true",
                        help="also play recent checkpoints of this run, and score each model against the start")
    parser.add_argument("--backend", choices=("mlx", "torch"), default="mlx", help="what fine-tunes the model")
    args = parser.parse_args()
    extra = tuple(s.strip() for s in args.extra_opponents.split(",") if s.strip())
    lam_long = args.lam_long if args.lam_long > 0 else None
    run(args.init, args.out, args.iterations, args.games, args.workers, args.epochs, args.lr, args.beta,
        args.temperature, args.eval_games, args.seed, args.lam, args.normalize, args.league, args.expansions,
        args.players, args.draft, args.boards, args.backend, args.ppo_clip, args.entropy, args.value_replay,
        args.batch_size, lam_long=lam_long, extra_opponents=extra, draft_mix=args.draft_mix)


if __name__ == "__main__":
    main()
