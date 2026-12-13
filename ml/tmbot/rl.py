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
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from tmbot.cards import CardTable, refresh_cards
from tmbot.dataset import build
from tmbot.harness import REPO_ROOT
from tmbot.play import EVAL_SEED, evaluate
from tmbot.train import train

SELFPLAY_SEED = 10_000_000
OPPONENTS = ("self", "heuristic", "heuristic:4", "rush")
V4_SIZE_WEIGHTS: dict[int, float] = {2: 1.0, 3: 1.8, 4: 2.0, 5: 1.4}
V4_DRAFT_WEIGHT = 1.6
DEFAULT_V2_ANCHOR = REPO_ROOT / "ml" / "models" / "v2-ppo-val"
ITER_DIR_RE = re.compile(r"^iter-(\d+)$")


@dataclass(frozen=True)
class RolloutJob:
    """One self-play subprocess unit with explicit table size, opponent, draft mode, game count, and seed."""

    players: int
    opponent: str
    draft: bool
    games: int
    seed: int


def _size_weight(size: int) -> float:
    return 1.0 + 0.4 * max(0, size - 2)


def parse_size_weights(text: str) -> dict[int, float]:
    """Parses comma-separated `players:weight` pairs such as `2:1.0,3:1.8,4:2.0,5:1.4`."""
    weights: dict[int, float] = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split(":", 1)
        weights[int(k.strip())] = float(v.strip())
    return weights


def _has_onnx_opponent(opponents: Sequence[str], target: Path) -> bool:
    target_resolved = target.resolve()
    for opp in opponents:
        if opp.startswith("onnx:") and Path(opp[len("onnx:"):]).resolve() == target_resolved:
            return True
    return False


def plan_rollout_jobs(
    games: int,
    workers: int,
    first_seed: int,
    opponents: Sequence[str] = OPPONENTS,
    players: Sequence[int] = (2,),
    draft: bool = False,
    draft_mix: bool = False,
    draft_weight: float = 1.0,
    size_weights: Mapping[int, float] | None = None,
) -> list[RolloutJob]:
    """Allocates `games` cleanly across every `(players, opponent, draft)` cell with balanced quotas.

    - Scales table sizes by `size_weights` (falling back to `_size_weight(size)` for unlisted sizes)
      and multiplies draft cells by `draft_weight`.
    - Under `draft_mix=True` with default `draft_weight=1.0` and `size_weights=None`, preserves exact
      50/50 quotas per `(players, opponent)` cell (differing by at most 1 game).
    - When fewer cells exist than `workers`, subdivides the largest cells so all workers stay busy.
    """
    if games <= 0:
        return []
    draft_modes: tuple[bool, ...] = (True, False) if draft_mix else (draft,)
    # Alternate (True, False) vs (False, True) across (size, opponent) cells so remainder tie-breaks
    # stay 50/50 globally as well as per cell.
    cells: list[tuple[int, str, bool]] = []
    for o_idx, opp in enumerate(opponents):
        for s_idx, size in enumerate(players):
            modes = draft_modes if (s_idx + o_idx) % 2 == 0 else tuple(reversed(draft_modes))
            for d in modes:
                cells.append((size, opp, d))

    if games < len(cells):
        # Small-game case (e.g. smoke tests): span table sizes first, then draft modes, then opponents.
        small_cells: list[tuple[int, str, bool]] = []
        for opp in opponents:
            for d in draft_modes:
                for size in players:
                    small_cells.append((size, opp, d))
        counts = [1] * games
        selected = small_cells[:games]
    else:
        selected = cells
        weights = [
            (size_weights.get(size, _size_weight(size)) if size_weights is not None else _size_weight(size))
            * (draft_weight if d else 1.0)
            for size, _, d in selected
        ]
        total_w = sum(weights)
        rem = games - len(selected)
        exact = [rem * w / total_w for w in weights]
        floors = [int(x) for x in exact]
        leftover = rem - sum(floors)
        order = sorted(range(len(selected)), key=lambda i: (-(exact[i] - floors[i]), i))
        for i in order[:leftover]:
            floors[i] += 1
        counts = [1 + f for f in floors]

    # Subdivide large cells when there are fewer cells than workers so CPUs stay utilized.
    specs: list[list[Any]] = [
        [size, opp, d, count] for (size, opp, d), count in zip(selected, counts) if count > 0
    ]
    target_jobs = min(max(1, workers), games)
    while len(specs) < target_jobs:
        largest = max(range(len(specs)), key=lambda i: (specs[i][3], specs[i][0]))
        if specs[largest][3] < 2:
            break
        size, opp, d, count = specs.pop(largest)
        first_half = count // 2
        specs.append([size, opp, d, first_half])
        specs.append([size, opp, d, count - first_half])

    jobs: list[RolloutJob] = []
    seed = first_seed
    for size, opp, d, count in specs:
        jobs.append(RolloutJob(players=size, opponent=opp, draft=d, games=count, seed=seed))
        seed += count
    return jobs


def rollout_coverage_summary(jobs: Sequence[RolloutJob]) -> dict[str, Any]:
    """Summarizes planned rollout games by `(players, draft)` and by opponent label."""
    by_size_draft: dict[str, int] = {}
    by_opponent: dict[str, int] = {}
    for job in jobs:
        sd_key = f"{job.players}p_{'draft' if job.draft else 'nodraft'}"
        by_size_draft[sd_key] = by_size_draft.get(sd_key, 0) + job.games
        by_opponent[job.opponent] = by_opponent.get(job.opponent, 0) + job.games
    return {
        "total_games": sum(job.games for job in jobs),
        "jobs": len(jobs),
        "by_size_draft": dict(sorted(by_size_draft.items())),
        "by_opponent": dict(sorted(by_opponent.items())),
    }


def _opponent_label(opponent: str) -> str:
    if opponent.startswith("model:"):
        return Path(opponent[len("model:"):]).name
    if opponent.startswith("onnx:"):
        return "onnx_" + Path(opponent[len("onnx:"):]).name
    return opponent.replace(":", "")


def generate(model_dir: Path, out_dir: Path, games: int, workers: int, first_seed: int, temperature: float,
             opponents: Sequence[str] = OPPONENTS, expansions: str = "corpera", players: Sequence[int] = (2,),
             draft: bool = False, boards: Sequence[str] = ("tharsis",), draft_mix: bool = False,
             draft_weight: float = 1.0, size_weights: Mapping[int, float] | None = None) -> list[Path]:
    """Plays `games` games across a pool of up to `workers` processes with balanced `(players, opponent, draft)`
    quotas, with the games taking `boards` in turn; returns the logs in deterministic seed order."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = plan_rollout_jobs(
        games, workers, first_seed, opponents, players, draft, draft_mix,
        draft_weight=draft_weight, size_weights=size_weights,
    )
    summary = rollout_coverage_summary(jobs)
    print(f"rollout plan: {summary}", flush=True)

    path_by_seed: dict[int, Path] = {}
    for job in jobs:
        label = _opponent_label(job.opponent)
        mode = "d" if job.draft else "nd"
        path_by_seed[job.seed] = out_dir / f"selfplay-{job.seed:08d}-{label}-{job.players}p-{mode}.jsonl.gz"

    def _run_job(job: RolloutJob) -> tuple[int, Path]:
        path = path_by_seed[job.seed]
        proc = subprocess.Popen([
            sys.executable, "-m", "tmbot.selfplay", "--model", str(model_dir), "--games", str(job.games),
            "--seed", str(job.seed), "--opponent", job.opponent, "--out", str(path), "--temperature", str(temperature),
            "--expansions", expansions, "--players", str(job.players), "--boards", ",".join(boards),
            *(["--draft"] if job.draft else []),
        ], stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True)
        _, errors = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"self-play worker failed ({job}):\n{errors}")
        return job.seed, path

    # Schedule longest estimated jobs first (LPT) to reduce straggler tail latency.
    launch_order = sorted(jobs, key=lambda j: (-(j.games * j.players), j.seed))
    max_workers = max(1, min(workers, len(launch_order))) if launch_order else 1
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_run_job, job) for job in launch_order]
        try:
            for fut in as_completed(futures):
                fut.result()
        except Exception:
            for fut in futures:
                fut.cancel()
            raise

    return [path_by_seed[job.seed] for job in jobs]


def discover_completed_iterations(out: Path) -> list[int]:
    """Returns sorted iteration indices in `out` that have completed checkpoints on disk."""
    if not out.exists():
        return []
    found: list[int] = []
    for entry in out.iterdir():
        if not entry.is_dir():
            continue
        match = ITER_DIR_RE.match(entry.name)
        if (
            match
            and (entry / "model.safetensors").exists()
            and (entry / "config.json").exists()
            and (entry / "cards.json").exists()
        ):
            found.append(int(match.group(1)))
    return sorted(found)


def _git_commit() -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, check=True, capture_output=True, text=True,
        )
        return res.stdout.strip()
    except Exception:
        return None


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
        if suffix.startswith("vs_start_"):
            prefix = "vs_start_"
        elif suffix.startswith("vs_v2_"):
            prefix = "vs_v2_"
        else:
            prefix = ""
        tail = suffix[len(prefix):]
        for key, value in metrics.items():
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
        extra_opponents: Sequence[str] = (), draft_mix: bool = False,
        resume: bool = False, refresh_cards_on_init: bool = False,
        eval_seed: int = EVAL_SEED, rotate_eval_seeds: bool = False,
        amp: bool = True, include_rush: bool = True, v2_anchor: Path | None = None,
        draft_weight: float = 1.0, size_weights: Mapping[int, float] | None = None) -> list[dict[str, Any]]:
    """Runs the loop. With `league`, earlier checkpoints (plus the start anchor, optional `v2_anchor`,
    and any `extra_opponents`) join the opponents, and each new model is also scored head to head
    against the run's starting model (and `v2_anchor` when present).

    Refuses to overwrite an existing `out` directory unless `resume=True`, in which case training
    continues from the highest completed `iter-NN` checkpoint and recovers prior shard dirs.
    """
    fine_tune = trainer(backend)
    out = Path(out)
    valid_v2_anchor = Path(v2_anchor) if (v2_anchor is not None and (Path(v2_anchor) / "model.onnx").exists()) else None
    history_path = out / "history.jsonl"
    completed = discover_completed_iterations(out)

    if resume:
        if not history_path.exists():
            raise FileNotFoundError(f"cannot resume {out}: missing history.jsonl")
        history = [json.loads(line) for line in history_path.read_text().splitlines() if line.strip()]
        recorded = {int(row["iteration"]) for row in history if "iteration" in row}
        valid_done = sorted(i for i in completed if i in recorded)
        if 0 not in valid_done:
            raise FileNotFoundError(f"cannot resume {out}: missing completed iter-00 in checkpoints and history.jsonl")
        last_done = valid_done[-1]
        start = out / "iter-00"
        current = out / f"iter-{last_done:02d}"
        recent_shards = [
            out / f"work-{i:02d}" / "shards"
            for i in range(1, last_done + 1)
            if (out / f"work-{i:02d}" / "shards").is_dir()
        ]
        start_iter = last_done + 1
        print(f"resuming {out} from iter-{last_done:02d} (target iterations={iterations})", flush=True)
    else:
        if completed or (out / "iter-00").exists() or history_path.exists():
            raise FileExistsError(
                f"{out} already contains training artifacts; pass --resume to continue or pick a new --out"
            )
        out.mkdir(parents=True, exist_ok=True)
        start = out / "iter-00"
        shutil.copytree(init, start)
        if refresh_cards_on_init:
            changed, diff_rows = refresh_cards(start)
            print(f"refresh_cards(iter-00): changed={changed}, diff_rows={diff_rows}", flush=True)
        current = start
        config_record = {
            "init": str(init),
            "iterations": iterations,
            "games": games,
            "workers": workers,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "beta": beta,
            "temperature": temperature,
            "eval_games": eval_games,
            "eval_seed": eval_seed,
            "rotate_eval_seeds": rotate_eval_seeds,
            "seed": seed,
            "lam": lam,
            "lam_long": lam_long,
            "normalize": normalize,
            "league": league,
            "expansions": expansions,
            "players": list(players),
            "draft": draft,
            "draft_mix": draft_mix,
            "draft_weight": draft_weight,
            "size_weights": {str(k): v for k, v in size_weights.items()} if size_weights is not None else None,
            "boards": list(boards),
            "backend": backend,
            "amp": amp if backend == "torch" else False,
            "ppo_clip": ppo_clip,
            "entropy_coef": entropy_coef,
            "value_replay": value_replay,
            "include_rush": include_rush,
            "v2_anchor": str(valid_v2_anchor) if valid_v2_anchor is not None else None,
            "extra_opponents": list(extra_opponents),
            "refresh_cards_on_init": refresh_cards_on_init,
            "cards_sha256": _sha256(start / "cards.json"),
            "git_commit": _git_commit(),
        }
        (out / "run_config.json").write_text(json.dumps(config_record, indent=2) + "\n")
        table = {"expansions": expansions, "draft": draft, "boards": boards, "seed": eval_seed}
        baseline = evaluate_tables(current, eval_games, players, **table)
        print(f"iteration 0 (start): {baseline}", flush=True)
        history = [{"iteration": 0, "eval_seed": eval_seed, **baseline}]
        with history_path.open("a") as f:
            f.write(json.dumps(history[-1]) + "\n")
        recent_shards = []
        start_iter = 1

    policy_temp = temperature if temperature > 0 else 1.0
    for iteration in range(start_iter, iterations + 1):
        work = out / f"work-{iteration:02d}"
        if work.exists():
            # Clean any partial work directory from a previous interrupted attempt at this iteration.
            shutil.rmtree(work)
        opponents: list[str] = [o for o in OPPONENTS if include_rush or o != "rush"] + list(extra_opponents)
        if league:
            # Restrict strictly to checkpoints strictly earlier than `current` (iter-00 .. iter-{iteration-2})
            # so resumed runs never pull stale higher-numbered checkpoints into the league.
            all_past = [
                out / f"iter-{i:02d}"
                for i in range(iteration - 1)
                if (out / f"iter-{i:02d}" / "model.safetensors").exists()
            ]
            past = ([start] + [p for p in all_past[-2:] if p != start]) if all_past else [start]
            opponents = [
                "self",
                "heuristic",
                *(["rush"] if include_rush else []),
                *extra_opponents,
                *(f"model:{p}" for p in past),
            ]
            if valid_v2_anchor is not None and not _has_onnx_opponent(extra_opponents, valid_v2_anchor):
                opponents.append(f"onnx:{valid_v2_anchor}")
        logs = generate(current, work / "raw", games, workers,
                        seed + iteration * 1_000_000, temperature, opponents, expansions, players, draft, boards,
                        draft_mix=draft_mix, draft_weight=draft_weight, size_weights=size_weights)
        cards = CardTable.load(current / "cards.json")
        shards = work / "shards"
        build(logs, shards, cards, lam=lam, lam_long=lam_long)
        shutil.copy(current / "cards.json", shards / "cards.json")
        nxt = out / f"iter-{iteration:02d}"
        if nxt.exists():
            # Clean any partial checkpoint left by an earlier interrupted attempt at this iteration.
            shutil.rmtree(nxt)
        replay_dirs = recent_shards[-value_replay:] if value_replay > 0 else []
        train_kwargs: dict[str, Any] = {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "init": current,
            "awr_beta": None if ppo_clip > 0 else beta,
            "ppo_clip": ppo_clip if ppo_clip > 0 else None,
            "entropy_coef": entropy_coef,
            "validation": 0.05,
            "normalize_advantages": normalize,
            "value_only_dirs": replay_dirs,
            "policy_temperature": policy_temp,
        }
        if backend == "torch":
            train_kwargs["amp"] = amp
        train_metrics = fine_tune(shards, nxt, **train_kwargs)
        recent_shards.append(shards)

        iter_eval_seed = eval_seed + iteration * 10_000 if rotate_eval_seeds else eval_seed
        table = {"expansions": expansions, "draft": draft, "boards": boards, "seed": iter_eval_seed}
        jobs = [(size, "heuristic", "" if len(players) == 1 else f"_{size}p") for size in players]
        if league:
            jobs.extend(
                (size, f"model:{start}", "vs_start_" + ("" if len(players) == 1 else f"_{size}p"))
                for size in players
            )
            if valid_v2_anchor is not None:
                jobs.extend(
                    (size, f"onnx:{valid_v2_anchor}", "vs_v2_" + ("" if len(players) == 1 else f"_{size}p"))
                    for size in players
                )
        metrics = _evaluate_parallel(nxt, eval_games, jobs, **table)
        record: dict[str, Any] = {
            "iteration": iteration,
            "eval_seed": iter_eval_seed,
            **metrics,
            **{f"train_{k}": v for k, v in train_metrics.items() if k.startswith("ppo_") or k in ("win_accuracy", "accuracy")},
        }
        print(f"iteration {iteration}: {record}", flush=True)
        history.append(record)
        with history_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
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
    parser.add_argument("--eval-seed", type=int, default=EVAL_SEED, help="base seed for per-iteration evaluation")
    parser.add_argument("--rotate-eval-seeds", action="store_true",
                        help="advance eval seed by 10,000 per iteration to prevent overfitting selection to fixed seeds")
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
    parser.add_argument("--draft-mix", action="store_true", help="balance draft and no-draft across every (size, opponent)")
    parser.add_argument("--draft-weight", type=float, default=V4_DRAFT_WEIGHT,
                        help="relative rollout weight for draft games under --draft-mix (default: 1.6)")
    parser.add_argument("--size-weights", default="2:1.0,3:1.8,4:2.0,5:1.4",
                        help="comma-separated player-count rollout weights (default: 2:1.0,3:1.8,4:2.0,5:1.4)")
    parser.add_argument("--rush", action=argparse.BooleanOptionalAction, default=True,
                        help="include deterministic TR-rusher opponent in self-play pool (default: enabled)")
    parser.add_argument("--v2-anchor", type=Path, default=None,
                        help="ONNX anchor model directory for --league self-play and vs_v2 eval")
    parser.add_argument("--no-v2-anchor", action="store_true",
                        help="disable the default v2 ONNX anchor in --league mode")
    parser.add_argument("--boards", type=lambda text: tuple(b.strip() for b in text.split(",")), default=("tharsis",),
                        help='boards for self-play and evaluation, e.g. "tharsis,amazonis planitia"')
    parser.add_argument("--league", action="store_true",
                        help="also play recent checkpoints of this run, and score each model against the start")
    parser.add_argument("--backend", choices=("mlx", "torch"), default="mlx", help="what fine-tunes the model")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True,
                        help="use bfloat16 autocast on CUDA/MPS when --backend torch (default: enabled)")
    parser.add_argument("--resume", action="store_true",
                        help="continue an interrupted run in --out from its highest completed checkpoint")
    parser.add_argument("--refresh-cards", action="store_true",
                        help="re-export cards.json into iter-00 after verifying card ID and feature-width alignment")
    args = parser.parse_args()
    extra = tuple(s.strip() for s in args.extra_opponents.split(",") if s.strip())
    lam_long = args.lam_long if args.lam_long > 0 else None
    size_weights = parse_size_weights(args.size_weights) if args.size_weights else None
    if args.no_v2_anchor:
        v2_anchor = None
    elif args.v2_anchor is not None:
        v2_anchor = args.v2_anchor
    elif args.league and (DEFAULT_V2_ANCHOR / "model.onnx").exists():
        v2_anchor = DEFAULT_V2_ANCHOR
    else:
        v2_anchor = None
    run(args.init, args.out, args.iterations, args.games, args.workers, args.epochs, args.lr, args.beta,
        args.temperature, args.eval_games, args.seed, args.lam, args.normalize, args.league, args.expansions,
        args.players, args.draft, args.boards, args.backend, args.ppo_clip, args.entropy, args.value_replay,
        args.batch_size, lam_long=lam_long, extra_opponents=extra, draft_mix=args.draft_mix,
        resume=args.resume, refresh_cards_on_init=args.refresh_cards, eval_seed=args.eval_seed,
        rotate_eval_seeds=args.rotate_eval_seeds, amp=args.amp, include_rush=args.rush,
        v2_anchor=v2_anchor, draft_weight=args.draft_weight, size_weights=size_weights)


if __name__ == "__main__":
    main()
