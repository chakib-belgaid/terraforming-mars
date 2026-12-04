"""Plays harness games in parallel worker processes and writes their decision logs.

    python -m tmbot.generate --games 2000 --workers 8 --out data/raw

Each worker plays a disjoint range of seeds, so runs are reproducible and logs never overlap.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from tmbot.harness import REPO_ROOT


def generate(
    games: int,
    workers: int,
    out_dir: Path,
    seats: str = "heuristic:4,heuristic:4",
    expansions: str = "corpera",
    first_seed: int = 1,
    draft: bool = False,
    boards: str = "tharsis",
    repo_root: Path = REPO_ROOT,
) -> list[Path]:
    """Plays `games` games split across `workers` processes; returns the log paths."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    per_worker = -(-games // workers)
    processes = []
    paths = []
    for worker in range(workers):
        count = min(per_worker, games - worker * per_worker)
        if count <= 0:
            break
        seed = first_seed + worker * per_worker
        path = out_dir / f"games-{seed:07d}-{seed + count - 1:07d}.jsonl.gz"
        command = [
            "npx", "tsx", "src/server/harness/cli.ts",
            "--games", str(count), "--seed", str(seed), "--seats", seats,
            "--expansions", expansions, "--boards", boards, "--observe", "--log", str(path),
            *(["--draft"] if draft else []),
        ]
        processes.append(subprocess.Popen(command, cwd=repo_root, stderr=subprocess.PIPE, text=True))
        paths.append(path)
    for process in processes:
        _, errors = process.communicate()
        # The CLI exits non-zero when any game was abandoned; the log is still usable.
        if process.returncode not in (0, 1):
            raise RuntimeError(f"harness worker failed:\n{errors}")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seats", default="heuristic:4,heuristic:4")
    parser.add_argument("--expansions", default="corpera")
    parser.add_argument("--boards", default="tharsis")
    parser.add_argument("--draft", action="store_true")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    paths = generate(args.games, args.workers, args.out, args.seats, args.expansions, args.seed, args.draft, args.boards)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
