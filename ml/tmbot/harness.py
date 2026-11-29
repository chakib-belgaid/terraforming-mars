"""Drive the Terraforming Mars harness from Python.

The harness runs the real game engine in a Node process. Each decision arrives as a
dict with the prompt, the legal choices, and (with ``observe=True``) the player's full
view of the game. Your policy returns the index of one choice.

Example::

    from tmbot.harness import Harness

    def first_choice(decision):
        return 0

    with Harness(seats=["stdio", "random"], games=10, seed=1) as harness:
        for result in harness.play({0: first_choice}):
            print(result["winners"], [p["victoryPoints"] for p in result["players"]])
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

Decision = dict[str, Any]
Policy = Callable[[Decision], int]

REPO_ROOT = Path(__file__).resolve().parents[2]


class Harness:
    """A running harness process playing ``games`` games, one policy per seat."""

    def __init__(
        self,
        seats: Sequence[str],
        games: int = 1,
        seed: int = 1,
        expansions: Sequence[str] = ("corpera",),
        draft: bool = False,
        boards: Sequence[str] = ("tharsis",),
        observe: bool | str = False,
        repo_root: Path = REPO_ROOT,
    ) -> None:
        if "stdio" not in seats:
            raise ValueError("at least one seat must be 'stdio' to be driven from Python")
        command = [
            "npx", "tsx", "src/server/harness/cli.ts",
            "--games", str(games),
            "--seed", str(seed),
            "--seats", ",".join(seats),
            "--expansions", ",".join(expansions),
            "--boards", ",".join(boards),
        ]
        if draft:
            command.append("--draft")
        if observe == "full":
            command.append("--observe-full")
        elif observe:
            command.append("--observe")
        self._process = subprocess.Popen(
            command,
            cwd=repo_root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def play(self, policies: Mapping[int, Policy]) -> Iterator[dict[str, Any]]:
        """Answers decisions with the policy for their seat and yields each game result as it ends."""
        assert self._process.stdin is not None and self._process.stdout is not None
        for line in self._process.stdout:
            message = json.loads(line)
            kind = message["type"]
            if kind == "decision":
                seat = message["seat"]
                choice = policies[seat](message["decision"])
                self._process.stdin.write(json.dumps({"choice": int(choice)}) + "\n")
                self._process.stdin.flush()
            elif kind == "result":
                yield message["result"]
            elif kind == "done":
                return
        raise RuntimeError(f"harness exited early with code {self._process.wait()}")

    def close(self) -> None:
        if self._process.poll() is None:
            self._process.terminate()
        self._process.wait()

    def __enter__(self) -> "Harness":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


if __name__ == "__main__":
    import random

    rng = random.Random(0)
    with Harness(seats=["stdio", "random"], games=5) as harness:
        for result in harness.play({0: lambda d: rng.randrange(len(d["choices"]))}):
            scores = {p["color"]: p["victoryPoints"] for p in result["players"]}
            print(result["seed"], result["finished"], result["generation"], scores, result["winners"])
