"""Hands a seat of an existing game to areobot, using the seat's link.

    python -m tmbot.seat http://localhost:8080/player?id=p1234abcd
    python -m tmbot.seat http://localhost:8080/player?id=p1234abcd --difficulty easy
    python -m tmbot.seat http://localhost:8080/player?id=p1234abcd --release

The link is the one the game page gives each player. The game server must run with TMBOT_MODEL or
TMBOT_URL set. Opening http://localhost:8080/api/tmbot?id=p1234abcd in a browser does the same.
"""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from urllib.parse import parse_qs, urlencode, urlsplit, urlunsplit

DIFFICULTIES = ("easy", "medium", "hard")


def api_url(link: str, release: bool = False, difficulty: str | None = None) -> str:
    """The `api/tmbot` URL for the seat in `link`, on the same server."""
    parts = urlsplit(link)
    ids = parse_qs(parts.query).get("id", [])
    if not ids or not ids[0].startswith("p"):
        raise ValueError(f"not a player link (expected .../player?id=p...): {link}")
    if difficulty is not None and difficulty not in DIFFICULTIES:
        raise ValueError(f"invalid difficulty {difficulty!r}; expected one of {DIFFICULTIES}")
    query: dict[str, str] = {"id": ids[0]}
    if release:
        query["release"] = "true"
    elif difficulty is not None:
        query["difficulty"] = difficulty
    return urlunsplit((parts.scheme or "http", parts.netloc, "/api/tmbot", urlencode(query), ""))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("link", help="the seat's player link")
    parser.add_argument(
        "-d",
        "--difficulty",
        choices=DIFFICULTIES,
        default=None,
        help="bot strength tier (easy, medium, or hard)",
    )
    parser.add_argument("--release", action="store_true", help="give the seat back to a person")
    args = parser.parse_args()
    url = api_url(args.link, release=args.release, difficulty=args.difficulty)
    try:
        with urllib.request.urlopen(url) as response:
            result = json.loads(response.read())
    except urllib.error.HTTPError as error:
        raise SystemExit(f"{error.code}: {error.read().decode(errors='replace')}")
    tier = f" ({result['difficulty']})" if result.get("bot") and result.get("difficulty") else ""
    owner = f"areobot{tier}" if result["bot"] else "a person"
    print(f"{result['player']} ({result['color']}) in game {result['game']} is now played by {owner}.")


if __name__ == "__main__":
    main()
