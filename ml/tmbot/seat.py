"""Hands a seat of an existing game to the bot, using the seat's link.

    python -m tmbot.seat http://localhost:8080/player?id=p1234abcd
    python -m tmbot.seat http://localhost:8080/player?id=p1234abcd --release

The link is the one the game page gives each player. The game server must run with TMBOT_URL
set. Opening http://localhost:8080/api/tmbot?id=p1234abcd in a browser does the same.
"""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from urllib.parse import parse_qs, urlencode, urlsplit, urlunsplit


def api_url(link: str, release: bool = False) -> str:
    """The `api/tmbot` URL for the seat in `link`, on the same server."""
    parts = urlsplit(link)
    ids = parse_qs(parts.query).get("id", [])
    if not ids or not ids[0].startswith("p"):
        raise ValueError(f"not a player link (expected .../player?id=p...): {link}")
    query = {"id": ids[0], **({"release": "true"} if release else {})}
    return urlunsplit((parts.scheme or "http", parts.netloc, "/api/tmbot", urlencode(query), ""))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("link", help="the seat's player link")
    parser.add_argument("--release", action="store_true", help="give the seat back to a person")
    args = parser.parse_args()
    url = api_url(args.link, args.release)
    try:
        with urllib.request.urlopen(url) as response:
            result = json.loads(response.read())
    except urllib.error.HTTPError as error:
        raise SystemExit(f"{error.code}: {error.read().decode(errors='replace')}")
    owner = "the bot" if result["bot"] else "a person"
    print(f"{result['player']} ({result['color']}) in game {result['game']} is now played by {owner}.")


if __name__ == "__main__":
    main()
