"""Encoders that turn harness observations and choices into fixed-shape numpy arrays.

States encode to fixed shapes. Choices encode to one row each, so a decision with n choices
gives arrays with n rows; batching pads them (see `tmbot.dataset`).
"""

from __future__ import annotations

import re
import zlib
from typing import Any, Mapping, Sequence

import numpy as np

from tmbot.cards import TAGS, UNITS, CardTable

MAX_PLAYERS = 5
MAX_HAND = 40
MAX_PRELUDES = 4
MAX_TABLEAU = 80
MAX_SPACES = 160
MAX_MILESTONES = 8
MAX_CHOICE_CARDS = 4
KIND_BUCKETS = 4096
NAME_BUCKETS = 256

PHASES = (
    "initial_drafting", "preludes", "ceos", "research", "drafting", "action", "production",
    "solar", "intergeneration", "end",
)
PARTIES = ("Mars First", "Scientists", "Unity", "Kelvinists", "Reds", "Greens")
INPUT_TYPES = (
    "and", "or", "amount", "card", "delegate", "payment", "projectCard", "initialCards", "option", "party",
    "player", "space", "colony", "productionToLose", "aresGlobalParameters", "globalEvent", "policy",
    "resource", "resources", "claimedUndergroundToken", "deltaProject", "deferred",
)
PAYMENT_KEYS = (
    "megacredits", "steel", "titanium", "heat", "plants", "microbes", "floaters", "lunaArchivesScience",
    "spireScience", "seeds", "auroraiData", "graphene", "kuiperAsteroids",
)

TILE_NONE, TILE_GREENERY, TILE_OCEAN, TILE_CITY, TILE_OTHER = range(5)


def bucket(text: str, buckets: int) -> int:
    """Hashes `text` to a stable id in [1, buckets). Id 0 is kept for padding."""
    return 1 + zlib.crc32(text.encode()) % (buckets - 1)


def space_index(space_id: str) -> int:
    """Maps a board space id to an index below `MAX_SPACES`: Mars "05" to 5, Moon "m05" to 105."""
    if space_id.isdigit():
        index = int(space_id)
    elif space_id.startswith("m") and space_id[1:].isdigit():
        index = 100 + int(space_id[1:])
    else:
        index = 100 + bucket(space_id, MAX_SPACES - 100)
    return min(index, MAX_SPACES - 1)


def tile_class(tile: str) -> int:
    if tile == "GREENERY":
        return TILE_GREENERY
    if tile == "OCEAN":
        return TILE_OCEAN
    if "CITY" in tile or tile == "CAPITAL":
        return TILE_CITY
    return TILE_OTHER


def _one_hot(value: str | None, vocabulary: Sequence[str]) -> list[float]:
    return [1.0 if value == v else 0.0 for v in vocabulary]


GLOBAL_FEATURES = 7 + len(PHASES) + len(PARTIES) + 1
PLAYER_FEATURES = 2 + 2 * len(UNITS) + 2 + len(TAGS) + 6


def _player_features(player: Mapping[str, Any]) -> list[float]:
    stock = player["stock"]
    production = player["production"]
    return [
        player["terraformRating"] / 50,
        player["victoryPoints"] / 100,
        *(stock[u] / (50 if u == "megacredits" else 20) for u in UNITS),
        *((production[u] + (5 if u == "megacredits" else 0)) / 20 for u in UNITS),
        player["steelValue"] / 3,
        player["titaniumValue"] / 4,
        *(player["tags"].get(t, 0) / 10 for t in TAGS),
        player["handSize"] / 20,
        1.0 if player["passed"] else 0.0,
        player["colonies"] / 5,
        player["fleetSize"] / 3,
        len(player["tableau"]) / 40,
        1.0,
    ]


class StateEncoder:
    """Encodes an `Observation` (see src/server/harness/Observation.ts) into named fixed-shape arrays."""

    def __init__(self, cards: CardTable) -> None:
        self.cards = cards

    def _ids(self, names: Sequence[str], size: int) -> np.ndarray:
        ids = np.zeros(size, dtype=np.int16)
        for i, name in enumerate(names[:size]):
            ids[i] = self.cards.id(name)
        return ids

    def encode(self, obs: Mapping[str, Any]) -> dict[str, np.ndarray]:
        players = obs["players"][:MAX_PLAYERS]
        seat_of = {p["color"]: i for i, p in enumerate(players)}

        def owner(color: str | None) -> int:
            """0 for nobody, 1 for the observer, 2 and up for opponents in seat order."""
            return 0 if color is None else seat_of.get(color, MAX_PLAYERS - 1) + 1

        globals_ = np.asarray([
            obs["generation"] / 20,
            (obs["temperature"] + 30) / 38,
            obs["oxygen"] / 14,
            obs["oceans"] / 9,
            obs["venus"] / 30,
            obs["deckSize"] / 200,
            len(obs["players"]) / MAX_PLAYERS,
            *_one_hot(obs["phase"], PHASES),
            *_one_hot(obs.get("rulingParty"), PARTIES),
            1.0 if obs.get("rulingParty") is None else 0.0,
        ], dtype=np.float32)

        player_features = np.zeros((MAX_PLAYERS, PLAYER_FEATURES), dtype=np.float32)
        tableau = np.zeros((MAX_PLAYERS, MAX_TABLEAU), dtype=np.int16)
        tableau_resources = np.zeros((MAX_PLAYERS, MAX_TABLEAU), dtype=np.float32)
        for i, player in enumerate(players):
            player_features[i] = _player_features(player)
            for j, card in enumerate(player["tableau"][:MAX_TABLEAU]):
                tableau[i, j] = self.cards.id(card["name"])
                tableau_resources[i, j] = card["resources"] / 5

        board_tile = np.zeros(MAX_SPACES, dtype=np.int8)
        board_owner = np.zeros(MAX_SPACES, dtype=np.int8)
        for tile in obs["board"]:
            index = space_index(tile["space"])
            board_tile[index] = tile_class(tile["tile"])
            board_owner[index] = owner(tile.get("owner"))

        milestones = np.zeros(MAX_MILESTONES, dtype=np.int16)
        milestone_owner = np.zeros(MAX_MILESTONES, dtype=np.int8)
        for i, milestone in enumerate(obs["milestones"][:MAX_MILESTONES]):
            milestones[i] = bucket(milestone["name"], NAME_BUCKETS)
            milestone_owner[i] = owner(milestone.get("claimedBy"))

        awards = np.zeros(MAX_MILESTONES, dtype=np.int16)
        award_owner = np.zeros(MAX_MILESTONES, dtype=np.int8)
        award_scores = np.zeros((MAX_MILESTONES, MAX_PLAYERS), dtype=np.float32)
        for i, award in enumerate(obs["awards"][:MAX_MILESTONES]):
            awards[i] = bucket(award["name"], NAME_BUCKETS)
            award_owner[i] = owner(award.get("fundedBy"))
            scores = award["scores"][:MAX_PLAYERS]
            award_scores[i, :len(scores)] = np.asarray(scores, dtype=np.float32) / 20

        return {
            "globals": globals_,
            "players": player_features,
            "player_mask": (np.arange(MAX_PLAYERS) < len(players)).astype(np.float32),
            "hand": self._ids(obs["hand"], MAX_HAND),
            "preludes": self._ids(obs["preludes"], MAX_PRELUDES),
            "tableau": tableau,
            "tableau_resources": tableau_resources,
            "board_tile": board_tile,
            "board_owner": board_owner,
            "milestones": milestones,
            "milestone_owner": milestone_owner,
            "awards": awards,
            "award_owner": award_owner,
            "award_scores": award_scores,
        }


SPACE_TYPES = ("land", "ocean", "colony", "cove")
SPACE_BONUSES = ("TITANIUM", "STEEL", "PLANT", "DRAW_CARD", "HEAT", "OCEAN")
ADJACENCY = ("ocean", "greenery", "city", "otherTile", "mine", "opponents", "emptyLand")

# Layout of a choice's numeric row, in order.
_PAYMENT = 0
_SCALARS = _PAYMENT + len(PAYMENT_KEYS)  # amount, cards named, deferred, nesting
_TYPE = _SCALARS + 4
_UNITS = _TYPE + len(INPUT_TYPES)
_TARGET = _UNITS + len(UNITS)  # seat of a targeted player relative to the decider, then neutral
_SPACE_TYPE = _TARGET + MAX_PLAYERS + 1
_SPACE_BONUS = _SPACE_TYPE + len(SPACE_TYPES) + 1
_ADJACENCY = _SPACE_BONUS + len(SPACE_BONUSES) + 1
CHOICE_FEATURES = _ADJACENCY + len(ADJACENCY)


def decision_context(decision: Mapping[str, Any]) -> dict[str, Any]:
    """What choice encoding needs from a decision besides the choices: seat order and space facts."""
    observation = decision.get("observation") or {}
    return {
        "colors": [p["color"] for p in observation.get("players", [])],
        "spaces": decision.get("spaces") or {},
    }


def _leaf(response: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    while response is not None and response.get("type") == "or":
        response = response.get("response")
    return response


def _walk(response: Any) -> list[Mapping[str, Any]]:
    """Every response object nested inside `response`, itself included."""
    if not isinstance(response, Mapping):
        return []
    found = [response]
    for key in ("response", "responses"):
        value = response.get(key)
        if isinstance(value, list):
            for item in value:
                found.extend(_walk(item))
        else:
            found.extend(_walk(value))
    return found


def choice_skeleton(label: str, response: Mapping[str, Any] | None) -> str:
    """Describes what kind of move a choice is, without the card, space or amount it names.

    "Play project card > Comet [megacredits:21]" becomes "Play project card|projectCard", and
    "Pass for this generation" stays itself.
    """
    parts = label.split(" > ")
    leaf = _leaf(response)
    leaf_type = "deferred" if leaf is None else str(leaf.get("type"))
    tail = parts[-1] if leaf_type == "option" else leaf_type
    return re.sub(r"\d+", "#", "|".join([*parts[:-1], tail]))


class ChoiceEncoder:
    """Encodes a decision's choices into arrays with one row per choice."""

    def __init__(self, cards: CardTable) -> None:
        self.cards = cards

    def encode(self, choices: Sequence[Mapping[str, Any]], context: Mapping[str, Any] | None = None) -> dict[str, np.ndarray]:
        """Encodes `choices`; `context` (see `decision_context`) adds targeted players and space facts."""
        colors = list((context or {}).get("colors", []))
        spaces = (context or {}).get("spaces", {})
        n = len(choices)
        kind = np.zeros(n, dtype=np.int16)
        cards = np.zeros((n, MAX_CHOICE_CARDS), dtype=np.int16)
        space = np.zeros(n, dtype=np.int16)
        numeric = np.zeros((n, CHOICE_FEATURES), dtype=np.float32)
        for i, choice in enumerate(choices):
            response = choice.get("response")
            kind[i] = bucket(choice_skeleton(choice["label"], response), KIND_BUCKETS)
            names: list[str] = []
            row = numeric[i]
            leaf = _leaf(response)
            leaf_type = "deferred" if leaf is None else leaf.get("type")
            for part in _walk(response):
                kind_of = part.get("type")
                if kind_of == "projectCard":
                    names.append(part["card"])
                if kind_of == "card":
                    names.extend(part["cards"])
                if "payment" in part:
                    for j, key in enumerate(PAYMENT_KEYS):
                        row[j] += part["payment"].get(key, 0) / 20
                if kind_of in ("amount", "deltaProject"):
                    row[len(PAYMENT_KEYS)] += part["amount"] / 20
                if kind_of == "space" and space[i] == 0:
                    space[i] = space_index(part["spaceId"])
                    self._space_facts(row, spaces.get(part["spaceId"]))
                if kind_of in ("resources", "productionToLose"):
                    for j, unit in enumerate(UNITS):
                        row[_UNITS + j] += part["units"][unit] / 5
                if kind_of in ("player", "delegate"):
                    target = part["player"]
                    seat = MAX_PLAYERS if target == "NEUTRAL" else colors.index(target) if target in colors else None
                    if seat is not None:
                        row[_TARGET + min(seat, MAX_PLAYERS)] = 1.0
            for j, name in enumerate(names[:MAX_CHOICE_CARDS]):
                cards[i, j] = self.cards.id(name)
            row[_SCALARS + 1] = len(names) / 10
            row[_SCALARS + 2] = 1.0 if response is None else 0.0
            row[_SCALARS + 3] = len(_walk(response)) / 10
            if leaf_type in INPUT_TYPES:
                row[_TYPE + INPUT_TYPES.index(leaf_type)] = 1.0
        return {"kind": kind, "cards": cards, "space": space, "numeric": numeric}

    @staticmethod
    def _space_facts(row: np.ndarray, facts: Mapping[str, Any] | None) -> None:
        if facts is None:
            return
        kind = facts["type"]
        row[_SPACE_TYPE + (SPACE_TYPES.index(kind) if kind in SPACE_TYPES else len(SPACE_TYPES))] = 1.0
        for bonus in facts["bonus"]:
            j = SPACE_BONUSES.index(bonus) if bonus in SPACE_BONUSES else len(SPACE_BONUSES)
            row[_SPACE_BONUS + j] += 0.5
        for j, key in enumerate(ADJACENCY):
            row[_ADJACENCY + j] = facts["adjacent"][key] / 6


def prompt_id(prompt: str) -> int:
    """A stable id for what a decision asks, with card names and numbers left out."""
    text = re.sub(r"\d+", "#", prompt)
    if text.startswith("cards ") and text.endswith(": pick another"):
        text = "cards: pick another"
    return bucket(text, NAME_BUCKETS)
