"""Encoders that turn harness observations and choices into fixed-shape numpy arrays.

States encode to fixed shapes with rich per-entity features (players, milestones, awards, colonies,
Turmoil parties, board tiles with board-agnostic coordinates, and pending multi-step card picks).
Choices encode to one row each with lossless disambiguation of parties, colonies, resources,
multi-amount distributions, targeted players, and live milestone/award context.
"""

from __future__ import annotations

import math
import re
import zlib
from typing import Any, Mapping, Sequence

import numpy as np

from tmbot.cards import TAGS, UNITS, CardTable

MAX_PLAYERS = 5
MAX_HAND = 40
MAX_PRELUDES = 4
MAX_PENDING = 12
MAX_TABLEAU = 80
MAX_SPACES = 160
MAX_MILESTONES = 8
MAX_COLONIES = 8
MAX_CHOICE_CARDS = 4
MAX_AMOUNTS = 6
KIND_BUCKETS = 512
NAME_BUCKETS = 256

EXPANSIONS = ("corpera", "prelude", "prelude2", "venus", "colonies", "turmoil", "promo", "draft")
# In the order the models were trained with; boards not listed share the "other" slot.
BOARDS = (
    "Tharsis", "Hellas", "Elysium", "Arabia Terra", "Vastitas Borealis Fan", "Amazonis Planitia",
    "Terra Cimmeria Fan", "Utopia Planitia",
)
# Former names in games recorded before the boards were renamed, as in BOARD_RENAMES of
# src/common/boards/BoardName.ts. Case matters: "vastitas borealis" is now the Fan board.
BOARD_RENAMES = {
    "vastitas borealis novus": "Vastitas Borealis",
    "terra cimmeria novus": "Terra Cimmeria",
    "vastitas borealis nova": "Vastitas Borealis",
    "terra cimmeria nova": "Terra Cimmeria",
    "vastitas borealis": "Vastitas Borealis Fan",
    "amazonis p.": "Amazonis Planitia Fan",
    "t. cimmeria": "Terra Cimmeria Fan",
    "tharsis": "Tharsis",
    "hellas": "Hellas",
    "elysium": "Elysium",
    "utopia planitia": "Utopia Planitia",
    "amazonis planitia": "Amazonis Planitia",
    "arabia terra": "Arabia Terra",
}
PHASES = (
    "initial_drafting", "preludes", "ceos", "research", "drafting", "action", "production",
    "solar", "intergeneration", "end",
)
PARTIES = ("Mars First", "Scientists", "Unity", "Kelvinists", "Reds", "Greens")
COLONIES = (
    "Callisto", "Ceres", "Enceladus", "Europa", "Ganymede", "Io", "Luna", "Miranda", "Pluto", "Titan", "Triton",
    "Iapetus", "Mercury", "Hygiea", "Titania", "Venus", "Leavitt", "Pallas", "Deimos", "Terra", "Kuiper",
    "Leavitt II", "Iapetus II",
)
COLONY_TOKENS = len(COLONIES) + 2  # 0 pad, 1..len(COLONIES) known, len(COLONIES)+1 other

INPUT_TYPES = (
    "and", "or", "amount", "card", "delegate", "payment", "projectCard", "initialCards", "option", "party",
    "player", "space", "colony", "productionToLose", "aresGlobalParameters", "globalEvent", "policy",
    "resource", "resources", "claimedUndergroundToken", "deltaProject", "deferred",
)
PAYMENT_KEYS = (
    "megacredits", "steel", "titanium", "heat", "plants", "microbes", "floaters", "lunaArchivesScience",
    "spireScience", "seeds", "auroraiData", "graphene", "kuiperAsteroids",
)

AWARD_CATEGORIES = (
    "TILE", "PRODUCTION", "STOCK", "TAGS", "CARDS_AND_VP", "RESOURCES_ON_CARDS",
)
AWARD_CATEGORY_INDEX: dict[str, int] = {
    # TILE (0)
    "Landlord": 0, "Cultivator": 0, "Desert Settler": 0, "Estate Dealer": 0, "Cosmic Settler": 0,
    "Constructor": 0, "Entrepreneur": 0, "Founder": 0, "Highlander": 0, "Landscaper": 0,
    "Lunar Magnate": 0, "Metropolist": 0, "Rugged": 0, "Suburbian": 0, "Tourist": 0,
    "Urbanist": 0, "Excavator": 0,
    # PRODUCTION (1)
    "Banker": 1, "Blacksmith": 1, "Botanist": 1, "Manufacturer": 1, "Mogul": 1, "Naturalist": 1,
    # STOCK (2)
    "Thermalist": 2, "Miner": 2, "Industrialist": 2, "Visionary": 2, "Collector": 2,
    # TAGS (3)
    "Scientist": 3, "Space Baron": 3, "Contractor": 3, "Venuphile": 3, "Biologist": 3,
    "Curator": 3, "Electrician": 3, "Full Moon": 3, "Investor": 3, "Kingpin": 3,
    "Physicist": 3, "Traveller": 3, "Voyager": 3,
    # CARDS_AND_VP (4)
    "Benefactor": 4, "Celebrity": 4, "Magnate": 4, "A. Engineer": 4, "A. Manufacturer": 4,
    "Administrator": 4, "Forecaster": 4, "Incorporator": 4, "Innovator": 4, "Politician": 4,
    "Promoter": 4, "T. Politician": 4, "Warmonger": 4,
    # RESOURCES_ON_CARDS (5)
    "Excentric": 5, "Zoologist": 5, "A. Zoologist": 5,
}

TILE_NONE, TILE_GREENERY, TILE_OCEAN, TILE_CITY, TILE_OTHER = range(5)


def bucket(text: str, buckets: int) -> int:
    """Hashes `text` to a stable id in [1, buckets). Id 0 is kept for padding."""
    return 1 + zlib.crc32(text.encode()) % (buckets - 1)


def colony_id(name: str | None) -> int:
    """Maps a colony name to an id in [0, COLONY_TOKENS): 0 pad, 1..N known, N+1 unknown."""
    if not name:
        return 0
    try:
        return COLONIES.index(name) + 1
    except ValueError:
        return len(COLONIES) + 1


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


def _one_hot_with_other(value: str | None, vocabulary: Sequence[str]) -> list[float]:
    if not value:
        return [0.0] * (len(vocabulary) + 1)
    hits = [1.0 if value == v else 0.0 for v in vocabulary]
    hits.append(0.0 if any(hits) else 1.0)
    return hits


def _lead(scores: Sequence[float]) -> float:
    if not scores:
        return 0.0
    mine = float(scores[0])
    best_other = max((float(s) for s in scores[1:]), default=0.0)
    return mine - best_other


BOARD_OFFSET = (
    7 + 7 + len(EXPANSIONS) + len(PHASES) + (len(PARTIES) + 1) + (len(PARTIES) + 1) + (MAX_PLAYERS + 2) + 6
)
MAP_SUMMARY_OFFSET = BOARD_OFFSET + (len(BOARDS) + 1)
ENDGAME_OFFSET = MAP_SUMMARY_OFFSET + 11
GLOBAL_FEATURES = ENDGAME_OFFSET + 7
PLAYER_FEATURES = 2 + 2 * len(UNITS) + 2 + len(TAGS) + 7 + 6 + 3
MILESTONE_FEATURES = MAX_PLAYERS + 3
AWARD_V4_STATE_OFFSET = MAX_PLAYERS + 3
AWARD_FEATURES = AWARD_V4_STATE_OFFSET + 9 + len(AWARD_CATEGORIES)
COLONY_FEATURES = MAX_PLAYERS + 4
PARTY_FEATURES = 9


def _estimate_gens_left_by_players(obs: Mapping[str, Any]) -> float:
    if not obs or "temperature" not in obs:
        return 0.0
    max_temp = obs.get("maxTemperature", 8)
    max_ox = obs.get("maxOxygen", 14)
    max_oc = obs.get("maxOceans", 9)
    steps_left_temp = max(0.0, (max_temp - obs["temperature"]) / 2.0)
    steps_left_ox = max(0.0, float(max_ox - obs["oxygen"]))
    steps_left_oc = max(0.0, float(max_oc - obs["oceans"]))
    total_steps_left = steps_left_temp + steps_left_ox + steps_left_oc
    if total_steps_left == 0.0:
        return 0.0
    total_max_steps = (max_temp + 30) / 2.0 + max_ox + max_oc
    steps_done = max(0.0, total_max_steps - total_steps_left)
    n_players = max(len(obs.get("players") or ()), 1)
    rate = max(float(2 * n_players), steps_done / max(obs["generation"] - 1, 1))
    return min(15.0, max(1.0, float(math.ceil(total_steps_left / rate))))


def _award_growth_rate(award_name: str, player: Mapping[str, Any]) -> float:
    prod = player["production"]
    income = max(0.0, float(player["terraformRating"] + prod["megacredits"]))
    play_velocity = min(4.0, income / 20.0 + min(float(player["handSize"]), 8.0) * 0.15)
    if award_name == "Thermalist":
        return max(0.0, float(prod["heat"])) + max(0.0, float(prod["energy"]))
    if award_name == "Miner":
        return max(0.0, float(prod["steel"])) + max(0.0, float(prod["titanium"]))
    if award_name == "Industrialist":
        return max(0.0, float(prod["steel"])) + max(0.0, float(prod["energy"]))
    if award_name == "Cultivator":
        return max(0.0, float(prod["plants"])) / 8.0
    if award_name == "Excentric":
        return float(
            (player.get("animalTargets") or 0)
            + (player.get("microbeTargets") or 0)
            + (player.get("floaterTargets") or 0)
        )
    if award_name == "Zoologist":
        return float(player.get("animalTargets") or 0)
    if award_name == "A. Zoologist":
        return float((player.get("animalTargets") or 0) + (player.get("microbeTargets") or 0))
    if award_name == "Benefactor":
        return 1.5 + max(0.0, float(prod["plants"])) / 8.0 + max(0.0, float(prod["heat"] + prod["energy"])) / 8.0
    if award_name == "Banker":
        return income / 25.0
    if award_name == "Visionary":
        return min(4.0, income / 15.0)
    cat = AWARD_CATEGORY_INDEX.get(award_name)
    if cat == 0:
        return max(0.0, float(prod["plants"])) / 8.0 + income / 25.0
    if cat == 1:
        return income / 30.0
    return play_velocity * 0.5


def _award_v4_stats(
    award_name: str,
    scores: Sequence[float],
    players: Sequence[Mapping[str, Any]],
    colors: Sequence[str],
    est_gens_left_p: float,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    my_score = float(scores[0])
    opp_scores = sorted((float(s) for s in scores[1:]), reverse=True)
    best_opp = opp_scores[0] if opp_scores else 0.0
    lead = my_score - best_opp
    n_players = len(players) if players else (len(colors) if colors else len(scores))
    is_2p = 1.0 if n_players == 2 else 0.0
    denom_score = max(abs(my_score), abs(best_opp), 1.0)
    rel_lead = lead / denom_score
    is_tied = 1.0 if lead == 0.0 else 0.0
    second_place_margin = (my_score - opp_scores[1]) if (n_players >= 3 and len(opp_scores) >= 2) else 0.0
    denom_gens = max(est_gens_left_p, 1.0)
    lead_per_gen_left = max(-2.0, min(2.0, lead / (denom_gens * 10.0)))
    my_rate = 0.0
    opp_max_rate = 0.0
    if players:
        my_rate = _award_growth_rate(award_name, players[0])
        if len(players) > 1:
            opp_max_rate = max(_award_growth_rate(award_name, p) for p in players[1:])
    projected_lead = lead + (my_rate - opp_max_rate) * est_gens_left_p
    is_projected_leading = 1.0 if projected_lead > 0.0 else 0.0
    return (
        rel_lead,
        is_tied,
        is_2p,
        second_place_margin,
        lead_per_gen_left,
        my_rate,
        opp_max_rate,
        projected_lead,
        is_projected_leading,
    )


def _player_budget_stats(player: Mapping[str, Any], est_gens_left_p: float) -> tuple[float, float, float, float, float]:
    stock = player["stock"]
    prod = player["production"]
    purchasing_power = (
        max(0.0, float(stock["megacredits"]))
        + max(0.0, float(stock["steel"])) * float(player["steelValue"])
        + max(0.0, float(stock["titanium"])) * float(player["titaniumValue"])
    )
    income_per_gen = max(0.0, float(player["terraformRating"] + prod["megacredits"]))
    est_remaining_mc = purchasing_power + income_per_gen * est_gens_left_p
    denom_gens = max(est_gens_left_p, 1.0)
    hand_size = float(player["handSize"])
    hand_per_gen_left = hand_size / (denom_gens * 10.0)
    hand_to_budget = min(5.0, (hand_size * 12.0) / max(est_remaining_mc, 12.0))
    excess_hand = max(0.0, hand_size - max(1.0, est_gens_left_p * 2.0)) / 10.0
    return purchasing_power, est_remaining_mc, hand_per_gen_left, hand_to_budget, excess_hand


def _player_features(player: Mapping[str, Any], is_first: bool, vp_diff: float, est_gens_left_p: float) -> list[float]:
    stock = player["stock"]
    production = player["production"]
    purchasing_power, est_remaining_mc, hand_per_gen_left, _, _ = _player_budget_stats(player, est_gens_left_p)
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
        1.0 if is_first else 0.0,
        1.0,
        # v3 appended engine summary and VP standing features.
        (player.get("cardDiscount") or 0) / 6,
        (player.get("engineCards") or 0) / 15,
        (player.get("animalTargets") or 0) / 4,
        (player.get("microbeTargets") or 0) / 4,
        (player.get("floaterTargets") or 0) / 4,
        vp_diff / 50,
        # v4 appended endgame hand/budget features.
        hand_per_gen_left,
        est_remaining_mc / 200.0,
        purchasing_power / 100.0,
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

    def encode(self, obs: Mapping[str, Any], pending_cards: Sequence[str] | None = None) -> dict[str, np.ndarray]:
        players = obs["players"][:MAX_PLAYERS]
        seat_of = {p["color"]: i for i, p in enumerate(players)}
        first_player = obs.get("firstPlayer")
        turmoil = obs.get("turmoil")

        def owner(color: str | None) -> int:
            """0 for nobody, 1 for the observer, 2 and up for opponents in seat order."""
            return 0 if color is None else seat_of.get(color, MAX_PLAYERS - 1) + 1

        chairman_vec = [0.0] * (MAX_PLAYERS + 2)
        if turmoil is None or turmoil.get("chairman") is None:
            chairman_vec[0] = 1.0
        elif turmoil["chairman"] == "NEUTRAL":
            chairman_vec[MAX_PLAYERS + 1] = 1.0
        else:
            chairman_vec[owner(turmoil["chairman"])] = 1.0

        expansions = set(obs.get("expansions") or ())
        dominant_party = turmoil.get("dominantParty") if turmoil else None
        ruling_party = obs.get("rulingParty")
        claimed_count = obs.get("milestoneClaimedCount")
        if claimed_count is None:
            claimed_count = sum(1 for m in obs["milestones"] if m.get("claimedBy") is not None)
        funded_count = obs.get("awardFundedCount")
        if funded_count is None:
            funded_count = sum(1 for a in obs["awards"] if a.get("fundedBy") is not None)
        funding_cost = obs.get("awardFundingCost", 0)

        max_temp = obs.get("maxTemperature", 8)
        max_ox = obs.get("maxOxygen", 14)
        max_oc = obs.get("maxOceans", 9)
        steps_left_temp = max(0.0, (max_temp - obs["temperature"]) / 2.0)
        steps_left_ox = max(0.0, float(max_ox - obs["oxygen"]))
        steps_left_oc = max(0.0, float(max_oc - obs["oceans"]))
        total_steps_left = steps_left_temp + steps_left_ox + steps_left_oc
        total_max_steps = (max_temp + 30) / 2.0 + max_ox + max_oc
        steps_done = max(0.0, total_max_steps - total_steps_left)
        progress_frac = (steps_done / total_max_steps) if total_max_steps > 0 else 1.0
        rate = max(4.0, steps_done / max(obs["generation"] - 1, 1))
        est_gens_left = min(15.0, max(1.0, float(math.ceil(total_steps_left / rate))))
        est_gens_left_p = _estimate_gens_left_by_players(obs)
        ms = obs.get("mapSummary")
        if ms is None:
            map_summary_vec = [0.0] * 11
        else:
            total_land = ms["totalLand"]
            map_summary_vec = [
                (ms["emptyLand"] / total_land) if total_land > 0 else 0.0,
                ms["legalCityCount"] / 50.0,
                ms["bestCityAdjGreenery"] / 6.0,
                ms["citySpots2PlusGreenery"] / 10.0,
                ms["bestCityAdjEmpty"] / 6.0,
                ms["bestCityAdjOcean"] / 6.0,
                ms["openSlotsMyCities"] / 15.0,
                ms["openSlotsOppCities"] / 15.0,
                ms["bestGreeneryNetCityVp"] / 3.0,
                ms["myCityVp"] / 20.0,
                ms["bestOppCityVp"] / 20.0,
            ]
        if players:
            _, _, obs_hand_per_gen, obs_hand_to_budget, obs_excess_hand = _player_budget_stats(
                players[0], est_gens_left_p,
            )
        else:
            obs_hand_per_gen = obs_hand_to_budget = obs_excess_hand = 0.0

        globals_ = np.asarray([
            obs["generation"] / 20,
            (obs["temperature"] + 30) / 38,
            obs["oxygen"] / 14,
            obs["oceans"] / 9,
            obs["venus"] / 30,
            obs["deckSize"] / 200,
            len(obs["players"]) / MAX_PLAYERS,
            (obs.get("actionsTaken") or 0) / 2,
            1.0 if (first_player is not None and players and players[0]["color"] == first_player) else 0.0,
            claimed_count / 3,
            funded_count / 3,
            funding_cost / 20,
            (turmoil["influence"] / 5) if turmoil else 0.0,
            1.0 if (turmoil and turmoil.get("lobbyAvailable")) else 0.0,
            *(1.0 if exp in expansions else 0.0 for exp in EXPANSIONS),
            *_one_hot(obs["phase"], PHASES),
            *_one_hot(ruling_party, PARTIES),
            1.0 if ruling_party is None else 0.0,
            *_one_hot(dominant_party, PARTIES),
            1.0 if dominant_party is None else 0.0,
            *chairman_vec,
            # v3 appended board-aware remaining steps and board identity.
            steps_left_temp / 22,
            steps_left_ox / 18,
            steps_left_oc / 15,
            total_steps_left / 55,
            progress_frac,
            est_gens_left / 15,
            *_one_hot_with_other(BOARD_RENAMES.get(obs.get("boardName"), obs.get("boardName")), BOARDS),
            # v4 appended open-map opportunity summary and endgame pace / hand-vs-budget features.
            *map_summary_vec,
            est_gens_left_p / 15.0,
            1.0 if est_gens_left_p == 0.0 else 0.0,
            1.0 if est_gens_left_p <= 2.0 else 0.0,
            1.0 if len(obs["players"]) == 2 else 0.0,
            obs_hand_per_gen,
            obs_hand_to_budget,
            obs_excess_hand,
        ], dtype=np.float32)

        player_features = np.zeros((MAX_PLAYERS, PLAYER_FEATURES), dtype=np.float32)
        tableau = np.zeros((MAX_PLAYERS, MAX_TABLEAU), dtype=np.int16)
        tableau_resources = np.zeros((MAX_PLAYERS, MAX_TABLEAU), dtype=np.float32)
        tableau_tapped = np.zeros((MAX_PLAYERS, MAX_TABLEAU), dtype=np.float32)
        for i, player in enumerate(players):
            other_vps = [p["victoryPoints"] for j, p in enumerate(players) if j != i]
            vp_diff = float(player["victoryPoints"] - max(other_vps)) if other_vps else 0.0
            player_features[i] = _player_features(
                player, first_player is not None and player["color"] == first_player, vp_diff, est_gens_left_p,
            )
            for j, card in enumerate(player["tableau"][:MAX_TABLEAU]):
                tableau[i, j] = self.cards.id(card["name"])
                tableau_resources[i, j] = card["resources"] / 5
                tableau_tapped[i, j] = 1.0 if card.get("tapped") else 0.0

        board_tile = np.zeros(MAX_SPACES, dtype=np.int8)
        board_owner = np.zeros(MAX_SPACES, dtype=np.int8)
        board_coords = np.zeros((MAX_SPACES, 2), dtype=np.float32)
        for tile in obs["board"]:
            index = space_index(tile["space"])
            board_tile[index] = tile_class(tile["tile"])
            board_owner[index] = owner(tile.get("owner"))
            if tile.get("x") is not None and tile.get("y") is not None:
                board_coords[index, 0] = (tile["x"] - 4) / 4
                board_coords[index, 1] = (tile["y"] - 4) / 4

        milestones = np.zeros(MAX_MILESTONES, dtype=np.int16)
        milestone_owner = np.zeros(MAX_MILESTONES, dtype=np.int8)
        milestone_features = np.zeros((MAX_MILESTONES, MILESTONE_FEATURES), dtype=np.float32)
        for i, milestone in enumerate(obs["milestones"][:MAX_MILESTONES]):
            milestones[i] = bucket(milestone["name"], NAME_BUCKETS)
            milestone_owner[i] = owner(milestone.get("claimedBy"))
            scores = milestone.get("scores") or []
            if scores:
                clipped = scores[:MAX_PLAYERS]
                milestone_features[i, :len(clipped)] = np.asarray(clipped, dtype=np.float32) / 20
                milestone_features[i, MAX_PLAYERS] = np.float32(_lead(clipped)) / np.float32(20)
            milestone_features[i, MAX_PLAYERS + 1] = 1.0 if milestone.get("canClaim") else 0.0
            milestone_features[i, MAX_PLAYERS + 2] = 1.0 if milestone.get("claimedBy") is not None else 0.0

        awards = np.zeros(MAX_MILESTONES, dtype=np.int16)
        award_owner = np.zeros(MAX_MILESTONES, dtype=np.int8)
        award_features = np.zeros((MAX_MILESTONES, AWARD_FEATURES), dtype=np.float32)
        colors = [p["color"] for p in players]
        for i, award in enumerate(obs["awards"][:MAX_MILESTONES]):
            awards[i] = bucket(award["name"], NAME_BUCKETS)
            award_owner[i] = owner(award.get("fundedBy"))
            scores = award["scores"][:MAX_PLAYERS]
            if scores:
                award_features[i, :len(scores)] = np.asarray(scores, dtype=np.float32) / 20
                lead = _lead(scores)
                award_features[i, MAX_PLAYERS] = np.float32(lead) / np.float32(20)
                award_features[i, MAX_PLAYERS + 1] = 1.0 if lead > 0 else 0.0
                (
                    rel_lead, is_tied, is_2p, second_place_margin, lead_per_gen_left,
                    my_rate, opp_max_rate, projected_lead, is_projected_leading,
                ) = _award_v4_stats(award["name"], scores, players, colors, est_gens_left_p)
                award_features[i, AWARD_V4_STATE_OFFSET] = rel_lead
                award_features[i, AWARD_V4_STATE_OFFSET + 1] = is_tied
                award_features[i, AWARD_V4_STATE_OFFSET + 2] = is_2p
                award_features[i, AWARD_V4_STATE_OFFSET + 3] = second_place_margin / 20.0
                award_features[i, AWARD_V4_STATE_OFFSET + 4] = lead_per_gen_left
                award_features[i, AWARD_V4_STATE_OFFSET + 5] = my_rate / 10.0
                award_features[i, AWARD_V4_STATE_OFFSET + 6] = opp_max_rate / 10.0
                award_features[i, AWARD_V4_STATE_OFFSET + 7] = projected_lead / 20.0
                award_features[i, AWARD_V4_STATE_OFFSET + 8] = is_projected_leading
            cat_idx = AWARD_CATEGORY_INDEX.get(award["name"])
            if cat_idx is not None:
                award_features[i, AWARD_V4_STATE_OFFSET + 9 + cat_idx] = 1.0
            award_features[i, MAX_PLAYERS + 2] = 1.0 if award.get("fundedBy") is not None else 0.0

        colonies = np.zeros(MAX_COLONIES, dtype=np.int16)
        colony_features = np.zeros((MAX_COLONIES, COLONY_FEATURES), dtype=np.float32)
        for i, colony in enumerate((obs.get("colonies") or [])[:MAX_COLONIES]):
            colonies[i] = colony_id(colony["name"])
            owners = colony.get("owners") or []
            colony_features[i, 0] = np.float32(colony["track"]) / np.float32(6)
            colony_features[i, 1] = 1.0 if colony.get("traded") else 0.0
            counts = [0] * MAX_PLAYERS
            for color in owners:
                seat = seat_of.get(color)
                if seat is not None and seat < MAX_PLAYERS:
                    counts[seat] += 1
            for seat in range(MAX_PLAYERS):
                colony_features[i, 2 + seat] = np.float32(counts[seat]) / np.float32(3)
            colony_features[i, 2 + MAX_PLAYERS] = np.float32(len(owners)) / np.float32(3)
            colony_features[i, 3 + MAX_PLAYERS] = 1.0 if (len(owners) < 3 and counts[0] == 0) else 0.0

        parties = np.zeros((len(PARTIES), PARTY_FEATURES), dtype=np.float32)
        if turmoil is not None:
            party_by_name = {p["name"]: p for p in turmoil.get("parties") or []}
            for i, name in enumerate(PARTIES):
                info = party_by_name.get(name)
                if info is None:
                    continue
                delegates = info.get("delegates") or []
                mine = float(delegates[0]) if delegates else 0.0
                max_opp = max((float(d) for d in delegates[1:]), default=0.0)
                neutral = float(info.get("neutralDelegates") or 0)
                total = sum(float(d) for d in delegates) + neutral
                leader = info.get("leader")
                leader_me = 1.0 if (leader is not None and players and leader == players[0]["color"]) else 0.0
                leader_opp = 1.0 if (leader is not None and leader != "NEUTRAL" and not leader_me) else 0.0
                parties[i] = [
                    1.0,
                    1.0 if ruling_party == name else 0.0,
                    1.0 if dominant_party == name else 0.0,
                    leader_me,
                    leader_opp,
                    mine / 5,
                    max_opp / 5,
                    neutral / 5,
                    total / 10,
                ]

        return {
            "globals": globals_,
            "players": player_features,
            "player_mask": (np.arange(MAX_PLAYERS) < len(players)).astype(np.float32),
            "hand": self._ids(obs["hand"], MAX_HAND),
            "preludes": self._ids(obs["preludes"], MAX_PRELUDES),
            "pending": self._ids(pending_cards or (), MAX_PENDING),
            "tableau": tableau,
            "tableau_resources": tableau_resources,
            "tableau_tapped": tableau_tapped,
            "board_tile": board_tile,
            "board_owner": board_owner,
            "board_coords": board_coords,
            "milestones": milestones,
            "milestone_owner": milestone_owner,
            "milestone_features": milestone_features,
            "awards": awards,
            "award_owner": award_owner,
            "award_features": award_features,
            "colonies": colonies,
            "colony_features": colony_features,
            "parties": parties,
        }


SPACE_TYPES = ("land", "ocean", "colony", "cove")
SPACE_BONUSES = ("TITANIUM", "STEEL", "PLANT", "DRAW_CARD", "HEAT", "OCEAN")
ADJACENCY = (
    "ocean", "greenery", "city", "otherTile", "mine", "opponents", "emptyLand",
    "myGreenery", "oppGreenery", "myCity", "oppCity",
)

# Layout of a choice's numeric row, in order.
_PAYMENT = 0
_SCALARS = _PAYMENT + len(PAYMENT_KEYS)  # amount, cards named, deferred, nesting
_AMOUNTS = _SCALARS + 4  # up to 6 individual SelectAmount slots (disambiguates distributions & Stormcraft)
_TYPE = _AMOUNTS + MAX_AMOUNTS
_UNITS = _TYPE + len(INPUT_TYPES)
_TARGET = _UNITS + len(UNITS)  # seat of a targeted player relative to the decider, then neutral
_SPACE_COORDS = _TARGET + MAX_PLAYERS + 1  # has_space, norm_x, norm_y
_SPACE_TYPE = _SPACE_COORDS + 3
_SPACE_BONUS = _SPACE_TYPE + len(SPACE_TYPES) + 1
_ADJACENCY = _SPACE_BONUS + len(SPACE_BONUSES) + 1
_PARTY = _ADJACENCY + len(ADJACENCY)  # 6 party one-hot + 5 live party stats
_COLONY = _PARTY + len(PARTIES) + 5  # has_colony, track/6, traded, my_colonies/3, opp_colonies/3
_MA_CONTEXT = _COLONY + 5  # is_claim_milestone, is_fund_award, my_score/20, my_lead/20, is_leading, cost/20
_ACTION_CTX = _MA_CONTEXT + 6  # is_play_card, is_draft_pick, is_buy_card, is_blue_action, is_pass_or_end, draft_pack_size
_SPACE_TWO_HOP = _ACTION_CTX + 6  # isLegalCity, adjLegalCitySpots/6, adjBlockedHighVpCitySpots/6, adjCityBlockedByMine/6, twoHopMyCity/6, twoHopOppCity/6, twoHopGreenery/12
_AWARD_V4 = _SPACE_TWO_HOP + 7  # relLead, isTied, is2p, secondPlaceMargin/20, leadPerGenLeft, rateDiff/10, projectedLead/20, isProjectedLeading, category[6]
CHOICE_FEATURES = _AWARD_V4 + 8 + len(AWARD_CATEGORIES)


def decision_context(decision: Mapping[str, Any]) -> dict[str, Any]:
    """What choice encoding needs from a decision besides the choices."""
    observation = decision.get("observation") or {}
    return {
        "colors": [p["color"] for p in observation.get("players", [])],
        "players": observation.get("players") or [],
        "estGensLeftP": _estimate_gens_left_by_players(observation),
        "spaces": decision.get("spaces") or {},
        "milestones": observation.get("milestones") or [],
        "awards": observation.get("awards") or [],
        "awardFundingCost": observation.get("awardFundingCost", 0),
        "colonies": observation.get("colonies") or [],
        "turmoil": observation.get("turmoil"),
        "rulingParty": observation.get("rulingParty"),
        "phase": observation.get("phase"),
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

    "Play project card > Comet [megacredits:21]" becomes "Play project card|projectCard",
    "Trade with a colony tile > Pay ${0} energy + colony Ganymede" keeps "Pay ${#} energy+colony",
    and "Pass for this generation" stays itself.
    """
    parts = label.split(" > ")
    leaf = _leaf(response)
    leaf_type = "deferred" if leaf is None else str(leaf.get("type"))
    if leaf_type == "option":
        tail = parts[-1]
    elif leaf_type == "and" and isinstance(leaf.get("responses"), list):
        sub_labels = parts[-1].split(" + ")
        sub_resps = leaf["responses"]
        if len(sub_labels) == len(sub_resps):
            sub_parts = []
            for sub_label, sub_resp in zip(sub_labels, sub_resps):
                sub_leaf = _leaf(sub_resp) if isinstance(sub_resp, Mapping) else None
                sub_type = "deferred" if sub_leaf is None else str(sub_leaf.get("type"))
                sub_parts.append(sub_label if sub_type == "option" else sub_type)
            tail = "+".join(sub_parts)
        else:
            tail = leaf_type
    else:
        tail = leaf_type
    return re.sub(r"\d+", "#", "|".join([*parts[:-1], tail]))


class ChoiceEncoder:
    """Encodes a decision's choices into arrays with one row per choice."""

    def __init__(self, cards: CardTable) -> None:
        self.cards = cards

    def encode(self, choices: Sequence[Mapping[str, Any]], context: Mapping[str, Any] | None = None) -> dict[str, np.ndarray]:
        """Encodes `choices`; `context` (see `decision_context`) adds targets, space, colony, party and MA facts."""
        ctx = context or {}
        colors = list(ctx.get("colors", []))
        context_players = list(ctx.get("players") or [])[:MAX_PLAYERS]
        est_gens_left_p = float(ctx.get("estGensLeftP") or 0.0)
        spaces = ctx.get("spaces", {})
        milestones_by_name = {m["name"]: m for m in ctx.get("milestones") or []}
        awards_by_name = {a["name"]: a for a in ctx.get("awards") or []}
        colonies_by_name = {c["name"]: c for c in ctx.get("colonies") or []}
        turmoil = ctx.get("turmoil")
        ruling_party = ctx.get("rulingParty")
        dominant_party = turmoil.get("dominantParty") if turmoil else None
        parties_by_name = {p["name"]: p for p in (turmoil.get("parties") or [])} if turmoil else {}
        funding_cost = float(ctx.get("awardFundingCost") or 0)
        phase = ctx.get("phase")
        is_draft_phase = phase in ("drafting", "initial_drafting")

        n = len(choices)
        kind = np.zeros(n, dtype=np.int16)
        cards = np.zeros((n, MAX_CHOICE_CARDS), dtype=np.int16)
        colony = np.zeros(n, dtype=np.int16)
        entity_name = np.zeros(n, dtype=np.int16)
        numeric = np.zeros((n, CHOICE_FEATURES), dtype=np.float32)

        for i, choice in enumerate(choices):
            label = choice["label"]
            response = choice.get("response")
            meta = choice.get("meta") or {}
            kind[i] = bucket(choice_skeleton(label, response), KIND_BUCKETS)
            names: list[str] = []
            row = numeric[i]
            leaf = _leaf(response)
            leaf_type = "deferred" if leaf is None else leaf.get("type")
            walked = _walk(response)
            amount_slot = 0
            has_walk_amount = False
            has_space = False
            party_name: str | None = meta.get("party")
            colony_name: str | None = meta.get("colony")

            for part in walked:
                kind_of = part.get("type")
                if kind_of == "projectCard":
                    names.append(part["card"])
                if kind_of == "card":
                    names.extend(part["cards"])
                if "payment" in part:
                    for j, key in enumerate(PAYMENT_KEYS):
                        row[j] += part["payment"].get(key, 0) / 20
                if kind_of in ("amount", "deltaProject"):
                    val = part["amount"] / 20
                    row[_SCALARS] += val
                    has_walk_amount = True
                    if amount_slot < MAX_AMOUNTS:
                        row[_AMOUNTS + amount_slot] = val
                        amount_slot += 1
                if kind_of == "space" and not has_space:
                    has_space = True
                    self._space_facts(row, spaces.get(part["spaceId"]))
                if kind_of in ("resources", "productionToLose"):
                    for j, unit in enumerate(UNITS):
                        row[_UNITS + j] += part["units"][unit] / 5
                if kind_of == "resource":
                    res = part.get("resource")
                    if res in UNITS:
                        row[_UNITS + UNITS.index(res)] += 1.0
                if kind_of in ("player", "delegate"):
                    self._set_target(row, part["player"], colors)
                if kind_of == "party" and party_name is None:
                    party_name = part.get("partyName")
                if kind_of == "colony" and colony_name is None:
                    colony_name = part.get("colonyName")
                if kind_of == "globalEvent" and entity_name[i] == 0:
                    ev = part.get("globalEventName")
                    if ev:
                        entity_name[i] = bucket(ev, NAME_BUCKETS)

            if meta.get("card"):
                names.append(meta["card"])
            if meta.get("target"):
                self._set_target(row, meta["target"], colors)
            if meta.get("amount") is not None and not has_walk_amount:
                row[_SCALARS] = meta["amount"] / 20

            if party_name is not None:
                self._party_facts(row, party_name, ruling_party, dominant_party, parties_by_name)
            if colony_name is not None:
                colony[i] = colony_id(colony_name)
                self._colony_facts(row, colony_name, colonies_by_name, colors)

            # Live milestone/award context for "Claim a milestone > X" and "Fund an award (...) > X".
            parts = label.split(" > ")
            ma_tail = parts[-1]
            if meta.get("milestone") or (len(parts) >= 2 and parts[0] == "Claim a milestone"):
                m_name = meta.get("milestone") or ma_tail
                entity_name[i] = bucket(m_name, NAME_BUCKETS)
                m_info = milestones_by_name.get(m_name)
                row[_MA_CONTEXT] = 1.0
                if m_info is not None:
                    scores = m_info.get("scores") or []
                    if scores:
                        lead = _lead(scores)
                        row[_MA_CONTEXT + 2] = np.float32(scores[0]) / np.float32(20)
                        row[_MA_CONTEXT + 3] = np.float32(lead) / np.float32(20)
                        row[_MA_CONTEXT + 4] = 1.0 if lead >= 0 else 0.0
                row[_MA_CONTEXT + 5] = np.float32(8) / np.float32(20)
            elif meta.get("award") or (len(parts) >= 2 and parts[0].startswith("Fund an award")):
                a_name = meta.get("award") or ma_tail
                entity_name[i] = bucket(a_name, NAME_BUCKETS)
                a_info = awards_by_name.get(a_name)
                row[_MA_CONTEXT + 1] = 1.0
                if a_info is not None:
                    scores = (a_info.get("scores") or [])[:MAX_PLAYERS]
                    if scores:
                        lead = _lead(scores)
                        row[_MA_CONTEXT + 2] = np.float32(scores[0]) / np.float32(20)
                        row[_MA_CONTEXT + 3] = np.float32(lead) / np.float32(20)
                        row[_MA_CONTEXT + 4] = 1.0 if lead > 0 else 0.0
                        (
                            rel_lead, is_tied, is_2p, second_place_margin, lead_per_gen_left,
                            my_rate, opp_max_rate, projected_lead, is_projected_leading,
                        ) = _award_v4_stats(a_name, scores, context_players, colors, est_gens_left_p)
                        row[_AWARD_V4] = rel_lead
                        row[_AWARD_V4 + 1] = is_tied
                        row[_AWARD_V4 + 2] = is_2p
                        row[_AWARD_V4 + 3] = second_place_margin / 20.0
                        row[_AWARD_V4 + 4] = lead_per_gen_left
                        row[_AWARD_V4 + 5] = (my_rate - opp_max_rate) / 10.0
                        row[_AWARD_V4 + 6] = projected_lead / 20.0
                        row[_AWARD_V4 + 7] = is_projected_leading
                cat_idx = AWARD_CATEGORY_INDEX.get(a_name)
                if cat_idx is not None:
                    row[_AWARD_V4 + 8 + cat_idx] = 1.0
                cost = float(meta["amount"]) if meta.get("amount") is not None else funding_cost
                row[_MA_CONTEXT + 5] = np.float32(cost) / np.float32(20)

            for j, name in enumerate(names[:MAX_CHOICE_CARDS]):
                cards[i, j] = self.cards.id(name)
            row[_SCALARS + 1] = len(names) / 10
            row[_SCALARS + 2] = 1.0 if response is None else 0.0
            row[_SCALARS + 3] = len(walked) / 10
            if leaf_type in INPUT_TYPES:
                row[_TYPE + INPUT_TYPES.index(leaf_type)] = 1.0
            row[_ACTION_CTX] = 1.0 if leaf_type == "projectCard" else 0.0
            row[_ACTION_CTX + 1] = 1.0 if (is_draft_phase and leaf_type == "card") else 0.0
            row[_ACTION_CTX + 2] = 1.0 if (phase == "research" and leaf_type == "card") else 0.0
            row[_ACTION_CTX + 3] = 1.0 if label.startswith("Perform an action from a played card") else 0.0
            row[_ACTION_CTX + 4] = 1.0 if label in ("Pass for this generation", "End Turn") else 0.0
            row[_ACTION_CTX + 5] = (n / 4.0) if is_draft_phase else 0.0

        return {"kind": kind, "cards": cards, "colony": colony, "entity_name": entity_name, "numeric": numeric}

    @staticmethod
    def _set_target(row: np.ndarray, target: str, colors: Sequence[str]) -> None:
        seat = MAX_PLAYERS if target == "NEUTRAL" else colors.index(target) if target in colors else None
        if seat is not None:
            row[_TARGET + min(seat, MAX_PLAYERS)] = 1.0

    @staticmethod
    def _space_facts(row: np.ndarray, facts: Mapping[str, Any] | None) -> None:
        row[_SPACE_COORDS] = 1.0
        if facts is None:
            return
        if facts.get("x") is not None and facts.get("y") is not None:
            row[_SPACE_COORDS + 1] = (facts["x"] - 4) / 4
            row[_SPACE_COORDS + 2] = (facts["y"] - 4) / 4
        kind = facts["type"]
        row[_SPACE_TYPE + (SPACE_TYPES.index(kind) if kind in SPACE_TYPES else len(SPACE_TYPES))] = 1.0
        for bonus in facts["bonus"]:
            j = SPACE_BONUSES.index(bonus) if bonus in SPACE_BONUSES else len(SPACE_BONUSES)
            row[_SPACE_BONUS + j] += 0.5
        adj = facts["adjacent"]
        for j, key in enumerate(ADJACENCY):
            row[_ADJACENCY + j] = adj.get(key, 0) / 6
        two_hop = facts.get("twoHop")
        if two_hop is not None:
            row[_SPACE_TWO_HOP] = float(two_hop["isLegalCity"])
            row[_SPACE_TWO_HOP + 1] = two_hop["adjLegalCitySpots"] / 6.0
            row[_SPACE_TWO_HOP + 2] = two_hop["adjBlockedHighVpCitySpots"] / 6.0
            row[_SPACE_TWO_HOP + 3] = two_hop["adjCityBlockedByMine"] / 6.0
            row[_SPACE_TWO_HOP + 4] = two_hop["twoHopMyCity"] / 6.0
            row[_SPACE_TWO_HOP + 5] = two_hop["twoHopOppCity"] / 6.0
            row[_SPACE_TWO_HOP + 6] = two_hop["twoHopGreenery"] / 12.0

    @staticmethod
    def _party_facts(
        row: np.ndarray,
        party_name: str,
        ruling_party: str | None,
        dominant_party: str | None,
        parties_by_name: Mapping[str, Mapping[str, Any]],
    ) -> None:
        if party_name in PARTIES:
            row[_PARTY + PARTIES.index(party_name)] = 1.0
        base = _PARTY + len(PARTIES)
        row[base] = 1.0 if ruling_party == party_name else 0.0
        row[base + 1] = 1.0 if dominant_party == party_name else 0.0
        info = parties_by_name.get(party_name)
        if info is not None:
            delegates = info.get("delegates") or []
            mine = float(delegates[0]) if delegates else 0.0
            max_opp = max((float(d) for d in delegates[1:]), default=0.0)
            total = sum(float(d) for d in delegates) + float(info.get("neutralDelegates") or 0)
            row[base + 2] = mine / 5
            row[base + 3] = max_opp / 5
            row[base + 4] = total / 10

    @staticmethod
    def _colony_facts(
        row: np.ndarray,
        colony_name: str,
        colonies_by_name: Mapping[str, Mapping[str, Any]],
        colors: Sequence[str],
    ) -> None:
        row[_COLONY] = 1.0
        info = colonies_by_name.get(colony_name)
        if info is None:
            return
        row[_COLONY + 1] = np.float32(info["track"]) / np.float32(6)
        row[_COLONY + 2] = 1.0 if info.get("traded") else 0.0
        owners = info.get("owners") or []
        my_color = colors[0] if colors else None
        my_count = sum(1 for c in owners if my_color is not None and c == my_color)
        opp_count = len(owners) - my_count
        row[_COLONY + 3] = np.float32(my_count) / np.float32(3)
        row[_COLONY + 4] = np.float32(opp_count) / np.float32(3)


def prompt_id(prompt: str) -> int:
    """A stable id for what a decision asks, with card names and numbers left out."""
    text = re.sub(r"\d+", "#", prompt)
    if text.startswith("cards ") and text.endswith(": pick another"):
        text = "cards: pick another"
    return bucket(text, NAME_BUCKETS)
