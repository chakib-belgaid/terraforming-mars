import numpy as np

from tmbot.cards import CardTable, PAD, UNKNOWN
from tmbot.encode import (
    CHOICE_FEATURES, GLOBAL_FEATURES, MAX_HAND, MAX_PLAYERS, PLAYER_FEATURES, TILE_CITY,
    ChoiceEncoder, StateEncoder, choice_skeleton, space_index,
)

UNITS = {"megacredits": 0, "steel": 0, "titanium": 0, "plants": 0, "energy": 0, "heat": 0}


def card(name, **extra):
    return {
        "name": name, "module": "base", "kind": "project", "type": "automated", "cost": 10, "tags": ["space"],
        "requirements": {"tags": 0, "other": 0}, "production": UNITS, "stock": UNITS, "tr": 0, "temperature": 0,
        "oxygen": 0, "venus": 0, "oceans": 0, "cities": 0, "greeneries": 0, "drawCards": 0, **extra,
    }


def player(color, tableau=()):
    return {
        "color": color, "terraformRating": 20, "victoryPoints": 20, "stock": UNITS, "production": UNITS,
        "steelValue": 2, "titaniumValue": 3, "tags": {"space": 1}, "tableau": [{"name": n, "resources": 0} for n in tableau],
        "handSize": 1, "passed": False, "colonies": 0, "fleetSize": 1,
    }


OBSERVATION = {
    "generation": 3, "phase": "action", "temperature": -20, "oxygen": 2, "oceans": 1, "venus": 0, "deckSize": 150,
    "players": [player("red", ["Comet"]), player("blue")],
    "hand": ["Asteroid"], "preludes": [],
    "board": [{"space": "05", "tile": "CITY", "owner": "blue"}],
    "milestones": [{"name": "Mayor", "claimedBy": "red"}],
    "awards": [{"name": "Banker", "fundedBy": None, "scores": [3, 5]}],
    "rulingParty": None,
}

TABLE = CardTable([card("Asteroid"), card("Comet", type="event")])


def test_card_table_reserves_padding_and_unknown():
    assert TABLE.id(None) == PAD
    assert TABLE.id("Nope") == UNKNOWN
    assert TABLE.id("Asteroid") == 2
    assert TABLE.features.shape[0] == len(TABLE) == 4
    assert not TABLE.features[PAD].any()


def test_state_shapes_and_owners():
    state = StateEncoder(TABLE).encode(OBSERVATION)

    assert state["globals"].shape == (GLOBAL_FEATURES,)
    assert state["players"].shape == (MAX_PLAYERS, PLAYER_FEATURES)
    assert state["player_mask"].tolist() == [1, 1, 0, 0, 0]
    assert state["hand"].shape == (MAX_HAND,)
    assert state["hand"][0] == TABLE.id("Asteroid")
    assert state["tableau"][0, 0] == TABLE.id("Comet")
    assert state["board_tile"][5] == TILE_CITY
    assert state["board_owner"][5] == 2  # the first opponent
    assert state["milestone_owner"][0] == 1  # the observer
    np.testing.assert_allclose(state["award_scores"][0, :2], [0.15, 0.25])


def test_choices_name_cards_payments_and_spaces():
    choices = [
        {"label": "Pass for this generation", "response": {"type": "or", "index": 0, "response": {"type": "option"}}},
        {"label": "Play project card > Asteroid [megacredits:14]", "response": {
            "type": "or", "index": 1, "response": {"type": "projectCard", "card": "Asteroid",
                                                   "payment": {"megacredits": 14}}}},
        {"label": "space 05", "response": {"type": "space", "spaceId": "05"}},
        {"label": "Sell patents > cards (one at a time)", "response": None},
    ]
    encoded = ChoiceEncoder(TABLE).encode(choices)

    assert encoded["numeric"].shape == (4, CHOICE_FEATURES)
    assert encoded["cards"][1, 0] == TABLE.id("Asteroid")
    assert encoded["numeric"][1, 0] == 14 / 20
    assert encoded["space"][2] == 5
    assert encoded["numeric"][3].any()
    assert len(set(encoded["kind"].tolist())) == 4


def test_choices_carry_targets_and_space_facts():
    from tmbot.encode import _ADJACENCY, _SPACE_BONUS, _TARGET, MAX_PLAYERS
    choices = [
        {"label": "player blue", "response": {"type": "player", "player": "blue"}},
        {"label": "delegate NEUTRAL", "response": {"type": "delegate", "player": "NEUTRAL"}},
        {"label": "space 05", "response": {"type": "space", "spaceId": "05"}},
    ]
    context = {"colors": ["red", "blue"], "spaces": {"05": {
        "type": "land", "bonus": ["STEEL", "STEEL"],
        "adjacent": {"ocean": 2, "greenery": 0, "city": 0, "otherTile": 0, "mine": 1, "opponents": 0, "emptyLand": 3}}}}
    numeric = ChoiceEncoder(TABLE).encode(choices, context)["numeric"]

    assert numeric[0, _TARGET + 1] == 1  # the first opponent
    assert numeric[1, _TARGET + MAX_PLAYERS] == 1
    assert numeric[2, _SPACE_BONUS + 1] == 1.0  # two steel bonuses
    assert numeric[2, _ADJACENCY] == 2 / 6


def test_skeleton_drops_specifics():
    a = choice_skeleton("Play project card > Asteroid [megacredits:14]", {"type": "or", "response": {"type": "projectCard"}})
    b = choice_skeleton("Play project card > Comet [megacredits:21]", {"type": "or", "response": {"type": "projectCard"}})
    assert a == b == "Play project card|projectCard"
    assert choice_skeleton("Fund an award (8 M€) > Banker", {"type": "or", "response": {"type": "or", "response": {"type": "option"}}}) \
        == "Fund an award (# M€)|Banker"


def test_space_index():
    assert space_index("05") == 5
    assert space_index("m05") == 105
