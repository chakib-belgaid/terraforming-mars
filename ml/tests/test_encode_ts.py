import json
import shutil
import subprocess

import numpy as np
import pytest

from tmbot.cards import CardTable
from tmbot.encode import ChoiceEncoder, StateEncoder, decision_context, prompt_id
from tmbot.harness import REPO_ROOT

pytestmark = pytest.mark.skipif(shutil.which("npx") is None, reason="needs node to run the harness")


def python_inputs(cards: CardTable, decision: dict) -> dict[str, np.ndarray]:
    """The model inputs `tmbot.play.ModelPolicy` builds for one decision."""
    state = StateEncoder(cards).encode(decision["observation"], decision.get("pendingCards"))
    choices = ChoiceEncoder(cards).encode(decision["choices"], decision_context(decision))
    inputs = {f"state_{k}": v[None] for k, v in state.items()}
    inputs.update({f"choice_{k}": v[None] for k, v in choices.items()})
    inputs["prompt"] = np.asarray([prompt_id(decision["prompt"])], dtype=np.int32)
    inputs["choice_mask"] = np.ones((1, len(decision["choices"])), dtype=np.float32)
    return inputs


def test_typescript_encoders_match(tmp_path):
    cards_path = tmp_path / "cards.json"
    cards = CardTable.export(cards_path)
    log = tmp_path / "games.jsonl"
    subprocess.run([
        "npx", "tsx", "src/server/harness/cli.ts", "--games", "2", "--seed", "40", "--draft", "--observe",
        "--seats", "heuristic:4,heuristic:4,heuristic:4", "--boards", "tharsis,hellas", "--log", str(log),
        "--expansions", "corpera,prelude,prelude2,venus,colonies,turmoil,moon",
    ], cwd=REPO_ROOT, check=True, capture_output=True)
    text = log.read_text()
    decisions = [m["decision"] for m in map(json.loads, text.splitlines()) if m["type"] == "decision"]
    encoded = subprocess.run(
        ["npx", "tsx", "src/server/bots/encodeDecisions.ts", str(cards_path)],
        input=text, cwd=REPO_ROOT, check=True, capture_output=True, text=True,
    ).stdout.splitlines()

    assert len(decisions) > 500
    assert len(encoded) == len(decisions)
    for decision, line in zip(decisions, encoded):
        expected = python_inputs(cards, decision)
        actual = json.loads(line)
        assert list(actual) == list(expected)
        for name, value in expected.items():
            got = np.asarray(actual[name]["data"]).reshape(actual[name]["dims"]).astype(value.dtype)
            np.testing.assert_array_equal(got, value, err_msg=f"{name} of {decision['prompt']!r}")


def test_typescript_encoders_match_v4_edge_cases(tmp_path):
    """Bit-exact parity on synthetic v4 edge cases: tied awards, 2p/3p margins, final-gen hoarding, mapSummary, twoHop."""
    cards_path = tmp_path / "cards.json"
    cards = CardTable.export(cards_path)
    units = {"megacredits": 12, "steel": 3, "titanium": 2, "plants": 4, "energy": 1, "heat": 5}
    prod_me = {"megacredits": 4, "steel": 1, "titanium": 0, "plants": 2, "energy": 1, "heat": 1}
    prod_opp = {"megacredits": 10, "steel": 3, "titanium": 2, "plants": 6, "energy": 3, "heat": 5}

    def mk_player(color, prod, hand_size, animal=0):
        return {
            "color": color, "terraformRating": 28, "victoryPoints": 42, "stock": units, "production": prod,
            "steelValue": 2, "titaniumValue": 3, "tags": {"space": 2, "building": 3},
            "tableau": [{"name": "Comet", "resources": 0}], "handSize": hand_size, "passed": False,
            "colonies": 1, "fleetSize": 1, "animalTargets": animal, "microbeTargets": 1, "floaterTargets": 0,
        }

    synthetic_decisions = [
        # 1. 2p tied awards + Thermalist catch-up + mapSummary + space twoHop
        {
            "prompt": "Take your next action",
            "choices": [
                {"label": "Fund an award (8 M€) > Banker", "response": {"type": "option"}},
                {"label": "Fund an award (8 M€) > Thermalist", "response": {"type": "option"}},
                {"label": "space 25", "response": {"type": "space", "spaceId": "25"}},
            ],
            "spaces": {"25": {
                "type": "land", "bonus": ["PLANT", "STEEL"], "x": 4, "y": 4,
                "adjacent": {
                    "ocean": 1, "greenery": 2, "city": 0, "otherTile": 0, "mine": 1, "opponents": 1, "emptyLand": 3,
                    "myGreenery": 1, "oppGreenery": 1, "myCity": 0, "oppCity": 0,
                },
                "twoHop": {
                    "isLegalCity": 1, "adjLegalCitySpots": 2, "adjBlockedHighVpCitySpots": 1,
                    "adjCityBlockedByMine": 1, "twoHopMyCity": 2, "twoHopOppCity": 1, "twoHopGreenery": 5,
                },
            }},
            "observation": {
                "generation": 6, "phase": "action", "boardName": "tharsis",
                "temperature": -4, "oxygen": 8, "oceans": 5, "venus": 0, "deckSize": 95,
                "awardFundingCost": 8,
                "players": [mk_player("red", prod_me, 5, animal=1), mk_player("blue", prod_opp, 3, animal=2)],
                "hand": ["Asteroid"], "preludes": [],
                "board": [
                    {"space": "05", "tile": "CITY", "owner": "red", "x": 2, "y": 1},
                    {"space": "12", "tile": "GREENERY", "owner": "blue", "x": 5, "y": 3},
                ],
                "mapSummary": {
                    "emptyLand": 31, "totalLand": 52, "legalCityCount": 19, "bestCityAdjGreenery": 2,
                    "citySpots2PlusGreenery": 3, "bestCityAdjEmpty": 6, "bestCityAdjOcean": 3,
                    "openSlotsMyCities": 5, "openSlotsOppCities": 4, "bestGreeneryNetCityVp": 1,
                    "myCityVp": 3, "bestOppCityVp": 2,
                },
                "milestones": [{"name": "Mayor", "claimedBy": None, "scores": [2, 2], "canClaim": False}],
                "awards": [
                    {"name": "Banker", "fundedBy": None, "scores": [0, 0]},
                    {"name": "Thermalist", "fundedBy": None, "scores": [12, 10]},
                    {"name": "Excentric", "fundedBy": "blue", "scores": [5, 5]},
                ],
                "rulingParty": None,
            },
        },
        # 2. 3p final-gen hoarding (all global params maxed, 11 cards in hand, 2nd-place award margin)
        {
            "prompt": "Take your next action",
            "choices": [
                {"label": "Claim a milestone > Mayor", "response": {"type": "option"}},
                {"label": "Fund an award (14 M€) > Miner", "response": {"type": "option"}},
                {"label": "Pass for this generation", "response": {"type": "option"}},
            ],
            "observation": {
                "generation": 9, "phase": "action", "boardName": "hellas",
                "temperature": 8, "oxygen": 14, "oceans": 9, "venus": 0, "deckSize": 40,
                "awardFundingCost": 14,
                "players": [
                    mk_player("red", prod_me, 11),
                    mk_player("blue", prod_opp, 2),
                    mk_player("green", prod_me, 1),
                ],
                "hand": ["Asteroid", "Comet"], "preludes": [],
                "board": [],
                "milestones": [{"name": "Mayor", "claimedBy": None, "scores": [3, 3, 1], "canClaim": True}],
                "awards": [{"name": "Miner", "fundedBy": None, "scores": [7, 11, 4]}],
                "rulingParty": None,
            },
        },
    ]
    jsonl = "\n".join(json.dumps({"type": "decision", "decision": d}) for d in synthetic_decisions) + "\n"
    encoded = subprocess.run(
        ["npx", "tsx", "src/server/bots/encodeDecisions.ts", str(cards_path)],
        input=jsonl, cwd=REPO_ROOT, check=True, capture_output=True, text=True,
    ).stdout.splitlines()

    assert len(encoded) == len(synthetic_decisions)
    for decision, line in zip(synthetic_decisions, encoded):
        expected = python_inputs(cards, decision)
        actual = json.loads(line)
        assert list(actual) == list(expected)
        for name, value in expected.items():
            got = np.asarray(actual[name]["data"]).reshape(actual[name]["dims"]).astype(value.dtype)
            np.testing.assert_array_equal(got, value, err_msg=f"{name}")
