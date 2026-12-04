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
