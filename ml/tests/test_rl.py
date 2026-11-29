"""Self-play and advantage-weighted training on a tiny untrained model."""

import shutil

import numpy as np
import pytest

from tmbot.cards import CardTable
from tmbot.dataset import DecisionDataset, build, gae, samples
from tmbot.model import ModelConfig, PolicyValueNet, save
from tmbot.selfplay import play
from tmbot.train import awr_weights, train

pytestmark = pytest.mark.skipif(shutil.which("npx") is None, reason="needs node to run the harness")


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    root = tmp_path_factory.mktemp("tiny")
    cards = CardTable.export(root / "cards.json")
    model = PolicyValueNet(ModelConfig(n_cards=len(cards), card_features=cards.features.shape[1], dim=16, hidden=32),
                           cards.features)
    save(model, root / "cards.json", root / "model")
    return root / "model"


def test_selfplay_logs_advantages_and_trains(tiny_model, tmp_path):
    logs = [tmp_path / "self.jsonl.gz", tmp_path / "heuristic.jsonl.gz"]
    assert play(tiny_model, 2, 7_000_000, "self", logs[0]) == 2
    assert play(tiny_model, 2, 7_000_010, "heuristic", logs[1]) == 2

    rows = list(samples(logs))
    advantages = np.array([outcome["advantage"] for _, _, outcome in rows])
    assert len(rows) > 100
    assert (advantages != 0).any()
    assert ((advantages >= -1) & (advantages <= 1)).all()

    shards = tmp_path / "shards"
    build(logs, shards, CardTable.load(tiny_model / "cards.json"), shard_size=200)
    shutil.copy(tiny_model / "cards.json", shards / "cards.json")
    assert "advantage" in DecisionDataset(sorted(shards.glob("shard-*.npz"))).arrays
    metrics = train(shards, tmp_path / "next", epochs=1, batch_size=32, init=tiny_model, awr_beta=0.5, log_every=10_000)
    assert metrics["accuracy"] > 0
    assert (tmp_path / "next" / "model.safetensors").exists()


def test_saved_model_opponents(tiny_model, tmp_path):
    from tmbot.play import evaluate
    log = tmp_path / "versus.jsonl.gz"
    assert play(tiny_model, 2, 7_000_020, f"model:{tiny_model}", log) == 2
    rows = list(samples([log]))
    assert len({decision["color"] for decision, _, _ in rows}) == 2, "the model played both seats over the two games"
    metrics = evaluate(tiny_model, 2, opponent=f"model:{tiny_model}", seed=7_000_030)
    # Two greedy untrained models can stall until the generation cap, which abandons the game.
    assert metrics["games"] + metrics["abandoned"] == 4


def test_three_player_drafted_games(tiny_model, tmp_path):
    from tmbot.play import evaluate
    log = tmp_path / "three.jsonl.gz"
    assert play(tiny_model, 3, 7_000_040, "heuristic", log, players=3, draft=True) == 3
    rows = list(samples([log]))
    assert len({decision["color"] for decision, _, _ in rows}) == 3, "the model took each seat once"
    assert any("pass the rest" in decision["prompt"] for decision, _, _ in rows), "the games were drafted"
    metrics = evaluate(tiny_model, 1, seed=7_000_050, players=3, draft=True)
    assert metrics["games"] + metrics["abandoned"] == 3


def test_other_boards():
    from tmbot.harness import Harness
    milestones = set()

    def first_choice(decision):
        milestones.update(m["name"] for m in decision["observation"]["milestones"])
        return 0

    with Harness(seats=["stdio", "heuristic"], seed=7_000_080, board="amazonis planitia", observe=True) as harness:
        list(harness.play({0: first_choice}))
    assert milestones == {"Terran", "Landshaper", "Merchant3", "Sponsor", "Lobbyist"}


def test_mixed_boards(tiny_model, tmp_path):
    from tmbot.rl import evaluate_tables, generate
    logs = generate(tiny_model, tmp_path, games=2, workers=2, first_seed=7_000_090, temperature=1.0,
                    opponents=("heuristic",), boards=("tharsis", "amazonis planitia"))
    milestones = [{m["name"] for decision, _, _ in samples([log]) for m in decision["observation"]["milestones"]}
                  for log in logs]
    assert "Terraformer" in milestones[0] and "Landshaper" in milestones[1]
    metrics = evaluate_tables(tiny_model, 1, (2,), boards=("tharsis", "amazonis planitia"), seed=7_000_100)
    assert metrics["games_amazonis-planitia"] + metrics["abandoned_amazonis-planitia"] == 2
    assert "win_rate_tharsis" in metrics


def test_mixed_table_sizes(tiny_model, tmp_path):
    from tmbot.rl import evaluate_tables, generate
    logs = generate(tiny_model, tmp_path, games=2, workers=2, first_seed=7_000_060, temperature=1.0,
                    opponents=("self",), players=(3, 4), draft=True)
    assert sorted(len({decision["color"] for decision, _, _ in samples([log])}) for log in logs) == [3, 4]
    metrics = evaluate_tables(tiny_model, 1, (3, 4), seed=7_000_070)
    assert metrics["games_3p"] + metrics["abandoned_3p"] == 3
    assert metrics["games_4p"] + metrics["abandoned_4p"] == 4


def test_awr_weights():
    assert awr_weights(np.zeros(3), None) is None
    weights = awr_weights(np.array([-1.0, 0.0, 1.0, 5.0]), 0.5)
    np.testing.assert_allclose(weights[:3], np.exp([-2.0, 0.0, 2.0]), rtol=1e-5)
    assert weights[3] == 20.0


def test_gae_spans_monte_carlo_to_one_step():
    values = [0.5, 0.6, 0.4]
    np.testing.assert_allclose(gae(values, 1.0, 1.0), [0.5, 0.4, 0.6])
    np.testing.assert_allclose(gae(values, 1.0, 0.0), [0.1, -0.2, 0.6])
    np.testing.assert_allclose(gae(values, 0.0, 0.5), [0.1 + 0.5 * (-0.2 + 0.5 * -0.4), -0.2 + 0.5 * -0.4, -0.4])
    assert gae([], 1.0, 0.9) == []


def test_normalized_weights_ignore_scale():
    small = awr_weights(np.array([0.01, -0.01]), 1.0, scale=0.01)
    np.testing.assert_allclose(small, np.exp([1.0, -1.0]), rtol=1e-5)
