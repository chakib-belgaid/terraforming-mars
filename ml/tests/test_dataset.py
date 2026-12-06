"""End-to-end: plays real harness games, builds shards, and loads batches."""

import shutil

import numpy as np
import pytest

from tmbot.cards import CardTable
from tmbot.dataset import DecisionDataset, build, samples
from tmbot.generate import generate
from tmbot.model import ModelConfig, PolicyValueNet, to_mx

pytestmark = pytest.mark.skipif(shutil.which("npx") is None, reason="needs node to run the harness")


@pytest.fixture(scope="module")
def logs(tmp_path_factory):
    return generate(games=4, workers=2, out_dir=tmp_path_factory.mktemp("raw"))


@pytest.fixture(scope="module")
def cards(tmp_path_factory):
    return CardTable.export(tmp_path_factory.mktemp("cards") / "cards.json")


def test_card_export_covers_the_engine(cards):
    assert len(cards) > 900
    assert cards.id("Comet") > 1


def test_every_sample_has_an_outcome(logs):
    rows = list(samples(logs))
    assert len(rows) > 100
    colors = {decision["color"] for decision, _, _ in rows}
    assert len(colors) == 2
    for decision, choice, outcome in rows:
        assert 0 <= choice < len(decision["choices"])
        assert outcome["won"] in (0.0, 0.5, 1.0)


def test_shards_round_trip_into_padded_batches(logs, cards, tmp_path):
    writer = build(logs, tmp_path, cards, shard_size=300)
    assert len(writer.paths) > 1
    dataset = DecisionDataset(writer.paths)
    assert len(dataset) == len(list(samples(logs))) - writer.skipped

    batch = dataset.batch(np.arange(0, len(dataset), 7))
    rows = len(batch["target"])
    width = batch["choice_mask"].shape[1]
    assert batch["choice_kind"].shape == (rows, width)
    assert batch["choice_numeric"].shape[:2] == (rows, width)
    chosen = batch["choice_mask"][np.arange(rows), batch["target"]]
    assert chosen.all(), "the chosen index must point at a real choice"
    assert ((batch["won"] == 1) | (batch["won"] == 0) | (batch["won"] == 0.5)).all()

    state_batch = dataset.batch_state_only(np.arange(0, 16))
    assert not any(k.startswith("choice_") for k in state_batch)
    assert state_batch["state_globals"].shape[0] == 16
    assert "won" in state_batch and "prompt" in state_batch

    rng = np.random.default_rng(0)
    buckets = dataset.bucketed_batches(32, rng, megabatch_mult=8)
    assert len(buckets) == len(dataset) // 32
    seen = np.concatenate(buckets)
    assert len(np.unique(seen)) == len(seen)
    mean_bucket_width = float(np.mean([dataset.counts[b].max() for b in buckets]))
    rand_order = rng.permutation(len(dataset))[:len(seen)]
    mean_rand_width = float(np.mean([dataset.counts[rand_order[i:i + 32]].max() for i in range(0, len(seen), 32)]))
    assert mean_bucket_width <= mean_rand_width


def test_model_accepts_dataset_batches(logs, cards, tmp_path):
    writer = build(logs, tmp_path, cards)
    dataset = DecisionDataset(writer.paths)
    batch = dataset.batch(np.arange(16))
    model = PolicyValueNet(ModelConfig(n_cards=len(cards), card_features=cards.features.shape[1], dim=16, hidden=32), cards.features)
    logits, value = model(to_mx(batch))
    assert logits.shape == batch["choice_mask"].shape
    assert value.shape == (16, 3)


def test_samples_excludes_undone_games(tmp_path):
    import json

    log_path = tmp_path / "human.jsonl"
    decision = lambda gid: {
        "type": "decision",
        "decision": {
            "gameId": gid,
            "step": 0,
            "generation": 1,
            "phase": "action",
            "color": "red",
            "prompt": "Pick",
            "choices": [{"label": "Pass"}],
            "observation": {"hand": []},
        },
        "choice": 0,
    }
    result = lambda gid: {
        "type": "result",
        "result": {
            "gameId": gid,
            "finished": True,
            "generation": 1,
            "players": [
                {"color": "red", "victoryPoints": 30},
                {"color": "blue", "victoryPoints": 20},
            ],
            "winners": ["red"],
        },
    }
    rows = [
        decision("g-undone"),
        {"type": "undo", "gameId": "g-undone"},
        decision("g-undone"),
        result("g-undone"),
        decision("g-clean"),
        result("g-clean"),
    ]
    log_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    yielded = list(samples([log_path]))
    assert [d["gameId"] for d, _, _ in yielded] == ["g-clean"]


def test_samples_labels_solo_win_and_loss(tmp_path):
    import json

    log_path = tmp_path / "solo.jsonl"
    decision = lambda gid: {
        "type": "decision",
        "decision": {
            "gameId": gid,
            "step": 0,
            "generation": 14,
            "phase": "action",
            "color": "blue",
            "prompt": "Pick",
            "choices": [{"label": "Pass"}],
            "observation": {"hand": []},
        },
        "choice": 0,
    }
    rows = [
        decision("g-solo-loss"),
        {
            "type": "result",
            "result": {
                "gameId": "g-solo-loss",
                "finished": True,
                "generation": 14,
                "players": [{"color": "blue", "victoryPoints": 55, "megacredits": 4}],
                "winners": [],
            },
        },
        decision("g-solo-win"),
        {
            "type": "result",
            "result": {
                "gameId": "g-solo-win",
                "finished": True,
                "generation": 14,
                "players": [{"color": "blue", "victoryPoints": 72, "megacredits": 4}],
                "winners": ["blue"],
            },
        },
    ]
    log_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    by_game = {d["gameId"]: outcome for d, _, outcome in samples([log_path])}
    assert by_game["g-solo-loss"]["won"] == 0.0
    assert by_game["g-solo-loss"]["rank"] == 0.0
    assert by_game["g-solo-loss"]["margin"] == 0.0
    assert by_game["g-solo-loss"]["vp"] == 55.0
    assert by_game["g-solo-win"]["won"] == 1.0
    assert by_game["g-solo-win"]["rank"] == 1.0
    assert by_game["g-solo-win"]["margin"] == 0.0
    assert by_game["g-solo-win"]["vp"] == 72.0
