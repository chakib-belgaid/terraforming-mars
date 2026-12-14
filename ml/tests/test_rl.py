"""Self-play and advantage-weighted training on a tiny untrained model."""

import shutil

import numpy as np
import pytest

from tmbot.cards import CardTable, refresh_cards
from tmbot.dataset import DecisionDataset, build, gae, samples
from tmbot.model import ModelConfig, PolicyValueNet, save
from tmbot.rl import (
    DEFAULT_V2_ANCHOR, V4_DRAFT_WEIGHT, V4_SIZE_WEIGHTS,
    discover_completed_iterations, parse_size_weights, plan_rollout_jobs, rollout_coverage_summary, run,
)
from tmbot.selfplay import play, sample_choice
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

    with Harness(seats=["stdio", "heuristic"], seed=7_000_080, boards=("amazonis planitia",),
                 observe=True) as harness:
        list(harness.play({0: first_choice}))
    assert milestones == {"Terran", "Landshaper", "Merchant3", "Sponsor", "Lobbyist"}


def test_mixed_boards(tiny_model, tmp_path):
    from tmbot.rl import evaluate_tables, generate
    logs = generate(tiny_model, tmp_path, games=2, workers=1, first_seed=7_000_090, temperature=1.0,
                    opponents=("self",), boards=("tharsis", "amazonis planitia"))
    names = {m["name"] for decision, _, _ in samples(logs) for m in decision["observation"]["milestones"]}
    assert {"Terraformer", "Landshaper"} <= names, "the two seeds played different boards"
    metrics = evaluate_tables(tiny_model, 2, (2,), boards=("tharsis", "amazonis planitia"), seed=7_000_100)
    assert metrics["games"] + metrics["abandoned"] == 4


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


def test_outcomes_computes_normalized_multiplayer_rank():
    from tmbot.dataset import outcomes
    result = {
        "winners": ["red"],
        "players": [
            {"color": "red", "victoryPoints": 80, "megacredits": 10},
            {"color": "blue", "victoryPoints": 70, "megacredits": 5},
            {"color": "green", "victoryPoints": 70, "megacredits": 5},
            {"color": "yellow", "victoryPoints": 50, "megacredits": 0},
        ],
    }
    out = outcomes(result)
    assert out["red"]["rank"] == 1.0
    assert out["yellow"]["rank"] == 0.0
    np.testing.assert_allclose(out["blue"]["rank"], 0.5)
    np.testing.assert_allclose(out["green"]["rank"], 0.5)


def test_outcomes_handles_solo_win_and_loss():
    from tmbot.dataset import composite_reward, outcomes

    solo_win = outcomes({
        "winners": ["blue"],
        "players": [{"color": "blue", "victoryPoints": 72, "megacredits": 10}],
    })
    assert solo_win["blue"] == {"won": 1.0, "margin": 0.0, "vp": 72.0, "rank": 1.0}
    np.testing.assert_allclose(
        composite_reward(solo_win["blue"]["won"], solo_win["blue"]["margin"], solo_win["blue"]["rank"]),
        0.95,
    )

    solo_loss = outcomes({
        "winners": [],
        "players": [{"color": "blue", "victoryPoints": 55, "megacredits": 10}],
    })
    assert solo_loss["blue"] == {"won": 0.0, "margin": 0.0, "vp": 55.0, "rank": 0.0}
    np.testing.assert_allclose(
        composite_reward(solo_loss["blue"]["won"], solo_loss["blue"]["margin"], solo_loss["blue"]["rank"]),
        0.05,
    )


def test_ppo_and_value_replay_training(tiny_model, tmp_path):
    from tmbot.train import normalize_advantages_by_players
    logs = [tmp_path / "self.jsonl.gz"]
    assert play(tiny_model, 2, 7_000_200, "self", logs[0]) == 2
    shards = tmp_path / "shards"
    build(logs, shards, CardTable.load(tiny_model / "cards.json"), shard_size=200, lam=0.8)
    shutil.copy(tiny_model / "cards.json", shards / "cards.json")
    ds = DecisionDataset(sorted(shards.glob("shard-*.npz")))
    assert "logp" in ds.arrays and "rank" in ds.arrays
    assert (ds.arrays["logp"] <= 0).all()

    metrics = train(
        shards, tmp_path / "ppo", epochs=1, batch_size=32, init=tiny_model,
        ppo_clip=0.2, entropy_coef=0.01, normalize_advantages=True,
        value_only_dirs=[shards], log_every=10_000,
    )
    assert metrics["accuracy"] > 0
    assert metrics["ppo_init_ratio"] == pytest.approx(1.0, abs=1e-4)
    assert metrics["ppo_init_kl"] == pytest.approx(0.0, abs=1e-5)
    assert metrics["ppo_init_clip_frac"] == pytest.approx(0.0, abs=1e-5)
    assert metrics["ppo_entropy"] > 0
    assert (tmp_path / "ppo" / "model.safetensors").exists()

    # Per-table-size normalization standardizes each player-count group independently.
    adv = np.array([1.0, 3.0, 10.0, 30.0], dtype=np.float32)
    globs = np.zeros((4, 10), dtype=np.float32)
    globs[:2, 6] = 2 / 5
    globs[2:, 6] = 4 / 5
    normed = normalize_advantages_by_players(adv, globs)
    np.testing.assert_allclose(normed, [-1.0, 1.0, -1.0, 1.0], atol=1e-5)


@pytest.mark.parametrize("temperature", [0.0, 0.5, 0.85, 1.0, 2.0])
def test_sampled_logp_matches_behavior_policy(temperature):
    logits = np.array([2.0, -1.0, 0.5, 3.0])
    rng = np.random.default_rng(0)
    z = logits - logits.max()
    expected = z - np.log(np.exp(z).sum()) if temperature <= 0 else (z / temperature) - np.log(np.exp(z / temperature).sum())
    for _ in range(20):
        choice, logp = sample_choice(logits, temperature, rng)
        assert logp == pytest.approx(expected[choice])


@pytest.mark.parametrize("sizes,n_opponents,workers,games", [
    ((2, 3, 4, 5), 6, 20, 1400),
    ((2, 3, 4, 5), 4, 20, 1400),
    ((2, 3, 4, 5), 5, 20, 1400),
    ((2,), 3, 12, 120),
    ((2, 3), 1, 8, 80),
])
def test_rollout_plan_balances_every_size_opponent_and_draft(sizes, n_opponents, workers, games):
    opponents = tuple(f"opp{i}" for i in range(n_opponents))
    jobs = plan_rollout_jobs(
        games=games, workers=workers, first_seed=100, opponents=opponents, players=sizes, draft_mix=True,
    )
    assert sum(j.games for j in jobs) == games
    assert len(jobs) >= min(workers, games)
    # Contiguous, unique seeds across all jobs.
    cursor = 100
    for job in jobs:
        assert job.seed == cursor
        cursor += job.games
    assert cursor == 100 + games

    counts: dict[tuple[int, str, bool], int] = {}
    for job in jobs:
        key = (job.players, job.opponent, job.draft)
        counts[key] = counts.get(key, 0) + job.games
    for s in sizes:
        for o in opponents:
            assert counts.get((s, o, True), 0) > 0
            assert counts.get((s, o, False), 0) > 0
            assert abs(counts[(s, o, True)] - counts[(s, o, False)]) <= 1
    total_draft = sum(j.games for j in jobs if j.draft)
    total_nodraft = sum(j.games for j in jobs if not j.draft)
    assert abs(total_draft - total_nodraft) <= 1
    summary = rollout_coverage_summary(jobs)
    assert summary["total_games"] == games


def test_run_refuses_overwrite_and_resumes_cleanly(tiny_model, tmp_path):
    out = tmp_path / "run"
    history = run(
        init=tiny_model, out=out, iterations=1, games=2, workers=2, epochs=1, learning_rate=1e-4,
        beta=1.0, temperature=1.0, eval_games=1, seed=7_200_000, players=(2,), eval_seed=7_300_000,
        backend="mlx", batch_size=16, league=True,
    )
    assert [h["iteration"] for h in history] == [0, 1]
    assert history[-1]["vs_start_games"] + history[-1]["vs_start_abandoned"] == 2
    assert (out / "run_config.json").exists()
    assert discover_completed_iterations(out) == [0, 1]

    with pytest.raises(FileExistsError):
        run(
            init=tiny_model, out=out, iterations=2, games=2, workers=2, epochs=1, learning_rate=1e-4,
            beta=1.0, temperature=1.0, eval_games=1, seed=7_200_000, players=(2,), eval_seed=7_300_000,
            backend="mlx", batch_size=16, league=True, resume=False,
        )

    # Simulate an interrupted iter-02 checkpoint on disk without a matching history.jsonl entry.
    shutil.copytree(out / "iter-01", out / "iter-02")
    resumed = run(
        init=tiny_model, out=out, iterations=2, games=2, workers=2, epochs=1, learning_rate=1e-4,
        beta=1.0, temperature=1.0, eval_games=1, seed=7_200_000, players=(2,), eval_seed=7_300_000,
        backend="mlx", batch_size=16, league=True, resume=True,
    )
    assert [h["iteration"] for h in resumed] == [0, 1, 2]
    assert resumed[-1]["vs_start_games"] + resumed[-1]["vs_start_abandoned"] == 2
    assert "train_ppo_kl" in resumed[-1]


def test_evaluate_parallel_preserves_vs_start_games_and_abandoned(monkeypatch, tmp_path):
    import json
    from tmbot import rl

    class FakeProc:
        returncode = 0

        def __init__(self, payload):
            self._payload = payload

        def communicate(self):
            return json.dumps(self._payload) + "\n", ""

    payloads = [
        {"games": 48.0, "win_rate": 0.75, "margin": 17.0, "abandoned": 0.0},
        {"games": 47.0, "win_rate": 0.60, "margin": 1.5, "abandoned": 1.0},
        {"games": 95.0, "win_rate": 0.25, "margin": -9.0, "abandoned": 1.0},
    ]
    it = iter(payloads)
    monkeypatch.setattr(rl.subprocess, "Popen", lambda *a, **kw: FakeProc(next(it)))

    metrics = rl._evaluate_parallel(
        tmp_path,
        24,
        [
            (2, "heuristic", "_2p"),
            (2, "model:start", "vs_start__2p"),
            (4, "model:start", "vs_start__4p"),
        ],
    )
    assert metrics["games_2p"] == 48.0 and metrics["abandoned_2p"] == 0.0
    assert metrics["vs_start_games_2p"] == 47.0 and metrics["vs_start_abandoned_2p"] == 1.0
    assert metrics["vs_start_win_rate_2p"] == 0.60 and metrics["vs_start_margin_2p"] == 1.5
    assert metrics["vs_start_games_4p"] == 95.0 and metrics["vs_start_abandoned_4p"] == 1.0


def test_refresh_cards_validates_alignment_and_updates(tiny_model, tmp_path):
    import json
    copy = tmp_path / "model"
    shutil.copytree(tiny_model, copy)
    changed, diff_rows = refresh_cards(copy)
    assert not changed and diff_rows == 0

    # Mutating a card's numeric feature should be repaired cleanly.
    cards_path = copy / "cards.json"
    records = json.loads(cards_path.read_text())
    records[0]["cost"] = records[0]["cost"] + 99
    cards_path.write_text(json.dumps(records))
    changed, diff_rows = refresh_cards(copy)
    assert changed and diff_rows == 1

    # Mismatched model schema (e.g. v2 card_features=88) must be rejected without modifying cards.json.
    cfg_path = copy / "config.json"
    orig_cfg = cfg_path.read_text()
    orig_cards = cards_path.read_text()
    cfg = json.loads(orig_cfg)
    cfg["card_features"] = 88
    cfg_path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="config.json"):
        refresh_cards(copy)
    assert cards_path.read_text() == orig_cards
    cfg_path.write_text(orig_cfg)

    # Dropping a card (ID misalignment) must be rejected without modifying the file.
    records.pop()
    cards_path.write_text(json.dumps(records))
    with pytest.raises(ValueError):
        refresh_cards(copy)


def test_mlx_value_replay_step_does_not_mutate_policy_only_weights():
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from tmbot.train import _prune_value_only_grads, total_loss, value_only_loss
    from test_encode import TABLE
    from test_model import make_batch

    cfg = ModelConfig(n_cards=len(TABLE), card_features=TABLE.features.shape[1], dim=16, hidden=32)
    model = PolicyValueNet(cfg, TABLE.features)
    opt = optim.AdamW(learning_rate=1e-3, weight_decay=0.01)
    batch = to_mx_helper(make_batch())
    # Take one policy step first so AdamW has non-zero momentum on every parameter.
    _, gp = nn.value_and_grad(model, total_loss)(model, batch)
    opt.update(model, gp)
    mx.eval(model.parameters(), opt.state)

    before = {k: np.array(v, copy=True) for k, v in nn.utils.tree_flatten(model.trainable_parameters())}
    _, gv = nn.value_and_grad(model, value_only_loss)(model, batch)
    opt.update(model, _prune_value_only_grads(gv))
    mx.eval(model.parameters(), opt.state)
    after = {k: np.array(v, copy=True) for k, v in nn.utils.tree_flatten(model.trainable_parameters())}

    for key in before:
        is_policy_only = (
            key.startswith(("choice_blocks.", "scorer.", "scorer_norm."))
            or (key.startswith("choice_encoder.") and not key.startswith("choice_encoder.cards."))
            or key.startswith((
                "state_encoder.mem_role.",
                "state_encoder.hand_mem_",
                "state_encoder.my_tab_mem_",
                "state_encoder.pending_mem_",
                "state_encoder.board_mem_",
            ))
        )
        if is_policy_only:
            np.testing.assert_array_equal(after[key], before[key], err_msg=f"policy-only param {key} mutated")
    # Confirm board_mem weights were actually present and checked.
    assert any(k.startswith("state_encoder.board_mem_") for k in before)
    # Shared CardEncoder weights must still update and remain identical across both views.
    assert not np.array_equal(
        after["choice_encoder.cards.project.weight"], before["choice_encoder.cards.project.weight"],
    )
    np.testing.assert_array_equal(
        after["choice_encoder.cards.project.weight"], after["state_encoder.cards.project.weight"],
    )


def to_mx_helper(batch):
    from tmbot.model import to_mx
    return to_mx(batch)


def test_rollout_plan_v4_size_and_draft_weights():
    opponents = ("self", "heuristic", "rush", "model:iter-00", "onnx:v2-ppo-val")
    jobs = plan_rollout_jobs(
        games=1400,
        workers=20,
        first_seed=500,
        opponents=opponents,
        players=(2, 3, 4, 5),
        draft_mix=True,
        draft_weight=V4_DRAFT_WEIGHT,
        size_weights=V4_SIZE_WEIGHTS,
    )
    assert sum(j.games for j in jobs) == 1400
    cursor = 500
    for job in jobs:
        assert job.seed == cursor
        cursor += job.games
    assert cursor == 500 + 1400

    counts: dict[tuple[int, str, bool], int] = {}
    for job in jobs:
        key = (job.players, job.opponent, job.draft)
        counts[key] = counts.get(key, 0) + job.games
    for s in (2, 3, 4, 5):
        for o in opponents:
            assert counts.get((s, o, True), 0) >= 1
            assert counts.get((s, o, False), 0) >= 1
            assert counts[(s, o, True)] > counts[(s, o, False)]

    draft_3p_4p = sum(j.games for j in jobs if j.draft and j.players in (3, 4))
    assert draft_3p_4p / 1400 > 0.35

    # Unlisted sizes in a partial size_weights dict must fall back to _size_weight without KeyError.
    partial_jobs = plan_rollout_jobs(
        games=20, workers=4, first_seed=1, opponents=("self",), players=(1, 2, 3),
        draft_mix=True, draft_weight=1.5, size_weights={3: 2.0},
    )
    assert sum(j.games for j in partial_jobs) == 20
    assert parse_size_weights("2:1.0,3:1.8,4:2.0,5:1.4") == V4_SIZE_WEIGHTS


def test_rush_opponent_plays_valid_games(tiny_model, tmp_path):
    log = tmp_path / "rush.jsonl.gz"
    assert play(tiny_model, 2, 7_400_000, "rush", log, players=3, draft=True) == 2
    rows = list(samples([log]))
    assert len(rows) > 50


def test_evaluate_parallel_preserves_vs_v2_and_league_wiring(monkeypatch, tmp_path):
    import json
    from tmbot import rl

    class FakeProc:
        returncode = 0

        def __init__(self, payload):
            self._payload = payload

        def communicate(self):
            return json.dumps(self._payload) + "\n", ""

    payloads = [
        {"games": 20.0, "win_rate": 0.65, "margin": 8.0, "abandoned": 0.0},
        {"games": 20.0, "win_rate": 0.55, "margin": 2.0, "abandoned": 0.0},
        {"games": 20.0, "win_rate": 0.60, "margin": 5.0, "abandoned": 1.0},
    ]
    it = iter(payloads)
    monkeypatch.setattr(rl.subprocess, "Popen", lambda *a, **kw: FakeProc(next(it)))

    metrics = rl._evaluate_parallel(
        tmp_path,
        10,
        [
            (3, "heuristic", "_3p"),
            (3, "model:start", "vs_start__3p"),
            (3, "onnx:v2", "vs_v2__3p"),
        ],
    )
    assert metrics["vs_v2_win_rate_3p"] == 0.60
    assert metrics["vs_v2_margin_3p"] == 5.0
    assert metrics["vs_v2_abandoned_3p"] == 1.0

    # Verify league opponent deduplication and include_rush gating via mocked run().
    fake_init = tmp_path / "init"
    fake_init.mkdir()
    (fake_init / "model.safetensors").write_bytes(b"0")
    (fake_init / "config.json").write_text("{}")
    (fake_init / "cards.json").write_text("[]")
    fake_v2 = tmp_path / "v2"
    fake_v2.mkdir()
    (fake_v2 / "model.onnx").write_bytes(b"0")

    seen_opponents: list[list[str]] = []
    seen_eval_jobs: list[list[tuple[int, str, str]]] = []

    def fake_generate(_model, out_dir, _games, _workers, _seed, _temp, opponents, *_a, **_kw):
        out_dir.mkdir(parents=True, exist_ok=True)
        seen_opponents.append(list(opponents))
        return []

    def fake_build(_logs, shards, _cards, **_kw):
        shards.mkdir(parents=True, exist_ok=True)

    def fake_train(_shards, nxt, **_kw):
        nxt.mkdir(parents=True, exist_ok=True)
        (nxt / "model.safetensors").write_bytes(b"0")
        (nxt / "config.json").write_text("{}")
        (nxt / "cards.json").write_text("[]")
        return {"accuracy": 0.5, "win_accuracy": 0.6, "ppo_kl": 0.001}

    def fake_eval_parallel(_model, _games, jobs, **_kw):
        seen_eval_jobs.append(list(jobs))
        return {"win_rate": 0.5, "vs_start_win_rate": 0.5, "vs_v2_win_rate": 0.5}

    monkeypatch.setattr(rl, "generate", fake_generate)
    monkeypatch.setattr(rl, "build", fake_build)
    monkeypatch.setattr(rl, "CardTable", type("CT", (), {"load": staticmethod(lambda _p: None)}))
    monkeypatch.setattr(rl, "trainer", lambda _b: fake_train)
    monkeypatch.setattr(rl, "evaluate_tables", lambda *_a, **_kw: {"win_rate": 0.5})
    monkeypatch.setattr(rl, "_evaluate_parallel", fake_eval_parallel)

    # 1. League with v2_anchor + non-normalized duplicate extra_opponents + include_rush=True
    dup_v2 = f"onnx:{fake_v2 / '..' / 'v2'}"
    out1 = tmp_path / "out1"
    rl.run(
        init=fake_init, out=out1, iterations=1, games=4, workers=1, epochs=1, learning_rate=1e-4,
        beta=1.0, temperature=1.0, eval_games=1, league=True, players=(3,),
        extra_opponents=(dup_v2,), include_rush=True, v2_anchor=fake_v2,
        draft_weight=V4_DRAFT_WEIGHT, size_weights=V4_SIZE_WEIGHTS,
    )
    assert "rush" in seen_opponents[-1]
    assert sum(1 for o in seen_opponents[-1] if o.startswith("onnx:")) == 1
    assert any(j[2].startswith("vs_v2_") for j in seen_eval_jobs[-1])
    cfg1 = json.loads((out1 / "run_config.json").read_text())
    assert cfg1["draft_weight"] == V4_DRAFT_WEIGHT
    assert cfg1["include_rush"] is True
    assert cfg1["v2_anchor"] == str(fake_v2)

    # 2. Non-league with include_rush=False excludes rush
    out2 = tmp_path / "out2"
    rl.run(
        init=fake_init, out=out2, iterations=1, games=4, workers=1, epochs=1, learning_rate=1e-4,
        beta=1.0, temperature=1.0, eval_games=1, league=False, players=(2,),
        include_rush=False, v2_anchor=None,
    )
    assert "rush" not in seen_opponents[-1]
    assert DEFAULT_V2_ANCHOR.name == "v2-ppo-val"
