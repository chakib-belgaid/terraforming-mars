import json
import shutil
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="needs the torch extra")

from tmbot import model as mlx_model  # noqa: E402
from tmbot import torch_model  # noqa: E402
from tmbot.cards import CardTable  # noqa: E402
from tmbot.dataset import build  # noqa: E402
from tmbot.export_onnx import check, export  # noqa: E402
from tmbot.model import ModelConfig  # noqa: E402
from tmbot.selfplay import play  # noqa: E402
from tmbot.torch_train import total_loss, train  # noqa: E402

from test_encode import TABLE, card  # noqa: E402
from test_model import make_batch, make_model  # noqa: E402


def write_cards(tmp_path):
    path = tmp_path / "cards.json"
    path.write_text(json.dumps([card("Asteroid"), card("Comet", type="event")]))
    return path


def make_torch_model() -> torch_model.PolicyValueNet:
    config = ModelConfig(n_cards=len(TABLE), card_features=TABLE.features.shape[1], dim=16, hidden=32)
    return torch_model.PolicyValueNet(config, TABLE.features)


def torch_outputs(model, batch):
    with torch.no_grad():
        logits, value = model(torch_model.to_torch(batch))
    return logits.numpy(), value.numpy()


def mlx_outputs(model, batch):
    # On the CPU: MLX's GPU multiplies float32 matrices at lower precision.
    with mx.stream(mx.cpu):
        logits, value = model(mlx_model.to_mx(batch))
        return np.array(logits), np.array(value)


def assert_same_outputs(actual, expected):
    np.testing.assert_allclose(actual[0], expected[0], atol=1e-5)
    np.testing.assert_allclose(actual[1], expected[1], atol=1e-5)


def test_loads_mlx_models(tmp_path):
    model = make_model()
    mlx_model.save(model, write_cards(tmp_path), tmp_path / "mlx")
    loaded, cards = torch_model.load(tmp_path / "mlx")
    batch = make_batch()
    assert_same_outputs(torch_outputs(loaded, batch), mlx_outputs(model, batch))
    assert len(cards) == len(TABLE)


def test_saves_models_mlx_loads(tmp_path):
    model = make_torch_model()
    torch_model.save(model, write_cards(tmp_path), tmp_path / "torch")
    loaded, _ = mlx_model.load(tmp_path / "torch")
    batch = make_batch()
    assert_same_outputs(mlx_outputs(loaded, batch), torch_outputs(model, batch))


def test_learns_a_fixed_choice():
    torch.manual_seed(0)
    model = make_torch_model()
    batch = torch_model.to_torch(make_batch(target=2))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(60):
        optimizer.zero_grad()
        total_loss(model, batch).backward()
        optimizer.step()
    with torch.no_grad():
        logits, value = model(batch)
    assert int(logits[0].argmax()) == 2
    assert float(value[0, 0]) > 0


def test_onnx_matches_pytorch_at_other_sizes(tmp_path):
    model = make_torch_model().eval()
    export(model, TABLE, tmp_path / "model.onnx")
    # The export traces 3 choices; this batch pads 3 choices to 5.
    logit_diff, value_diff = check(model, tmp_path / "model.onnx", make_batch())
    assert logit_diff < 1e-5
    assert value_diff < 1e-5
    # The exporter's stack traces would publish local file paths.
    assert str(Path.home()) not in (tmp_path / "model.onnx").read_bytes().decode("latin-1")


def test_forward_value_matches_full_forward():
    model = make_torch_model().eval()
    batch = torch_model.to_torch(make_batch())
    with torch.no_grad():
        _, full_val = model(batch)
        state_only = {k: v for k, v in batch.items() if k.startswith("state_") or k == "prompt"}
        fast_val = model.forward_value(state_only)
    np.testing.assert_allclose(fast_val.numpy(), full_val.numpy(), atol=1e-6)


def test_v4_rich_batch_mlx_torch_onnx_parity(tmp_path):
    """MLX, PyTorch, and ONNX match < 1e-5 on a rich v4 batch with board tiles, mapSummary, twoHop, and awards."""
    from tmbot.encode import ChoiceEncoder, StateEncoder, decision_context, prompt_id
    from test_encode import OBSERVATION

    rich_obs = {
        **OBSERVATION,
        "board": [
            {"space": "05", "tile": "CITY", "owner": "red", "x": 2, "y": 1},
            {"space": "12", "tile": "GREENERY", "owner": "blue", "x": 5, "y": 3},
            {"space": "25", "tile": "OCEAN", "owner": None, "x": 4, "y": 4},
        ],
        "mapSummary": {
            "emptyLand": 28, "totalLand": 50, "legalCityCount": 14, "bestCityAdjGreenery": 2,
            "citySpots2PlusGreenery": 2, "bestCityAdjEmpty": 5, "bestCityAdjOcean": 3,
            "openSlotsMyCities": 4, "openSlotsOppCities": 3, "bestGreeneryNetCityVp": 1,
            "myCityVp": 2, "bestOppCityVp": 1,
        },
        "awards": [
            {"name": "Banker", "fundedBy": None, "scores": [0, 0]},
            {"name": "Thermalist", "fundedBy": None, "scores": [12, 10]},
        ],
        "awardFundingCost": 8,
    }
    rich_choices = [
        {"label": "Fund an award (8 M€) > Thermalist", "response": {"type": "option"}},
        {"label": "space 25", "response": {"type": "space", "spaceId": "25"}},
        {"label": "Pass for this generation", "response": {"type": "option"}},
    ]
    decision = {
        "prompt": "Take your next action",
        "observation": rich_obs,
        "choices": rich_choices,
        "spaces": {"25": {
            "type": "land", "bonus": ["STEEL"], "x": 4, "y": 4,
            "adjacent": {"ocean": 1, "greenery": 2, "city": 0, "otherTile": 0, "mine": 1, "opponents": 1, "emptyLand": 3},
            "twoHop": {
                "isLegalCity": 1, "adjLegalCitySpots": 2, "adjBlockedHighVpCitySpots": 1,
                "adjCityBlockedByMine": 1, "twoHopMyCity": 1, "twoHopOppCity": 1, "twoHopGreenery": 3,
            },
        }},
    }
    state = StateEncoder(TABLE).encode(rich_obs)
    choices = ChoiceEncoder(TABLE).encode(rich_choices, decision_context(decision))
    batch = {f"state_{k}": np.stack([v, v]) for k, v in state.items()}
    for k, v in choices.items():
        padded = np.zeros((5, *v.shape[1:]), dtype=v.dtype)
        padded[:len(v)] = v
        batch[f"choice_{k}"] = np.stack([padded, padded])
    batch["choice_mask"] = np.tile((np.arange(5) < len(rich_choices)).astype(np.float32), (2, 1))
    batch["prompt"] = np.asarray([prompt_id("Take your next action")] * 2, dtype=np.int16)

    torch.manual_seed(11)
    t_model = make_torch_model().eval()
    torch_model.save(t_model, write_cards(tmp_path), tmp_path / "v4_model")
    m_model, _ = mlx_model.load(tmp_path / "v4_model")
    assert_same_outputs(mlx_outputs(m_model, batch), torch_outputs(t_model, batch))

    onnx_path = tmp_path / "v4_model.onnx"
    export(t_model, TABLE, onnx_path)
    logit_diff, value_diff = check(t_model, onnx_path, batch)
    assert logit_diff < 1e-5
    assert value_diff < 1e-5


def test_onnx_policy_backward_compatible_with_v2_and_v3():
    from tmbot.harness import REPO_ROOT
    from tmbot.play import OnnxModelPolicy
    from test_encode import OBSERVATION

    model_dirs = [
        REPO_ROOT / "ml" / "models" / "v2-ppo-val",
        REPO_ROOT / "ml" / "models" / "v3-ppo-pilot-i6",
    ]
    present = [d for d in model_dirs if (d / "model.onnx").exists()]
    if not present:
        pytest.skip("no v2/v3 ONNX checkpoints present")

    decision = {
        "prompt": "Take your next action",
        "observation": {
            **OBSERVATION,
            "mapSummary": {
                "emptyLand": 30, "totalLand": 50, "legalCityCount": 20, "bestCityAdjGreenery": 1,
                "citySpots2PlusGreenery": 0, "bestCityAdjEmpty": 5, "bestCityAdjOcean": 2,
                "openSlotsMyCities": 3, "openSlotsOppCities": 2, "bestGreeneryNetCityVp": 1,
                "myCityVp": 2, "bestOppCityVp": 1,
            },
        },
        "choices": [
            {"label": "Pass for this generation", "response": {"type": "option"}},
            {"label": "Fund an award (8 M€) > Banker", "response": {"type": "option"}},
        ],
    }
    for model_dir in present:
        policy = OnnxModelPolicy(model_dir)
        logits = policy.logits(decision)
        assert logits.shape == (2,)
        assert np.isfinite(logits).all()
        assert policy(decision) in (0, 1)


@pytest.mark.skipif(shutil.which("npx") is None, reason="needs node to run the harness")
@pytest.mark.parametrize("temperature", [1.0, 0.85])
def test_fine_tunes_on_selfplay_shards(tmp_path, temperature):
    cards = CardTable.export(tmp_path / "cards.json")
    config = ModelConfig(n_cards=len(cards), card_features=cards.features.shape[1], dim=16, hidden=32)
    mlx_model.save(mlx_model.PolicyValueNet(config, cards.features), tmp_path / "cards.json", tmp_path / "start")
    log = tmp_path / "self.jsonl.gz"
    assert play(tmp_path / "start", 2, 7_100_000, "self", log, temperature=temperature) == 2
    shards = tmp_path / "shards"
    build([log], shards, cards, shard_size=200)
    shutil.copy(tmp_path / "cards.json", shards / "cards.json")

    metrics = train(
        shards, tmp_path / "next", epochs=1, batch_size=32, init=tmp_path / "start", ppo_clip=0.2,
        entropy_coef=0.01, normalize_advantages=True, value_only_dirs=[shards],
        policy_temperature=temperature, amp=False, log_every=10_000, device="cpu",
    )
    assert metrics["accuracy"] > 0
    assert metrics["ppo_init_ratio"] == pytest.approx(1.0, abs=1e-4)
    assert metrics["ppo_init_kl"] == pytest.approx(0.0, abs=1e-5)
    assert metrics["ppo_init_clip_frac"] == pytest.approx(0.0, abs=1e-5)
    assert metrics["ppo_entropy"] > 0
    model, _ = mlx_model.load(tmp_path / "next")
    logits, value = mlx_outputs(model, make_batch())
    assert np.isfinite(logits[:, :3]).all()
    assert value.shape == (2, 3) and np.isfinite(value).all()

    if temperature == 1.0 and torch.backends.mps.is_available():
        mps_metrics = train(
            shards, tmp_path / "next_mps", epochs=1, batch_size=32, init=tmp_path / "start", ppo_clip=0.2,
            entropy_coef=0.01, normalize_advantages=True, value_only_dirs=[shards],
            policy_temperature=temperature, amp=True, log_every=10_000, device="mps",
        )
        assert mps_metrics["ppo_init_ratio"] == pytest.approx(1.0, abs=2e-2)
        assert mps_metrics["ppo_init_kl"] < 1e-3
        assert np.isfinite(mps_metrics["policy_loss"])
