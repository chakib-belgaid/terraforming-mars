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


@pytest.mark.skipif(shutil.which("npx") is None, reason="needs node to run the harness")
def test_fine_tunes_on_selfplay_shards(tmp_path):
    cards = CardTable.export(tmp_path / "cards.json")
    config = ModelConfig(n_cards=len(cards), card_features=cards.features.shape[1], dim=16, hidden=32)
    mlx_model.save(mlx_model.PolicyValueNet(config, cards.features), tmp_path / "cards.json", tmp_path / "start")
    log = tmp_path / "self.jsonl.gz"
    assert play(tmp_path / "start", 2, 7_100_000, "self", log) == 2
    shards = tmp_path / "shards"
    build([log], shards, cards, shard_size=200)
    shutil.copy(tmp_path / "cards.json", shards / "cards.json")

    metrics = train(shards, tmp_path / "next", epochs=1, batch_size=32, init=tmp_path / "start", ppo_clip=0.2,
                    entropy_coef=0.01, normalize_advantages=True, log_every=10_000, device="cpu")
    assert metrics["accuracy"] > 0
    model, _ = mlx_model.load(tmp_path / "next")
    logits, value = mlx_outputs(model, make_batch())
    assert np.isfinite(logits[:, :3]).all()
    assert value.shape == (2, 3) and np.isfinite(value).all()
