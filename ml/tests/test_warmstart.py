import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

torch = pytest.importorskip("torch", reason="needs the torch extra")

from tmbot import model as mlx_model  # noqa: E402
from tmbot import torch_model  # noqa: E402
from tmbot.encode import AWARD_FEATURES, CHOICE_FEATURES, GLOBAL_FEATURES, PLAYER_FEATURES  # noqa: E402
from tmbot.model import ModelConfig  # noqa: E402
from tmbot.torch_train import total_loss  # noqa: E402
from tmbot.warmstart import (  # noqa: E402
    AWARD_PREFIX_WIDTH,
    V3_AWARD_FEATURES,
    V3_CHOICE_FEATURES,
    V3_GLOBAL_FEATURES,
    V3_MEM_ROLES,
    V3_PLAYER_FEATURES,
    V4_NEW_KEYS,
    transfer_v3_to_v4,
)

from test_encode import TABLE, card  # noqa: E402
from test_model import make_batch  # noqa: E402


def _make_synthetic_v3_checkpoint(src_dir: Path, dim: int = 16, hidden: int = 32) -> dict[str, np.ndarray]:
    """Builds a synthetic v3-shaped safetensors checkpoint matching PolicyValueNet v3 exact tensor shapes."""
    src_dir.mkdir(parents=True, exist_ok=True)
    cards_path = src_dir / "cards.json"
    cards_path.write_text(json.dumps([card("Asteroid"), card("Comet", type="event")]))
    cfg = ModelConfig(n_cards=len(TABLE), card_features=TABLE.features.shape[1], dim=dim, hidden=hidden)
    cfg.save(src_dir / "config.json")

    torch.manual_seed(42)
    v4_model = torch_model.PolicyValueNet(cfg, TABLE.features)
    v3_weights: dict[str, np.ndarray] = {}
    for key, tensor in v4_model.state_dict().items():
        if key in V4_NEW_KEYS:
            continue
        arr = tensor.detach().cpu().numpy().copy()
        if key == "state_encoder.global_proj.weight":
            arr = arr[:, :V3_GLOBAL_FEATURES].copy()
        elif key == "state_encoder.player_proj.weight":
            # v3 player_proj took concat([v3_player_features(46), tab_pool(dim)]).
            arr = np.concatenate([arr[:, :V3_PLAYER_FEATURES], arr[:, PLAYER_FEATURES:]], axis=1).copy()
        elif key == "state_encoder.award_proj.weight":
            arr = arr[:, :AWARD_PREFIX_WIDTH + V3_AWARD_FEATURES].copy()
        elif key == "choice_encoder.numeric.weight":
            arr = arr[:, :V3_CHOICE_FEATURES].copy()
        elif key == "state_encoder.mem_role.weight":
            arr = arr[:V3_MEM_ROLES, :].copy()
        v3_weights[key] = arr

    save_file(v3_weights, str(src_dir / "model.safetensors"))
    return v3_weights


def test_transfer_v3_to_v4_exact_column_alignment_and_zero_padding(tmp_path):
    v3_dir = tmp_path / "v3"
    v4_dir = tmp_path / "v4"
    v3_weights = _make_synthetic_v3_checkpoint(v3_dir, dim=16, hidden=32)

    info = transfer_v3_to_v4(v3_dir, v4_dir, board_mem_scale=0.05, seed=7)
    assert info["initialized_new"] == sorted(V4_NEW_KEYS)
    assert info["widened"] == sorted([
        "choice_encoder.numeric.weight",
        "state_encoder.award_proj.weight",
        "state_encoder.global_proj.weight",
        "state_encoder.mem_role.weight",
        "state_encoder.player_proj.weight",
    ])

    v4_weights = load_file(str(v4_dir / "model.safetensors"))

    # Global, award, choice_numeric: exact prefix match + zero trailing columns.
    np.testing.assert_array_equal(
        v4_weights["state_encoder.global_proj.weight"][:, :V3_GLOBAL_FEATURES],
        v3_weights["state_encoder.global_proj.weight"],
    )
    assert np.all(v4_weights["state_encoder.global_proj.weight"][:, V3_GLOBAL_FEATURES:] == 0.0)

    v3_award_w = AWARD_PREFIX_WIDTH + V3_AWARD_FEATURES
    np.testing.assert_array_equal(
        v4_weights["state_encoder.award_proj.weight"][:, :v3_award_w],
        v3_weights["state_encoder.award_proj.weight"],
    )
    assert np.all(v4_weights["state_encoder.award_proj.weight"][:, v3_award_w:] == 0.0)

    np.testing.assert_array_equal(
        v4_weights["choice_encoder.numeric.weight"][:, :V3_CHOICE_FEATURES],
        v3_weights["choice_encoder.numeric.weight"],
    )
    assert np.all(v4_weights["choice_encoder.numeric.weight"][:, V3_CHOICE_FEATURES:] == 0.0)

    # player_proj: first 46 features match, [46:49] are zero, and tab_pool shifts cleanly by +3.
    p_v4 = v4_weights["state_encoder.player_proj.weight"]
    p_v3 = v3_weights["state_encoder.player_proj.weight"]
    np.testing.assert_array_equal(p_v4[:, :V3_PLAYER_FEATURES], p_v3[:, :V3_PLAYER_FEATURES])
    assert np.all(p_v4[:, V3_PLAYER_FEATURES:PLAYER_FEATURES] == 0.0)
    np.testing.assert_array_equal(p_v4[:, PLAYER_FEATURES:], p_v3[:, V3_PLAYER_FEATURES:])

    # mem_role and board_mem_norm initialization.
    np.testing.assert_array_equal(
        v4_weights["state_encoder.mem_role.weight"][:V3_MEM_ROLES],
        v3_weights["state_encoder.mem_role.weight"],
    )
    assert np.all(v4_weights["state_encoder.mem_role.weight"][V3_MEM_ROLES:] == 0.0)
    np.testing.assert_allclose(v4_weights["state_encoder.board_mem_norm.weight"], 0.05)
    assert np.all(v4_weights["state_encoder.board_mem_norm.bias"] == 0.0)

    # Both PyTorch and MLX load the transferred checkpoint cleanly with matching outputs.
    t_model, _ = torch_model.load(v4_dir)
    m_model, _ = mlx_model.load(v4_dir)
    batch = make_batch()
    with torch.no_grad():
        t_logits, t_val = t_model(torch_model.to_torch(batch))
    with mx.stream(mx.cpu):
        m_logits, m_val = m_model(mlx_model.to_mx(batch))
        m_logits_np, m_val_np = np.array(m_logits), np.array(m_val)
    np.testing.assert_allclose(t_logits.numpy(), m_logits_np, atol=1e-5)
    np.testing.assert_allclose(t_val.numpy(), m_val_np, atol=1e-5)


def test_transferred_v4_new_features_and_board_mem_receive_gradients(tmp_path):
    v3_dir = tmp_path / "v3"
    v4_dir = tmp_path / "v4"
    _make_synthetic_v3_checkpoint(v3_dir, dim=16, hidden=32)
    transfer_v3_to_v4(v3_dir, v4_dir, board_mem_scale=0.05, seed=3)

    model, _ = torch_model.load(v4_dir)
    model.train()
    raw = make_batch(target=1)
    # Activate new v4 feature slots and occupied board tiles so every new parameter receives gradient.
    raw["state_globals"][:, V3_GLOBAL_FEATURES:] = 0.5
    raw["state_players"][:, :, V3_PLAYER_FEATURES:PLAYER_FEATURES] = 0.5
    raw["state_award_features"][:, :, V3_AWARD_FEATURES:AWARD_FEATURES] = 0.5
    raw["choice_numeric"][:, :, V3_CHOICE_FEATURES:CHOICE_FEATURES] = 0.5
    raw["state_board_tile"][:, 0] = 1
    raw["state_board_owner"][:, 0] = 1
    raw["state_board_tile"][:, 1] = 3
    raw["state_board_owner"][:, 1] = 2

    batch = torch_model.to_torch(raw)
    loss = total_loss(model, batch)
    loss.backward()

    assert model.state_encoder.board_mem_proj.weight.grad.abs().sum().item() > 0.0
    assert model.state_encoder.board_mem_norm.weight.grad.abs().sum().item() > 0.0
    assert model.state_encoder.mem_role.weight.grad[3].abs().sum().item() > 0.0
    assert model.state_encoder.global_proj.weight.grad[:, V3_GLOBAL_FEATURES:].abs().sum().item() > 0.0
    assert model.state_encoder.player_proj.weight.grad[:, V3_PLAYER_FEATURES:PLAYER_FEATURES].abs().sum().item() > 0.0
    assert model.state_encoder.award_proj.weight.grad[:, AWARD_PREFIX_WIDTH + V3_AWARD_FEATURES:].abs().sum().item() > 0.0
    assert model.choice_encoder.numeric.weight.grad[:, V3_CHOICE_FEATURES:].abs().sum().item() > 0.0


def test_transfer_v3_to_v4_rejects_unexpected_keys(tmp_path):
    v3_dir = tmp_path / "v3"
    _make_synthetic_v3_checkpoint(v3_dir, dim=16, hidden=32)
    weights = load_file(str(v3_dir / "model.safetensors"))
    weights["unexpected.extra.weight"] = np.zeros((2, 2), dtype=np.float32)
    save_file(weights, str(v3_dir / "model.safetensors"))

    with pytest.raises(ValueError, match="absent from v4 model"):
        transfer_v3_to_v4(v3_dir, tmp_path / "v4")


def test_transfer_v3_to_v4_works_on_real_v3_checkpoint_if_present(tmp_path):
    real_v3 = Path("ml/models/v3-ppo-pilot-i6")
    if not (real_v3 / "model.safetensors").exists():
        pytest.skip("local v3-ppo-pilot-i6 checkpoint not present")
    out = tmp_path / "v4-real"
    info = transfer_v3_to_v4(real_v3, out)
    # PyTorch deduplicates shared CardEncoder (~1.38M unique params vs ~1.53M un-deduplicated).
    assert info["total_params"] > 1_350_000
    assert len(info["widened"]) == 5
    assert len(info["initialized_new"]) == 4
    model, cards = torch_model.load(out)
    assert len(cards) == 1001
    assert model.config.dim == 128


def test_play_onnx_distill_produces_valid_v4_shards_if_v3_present(tmp_path):
    from tmbot.cards import CardTable
    from tmbot.dataset import DecisionDataset, build
    from tmbot.warmstart import play_onnx_distill

    real_v3 = Path("ml/models/v3-ppo-pilot-i6")
    if not (real_v3 / "model.onnx").exists():
        pytest.skip("local v3-ppo-pilot-i6 ONNX not present")
    log_path = tmp_path / "distill.jsonl.gz"
    finished = play_onnx_distill(
        real_v3, games=2, seed=990_001, opponent="rush", out_path=log_path,
        temperature=0.0, expansions="corpera", players=2, draft=True, boards=("tharsis",),
    )
    assert finished == 2
    cards = CardTable.load(real_v3 / "cards.json")
    shards_dir = tmp_path / "shards"
    writer = build([log_path], shards_dir, cards)
    assert len(writer.paths) >= 1
    assert writer.skipped == 0
    ds = DecisionDataset(writer.paths)
    assert len(ds) > 50
    assert ds.arrays["state_globals"].shape[1] == GLOBAL_FEATURES
    assert ds.arrays["state_players"].shape[2] == PLAYER_FEATURES
    assert ds.arrays["state_award_features"].shape[2] == AWARD_FEATURES
    assert ds.arrays["choice_numeric"].shape[1] == CHOICE_FEATURES
