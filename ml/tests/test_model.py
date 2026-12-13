import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from tmbot.encode import ChoiceEncoder, StateEncoder, prompt_id
from tmbot.model import ModelConfig, PolicyValueNet, load, save, to_mx
from tmbot.train import total_loss

from test_encode import OBSERVATION, TABLE

CHOICES = [
    {"label": "Pass for this generation", "response": {"type": "or", "index": 0, "response": {"type": "option"}}},
    {"label": "Play project card > Asteroid [megacredits:14]", "response": {
        "type": "or", "index": 1, "response": {"type": "projectCard", "card": "Asteroid", "payment": {"megacredits": 14}}}},
    {"label": "space 05", "response": {"type": "space", "spaceId": "05"}},
]


def make_batch(target: int = 1, pad_to: int = 5) -> dict:
    state = StateEncoder(TABLE).encode(OBSERVATION)
    choices = ChoiceEncoder(TABLE).encode(CHOICES)
    batch = {f"state_{k}": np.stack([v, v]) for k, v in state.items()}
    for k, v in choices.items():
        padded = np.zeros((pad_to, *v.shape[1:]), dtype=v.dtype)
        padded[:len(v)] = v
        batch[f"choice_{k}"] = np.stack([padded, padded])
    batch["choice_mask"] = np.tile((np.arange(pad_to) < len(CHOICES)).astype(np.float32), (2, 1))
    batch["prompt"] = np.asarray([prompt_id("Take your next action")] * 2, dtype=np.int16)
    batch["target"] = np.asarray([target, target], dtype=np.int16)
    batch["won"] = np.asarray([1.0, 1.0], dtype=np.float32)
    batch["margin"] = np.asarray([10.0, 10.0], dtype=np.float32)
    return batch


def make_model() -> PolicyValueNet:
    config = ModelConfig(n_cards=len(TABLE), card_features=TABLE.features.shape[1], dim=16, hidden=32)
    return PolicyValueNet(config, TABLE.features)


def test_forward_masks_padding():
    model = make_model()
    batch = to_mx(make_batch())
    logits, value = model(batch)
    assert logits.shape == (2, 5)
    assert value.shape == (2, 3)
    assert (np.array(logits)[:, 3:] < -1e8).all()
    state_only = {k: v for k, v in batch.items() if k.startswith("state_") or k == "prompt"}
    value_fast = model.forward_value(state_only)
    np.testing.assert_allclose(np.array(value_fast), np.array(value), atol=1e-6)


def test_entity_binding_is_not_invariant_to_permutations():
    """Verifies all four linear-pooling bugs are fixed: permuting attributes across entities changes outputs."""
    mx.random.seed(42)
    model = make_model()
    base_obs = {
        **OBSERVATION,
        "players": [
            {**OBSERVATION["players"][0], "tableau": [{"name": "Asteroid", "resources": 5}, {"name": "Comet", "resources": 0}]},
            OBSERVATION["players"][1],
        ],
        "board": [
            {"space": "05", "tile": "CITY", "owner": "red", "x": 1, "y": 1},
            {"space": "12", "tile": "GREENERY", "owner": "blue", "x": 7, "y": 7},
        ],
        "milestones": [
            {"name": "Mayor", "claimedBy": "red", "scores": [3, 1], "canClaim": True},
            {"name": "Builder", "claimedBy": None, "scores": [2, 6], "canClaim": False},
        ],
        "awards": [
            {"name": "Banker", "fundedBy": "red", "scores": [12, 2]},
            {"name": "Thermalist", "fundedBy": None, "scores": [1, 15]},
        ],
    }

    def eval_obs(obs):
        state = StateEncoder(TABLE).encode(obs)
        choices = ChoiceEncoder(TABLE).encode(CHOICES)
        b = {f"state_{k}": v[None] for k, v in state.items()}
        b.update({f"choice_{k}": v[None] for k, v in choices.items()})
        b["choice_mask"] = np.ones((1, len(CHOICES)), dtype=np.float32)
        b["prompt"] = np.asarray([prompt_id("Take your next action")], dtype=np.int16)
        logits, val = model(to_mx(b))
        return np.array(logits), np.array(val)

    base_logits, base_val = eval_obs(base_obs)

    # 1. Swap award scores between Banker and Thermalist
    swapped_awards = {**base_obs, "awards": [
        {"name": "Banker", "fundedBy": "red", "scores": [1, 15]},
        {"name": "Thermalist", "fundedBy": None, "scores": [12, 2]},
    ]}
    assert not np.allclose(eval_obs(swapped_awards)[0], base_logits, atol=1e-5)

    # 2. Swap milestone claimer between Mayor and Builder
    swapped_milestones = {**base_obs, "milestones": [
        {"name": "Mayor", "claimedBy": None, "scores": [3, 1], "canClaim": True},
        {"name": "Builder", "claimedBy": "red", "scores": [2, 6], "canClaim": False},
    ]}
    assert not np.allclose(eval_obs(swapped_milestones)[0], base_logits, atol=1e-5)

    # 3. Swap tableau resources between Asteroid and Comet
    swapped_tableau = {**base_obs, "players": [
        {**base_obs["players"][0], "tableau": [{"name": "Asteroid", "resources": 0}, {"name": "Comet", "resources": 5}]},
        base_obs["players"][1],
    ]}
    assert not np.allclose(eval_obs(swapped_tableau)[0], base_logits, atol=1e-5)

    # 4. Swap board coordinates between red city and blue greenery
    swapped_board = {**base_obs, "board": [
        {"space": "05", "tile": "CITY", "owner": "red", "x": 7, "y": 7},
        {"space": "12", "tile": "GREENERY", "owner": "blue", "x": 1, "y": 1},
    ]}
    assert not np.allclose(eval_obs(swapped_board)[0], base_logits, atol=1e-5)


def test_learns_a_fixed_choice():
    model = make_model()
    batch = to_mx(make_batch(target=2))
    optimizer = optim.Adam(learning_rate=1e-2)
    step = nn.value_and_grad(model, total_loss)
    for _ in range(60):
        _, grads = step(model, batch)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state)
    logits, value = model(batch)
    assert int(mx.argmax(logits[0]).item()) == 2
    assert float(value[0, 0].item()) > 0


def test_save_and_load_round_trip(tmp_path):
    model = make_model()
    cards_path = tmp_path / "cards.json"
    import json
    from test_encode import card
    cards_path.write_text(json.dumps([card("Asteroid"), card("Comet", type="event")]))
    save(model, cards_path, tmp_path / "model")
    loaded, cards = load(tmp_path / "model")
    batch = to_mx(make_batch())
    np.testing.assert_allclose(np.array(model(batch)[0]), np.array(loaded(batch)[0]), rtol=1e-5)
    assert len(cards) == len(TABLE)


def test_board_mem_per_tile_attention_affects_logits_not_value():
    """Per-tile board_mem tokens in choice_memory must influence policy logits while forward_value stays exact."""
    mx.random.seed(7)
    model = make_model()
    obs_a = {
        **OBSERVATION,
        "board": [
            {"space": "05", "tile": "CITY", "owner": "red", "x": 1, "y": 1},
            {"space": "25", "tile": "GREENERY", "owner": "blue", "x": 6, "y": 5},
        ],
    }
    obs_b = {
        **OBSERVATION,
        "board": [
            {"space": "05", "tile": "CITY", "owner": "red", "x": 1, "y": 1},
            {"space": "40", "tile": "GREENERY", "owner": "blue", "x": 3, "y": 7},
        ],
    }

    def run_obs(obs):
        state = StateEncoder(TABLE).encode(obs)
        choices = ChoiceEncoder(TABLE).encode(CHOICES)
        b = {f"state_{k}": v[None] for k, v in state.items()}
        b.update({f"choice_{k}": v[None] for k, v in choices.items()})
        b["choice_mask"] = np.ones((1, len(CHOICES)), dtype=np.float32)
        b["prompt"] = np.asarray([prompt_id("Take your next action")], dtype=np.int16)
        mb = to_mx(b)
        logits, value = model(mb)
        state_only = {k: v for k, v in mb.items() if k.startswith("state_") or k == "prompt"}
        fast_value = model.forward_value(state_only)
        np.testing.assert_allclose(np.array(fast_value), np.array(value), atol=1e-6)
        return np.array(logits), np.array(value)

    logits_a, _ = run_obs(obs_a)
    logits_b, _ = run_obs(obs_b)
    assert not np.allclose(logits_a, logits_b, atol=1e-5)

    # Specifically verify board_mem_proj alone changes policy logits while leaving forward_value identical.
    state = StateEncoder(TABLE).encode(obs_a)
    choices = ChoiceEncoder(TABLE).encode(CHOICES)
    b = {f"state_{k}": v[None] for k, v in state.items()}
    b.update({f"choice_{k}": v[None] for k, v in choices.items()})
    b["choice_mask"] = np.ones((1, len(CHOICES)), dtype=np.float32)
    b["prompt"] = np.asarray([prompt_id("Take your next action")], dtype=np.int16)
    mb = to_mx(b)
    base_logits, base_val = model(mb)
    model.state_encoder.board_mem_proj.weight = model.state_encoder.board_mem_proj.weight * 2.0
    mx.eval(model.parameters())
    new_logits, new_val = model(mb)
    assert not np.allclose(np.array(new_logits), np.array(base_logits), atol=1e-5)
    np.testing.assert_allclose(np.array(new_val), np.array(base_val), atol=1e-6)
