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
    logits, value = make_model()(to_mx(make_batch()))
    assert logits.shape == (2, 5)
    assert value.shape == (2, 2)
    assert (np.array(logits)[:, 3:] < -1e8).all()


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
