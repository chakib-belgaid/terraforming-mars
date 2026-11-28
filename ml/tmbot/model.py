"""A small policy-and-value network in MLX that scores each legal choice of a decision.

The state (globals, players and their tableaus, hand, board, milestones and awards) is encoded
into one vector. Each choice (its move type, cards, space and numbers) is encoded into another.
A scorer combines the two into one logit per choice; a value head predicts how the game ends.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from tmbot.cards import CardTable
from tmbot.encode import (
    CHOICE_FEATURES, GLOBAL_FEATURES, KIND_BUCKETS, MAX_PLAYERS, MAX_SPACES, NAME_BUCKETS, PLAYER_FEATURES,
)

TILE_TOKENS = 5 * (MAX_PLAYERS + 1)
NEG_INF = -1e9


@dataclass
class ModelConfig:
    n_cards: int
    card_features: int
    dim: int = 128
    hidden: int = 256

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path: Path) -> "ModelConfig":
        return cls(**json.loads(Path(path).read_text()))


def masked_mean(x: mx.array, mask: mx.array) -> mx.array:
    """Averages `x` over its second-to-last axis where `mask` is 1."""
    weights = mask[..., None]
    return (x * weights).sum(axis=-2) / mx.maximum(weights.sum(axis=-2), 1.0)


def mlp(sizes: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class CardEncoder(nn.Module):
    """Embeds card ids as a learned vector plus a projection of the card's static features."""

    def __init__(self, config: ModelConfig, features: np.ndarray) -> None:
        super().__init__()
        self.embedding = nn.Embedding(config.n_cards, config.dim)
        self.project = nn.Linear(config.card_features, config.dim)
        # Leading underscore: a constant, not a trained or saved parameter.
        self._features = mx.array(features)

    def __call__(self, ids: mx.array) -> mx.array:
        return self.embedding(ids) + self.project(self._features[ids])


class StateEncoder(nn.Module):
    def __init__(self, config: ModelConfig, cards: CardEncoder) -> None:
        super().__init__()
        d = config.dim
        self.cards = cards
        self.player = nn.Linear(PLAYER_FEATURES, d)
        self.resources = nn.Linear(1, d)
        self.tile = nn.Embedding(TILE_TOKENS, 32)
        self.position = nn.Embedding(MAX_SPACES, 32)
        self.milestone = nn.Embedding(NAME_BUCKETS, 16)
        self.award = nn.Embedding(NAME_BUCKETS, 16)
        self.owner = nn.Embedding(MAX_PLAYERS + 1, 16)
        self.award_scores = nn.Linear(MAX_PLAYERS, 16)
        self.prompt = nn.Embedding(NAME_BUCKETS, d)
        width = GLOBAL_FEATURES + MAX_PLAYERS * d + 2 * d + 32 + TILE_TOKENS + 16 + 16
        self.mix = mlp([width, config.hidden, d])

    def __call__(self, s: Mapping[str, mx.array], prompt: mx.array) -> mx.array:
        tableau_mask = (s["tableau"] > 0).astype(mx.float32)
        tableau = self.cards(s["tableau"]) + self.resources(s["tableau_resources"][..., None])
        players = nn.relu(self.player(s["players"]) + masked_mean(tableau, tableau_mask))
        players = players * s["player_mask"][..., None]
        hand = masked_mean(self.cards(s["hand"]), (s["hand"] > 0).astype(mx.float32))
        preludes = masked_mean(self.cards(s["preludes"]), (s["preludes"] > 0).astype(mx.float32))

        token = s["board_tile"] * (MAX_PLAYERS + 1) + s["board_owner"]
        occupied = (s["board_tile"] > 0).astype(mx.float32)
        positions = mx.arange(MAX_SPACES)[None, :]
        board = masked_mean(self.tile(token) + self.position(positions), occupied)
        counts = (mx.eye(TILE_TOKENS)[token] * occupied[..., None]).sum(axis=1) / 20

        milestones = masked_mean(
            self.milestone(s["milestones"]) + self.owner(s["milestone_owner"]), (s["milestones"] > 0).astype(mx.float32))
        awards = masked_mean(
            self.award(s["awards"]) + self.owner(s["award_owner"]) + self.award_scores(s["award_scores"]),
            (s["awards"] > 0).astype(mx.float32))

        batch = s["globals"].shape[0]
        features = mx.concatenate([
            s["globals"], players.reshape(batch, -1), hand, preludes, board, counts, milestones, awards,
        ], axis=-1)
        return nn.relu(self.mix(features) + self.prompt(prompt))


class ChoiceEncoder(nn.Module):
    def __init__(self, config: ModelConfig, cards: CardEncoder) -> None:
        super().__init__()
        d = config.dim
        self.cards = cards
        self.kind = nn.Embedding(KIND_BUCKETS, d)
        self.space = nn.Embedding(MAX_SPACES, d)
        self.numeric = nn.Linear(CHOICE_FEATURES, d)
        self.out = nn.Linear(d, d)

    def __call__(self, c: Mapping[str, mx.array]) -> mx.array:
        named = masked_mean(self.cards(c["cards"]), (c["cards"] > 0).astype(mx.float32))
        x = self.kind(c["kind"]) + named + self.space(c["space"]) + self.numeric(c["numeric"])
        return self.out(nn.relu(x))


class PolicyValueNet(nn.Module):
    """Scores every choice of a decision and predicts the decider's outcome."""

    def __init__(self, config: ModelConfig, card_features: np.ndarray) -> None:
        super().__init__()
        self.config = config
        cards = CardEncoder(config, card_features)
        self.state_encoder = StateEncoder(config, cards)
        self.choice_encoder = ChoiceEncoder(config, cards)
        d = config.dim
        self.scorer = mlp([3 * d, config.hidden, 1])
        # Outputs: win logit, VP margin / 20.
        self.value = mlp([d, config.hidden, 2])

    def __call__(self, batch: Mapping[str, mx.array]) -> tuple[mx.array, mx.array]:
        """Returns choice logits `[B, C]` (padding at -1e9) and value outputs `[B, 2]`."""
        state = {k[len("state_"):]: v for k, v in batch.items() if k.startswith("state_")}
        choices = {k[len("choice_"):]: v for k, v in batch.items() if k.startswith("choice_")}
        h = self.state_encoder(state, batch["prompt"])
        c = self.choice_encoder(choices)
        hb = mx.broadcast_to(h[:, None, :], c.shape)
        logits = self.scorer(mx.concatenate([hb, c, hb * c], axis=-1)).squeeze(-1)
        logits = mx.where(batch["choice_mask"] > 0, logits, NEG_INF)
        return logits, self.value(h)


def to_mx(batch: Mapping[str, np.ndarray]) -> dict[str, mx.array]:
    """Moves a numpy batch to MLX, widening small integer ids to int32 for indexing."""
    out = {}
    for key, value in batch.items():
        if np.issubdtype(value.dtype, np.integer):
            value = value.astype(np.int32)
        out[key] = mx.array(value)
    return out


def save(model: PolicyValueNet, cards_path: Path, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_weights(str(out_dir / "model.safetensors"))
    model.config.save(out_dir / "config.json")
    (out_dir / "cards.json").write_text(Path(cards_path).read_text())


def load(model_dir: Path) -> tuple[PolicyValueNet, CardTable]:
    model_dir = Path(model_dir)
    cards = CardTable.load(model_dir / "cards.json")
    model = PolicyValueNet(ModelConfig.load(model_dir / "config.json"), cards.features)
    model.load_weights(str(model_dir / "model.safetensors"))
    model.eval()
    return model, cards
