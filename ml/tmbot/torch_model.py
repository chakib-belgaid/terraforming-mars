"""`PolicyValueNet` in PyTorch, reading and writing the same model directories as the MLX version.

A model directory holds `model.safetensors`, `config.json` and `cards.json`. The parameter names
and shapes match `tmbot.model`, so a model trained by either backend plays, serves and
self-plays with the other. Needs the `torch` extra: `uv sync --extra torch`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.numpy import load_file, save_file
from torch import nn

from tmbot.cards import CardTable
from tmbot.encode import (
    CHOICE_FEATURES, GLOBAL_FEATURES, KIND_BUCKETS, MAX_PLAYERS, MAX_SPACES, NAME_BUCKETS, PLAYER_FEATURES,
)
from tmbot.model import NEG_INF, TILE_TOKENS, ModelConfig


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Averages `x` over its second-to-last axis where `mask` is 1."""
    weights = mask[..., None]
    return (x * weights).sum(dim=-2) / weights.sum(dim=-2).clamp(min=1.0)


class Embedding(nn.Embedding):
    """An embedding initialised like MLX's, with standard deviation `1 / sqrt(dims)`, and indexed by any integer type."""

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight, std=math.sqrt(1 / self.embedding_dim))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return super().forward(ids.long())


class MLP(nn.Module):
    """Linear layers with ReLU between them, named `layers.N` like MLX's `nn.Sequential`."""

    def __init__(self, sizes: list[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
            layers.append(nn.Linear(a, b))
            if i < len(sizes) - 2:
                layers.append(nn.ReLU())
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class CardEncoder(nn.Module):
    """Embeds card ids as a learned vector plus a projection of the card's static features."""

    def __init__(self, config: ModelConfig, features: np.ndarray) -> None:
        super().__init__()
        self.embedding = Embedding(config.n_cards, config.dim)
        self.project = nn.Linear(config.card_features, config.dim)
        # A constant, not a trained or saved parameter.
        self.register_buffer("features", torch.as_tensor(features, dtype=torch.float32), persistent=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(ids) + self.project(self.features[ids.long()])


class StateEncoder(nn.Module):
    def __init__(self, config: ModelConfig, cards: CardEncoder) -> None:
        super().__init__()
        d = config.dim
        self.cards = cards
        self.player = nn.Linear(PLAYER_FEATURES, d)
        self.resources = nn.Linear(1, d)
        self.tile = Embedding(TILE_TOKENS, 32)
        self.position = Embedding(MAX_SPACES, 32)
        self.milestone = Embedding(NAME_BUCKETS, 16)
        self.award = Embedding(NAME_BUCKETS, 16)
        self.owner = Embedding(MAX_PLAYERS + 1, 16)
        self.award_scores = nn.Linear(MAX_PLAYERS, 16)
        self.prompt = Embedding(NAME_BUCKETS, d)
        width = GLOBAL_FEATURES + MAX_PLAYERS * d + 2 * d + 32 + TILE_TOKENS + 16 + 16
        self.mix = MLP([width, config.hidden, d])
        self.register_buffer("positions", torch.arange(MAX_SPACES)[None, :], persistent=False)

    def forward(self, s: Mapping[str, torch.Tensor], prompt: torch.Tensor) -> torch.Tensor:
        tableau_mask = (s["tableau"] > 0).float()
        tableau = self.cards(s["tableau"]) + self.resources(s["tableau_resources"][..., None])
        players = F.relu(self.player(s["players"]) + masked_mean(tableau, tableau_mask))
        players = players * s["player_mask"][..., None]
        hand = masked_mean(self.cards(s["hand"]), (s["hand"] > 0).float())
        preludes = masked_mean(self.cards(s["preludes"]), (s["preludes"] > 0).float())

        token = s["board_tile"].long() * (MAX_PLAYERS + 1) + s["board_owner"].long()
        occupied = (s["board_tile"] > 0).float()
        board = masked_mean(self.tile(token) + self.position(self.positions), occupied)
        counts = (F.one_hot(token, TILE_TOKENS).float() * occupied[..., None]).sum(dim=1) / 20

        milestones = masked_mean(
            self.milestone(s["milestones"]) + self.owner(s["milestone_owner"]), (s["milestones"] > 0).float())
        awards = masked_mean(
            self.award(s["awards"]) + self.owner(s["award_owner"]) + self.award_scores(s["award_scores"]),
            (s["awards"] > 0).float())

        batch = s["globals"].shape[0]
        features = torch.cat([
            s["globals"], players.reshape(batch, -1), hand, preludes, board, counts, milestones, awards,
        ], dim=-1)
        return F.relu(self.mix(features) + self.prompt(prompt))


class ChoiceEncoder(nn.Module):
    def __init__(self, config: ModelConfig, cards: CardEncoder) -> None:
        super().__init__()
        d = config.dim
        self.cards = cards
        self.kind = Embedding(KIND_BUCKETS, d)
        self.space = Embedding(MAX_SPACES, d)
        self.numeric = nn.Linear(CHOICE_FEATURES, d)
        self.out = nn.Linear(d, d)

    def forward(self, c: Mapping[str, torch.Tensor]) -> torch.Tensor:
        named = masked_mean(self.cards(c["cards"]), (c["cards"] > 0).float())
        x = self.kind(c["kind"]) + named + self.space(c["space"]) + self.numeric(c["numeric"])
        return self.out(F.relu(x))


class PolicyValueNet(nn.Module):
    """Scores every choice of a decision and predicts the decider's outcome."""

    def __init__(self, config: ModelConfig, card_features: np.ndarray) -> None:
        super().__init__()
        self.config = config
        cards = CardEncoder(config, card_features)
        self.state_encoder = StateEncoder(config, cards)
        self.choice_encoder = ChoiceEncoder(config, cards)
        d = config.dim
        self.scorer = MLP([3 * d, config.hidden, 1])
        # Outputs: win logit, VP margin / 20.
        self.value = MLP([d, config.hidden, 2])

    def forward(self, batch: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns choice logits `[B, C]` (padding at -1e9) and value outputs `[B, 2]`."""
        state = {k[len("state_"):]: v for k, v in batch.items() if k.startswith("state_")}
        choices = {k[len("choice_"):]: v for k, v in batch.items() if k.startswith("choice_")}
        h = self.state_encoder(state, batch["prompt"])
        c = self.choice_encoder(choices)
        hb = h[:, None, :].expand_as(c)
        logits = self.scorer(torch.cat([hb, c, hb * c], dim=-1)).squeeze(-1)
        logits = torch.where(batch["choice_mask"] > 0, logits, torch.full_like(logits, NEG_INF))
        return logits, self.value(h)


def to_torch(batch: Mapping[str, np.ndarray], device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
    """Moves a numpy batch to `device`, widening small integer ids to int64 for indexing."""
    out = {}
    for key, value in batch.items():
        if np.issubdtype(value.dtype, np.integer):
            value = value.astype(np.int64)
        out[key] = torch.from_numpy(np.ascontiguousarray(value)).to(device)
    return out


def default_device() -> torch.device:
    """CUDA, then Apple's MPS, then the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_weights(model: PolicyValueNet, path: Path) -> None:
    """Loads `model.safetensors` written by either backend; every parameter must be present."""
    weights = {key: torch.from_numpy(value) for key, value in load_file(str(path)).items()}
    model.load_state_dict(weights, strict=True)


def save(model: PolicyValueNet, cards_path: Path, out_dir: Path) -> None:
    """Writes a model directory the MLX backend loads as it loads its own."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Each name gets its own copy: the shared card encoder is saved under both encoders, as MLX does.
    weights = {key: value.detach().cpu().numpy().copy() for key, value in model.state_dict().items()}
    save_file(weights, str(out_dir / "model.safetensors"))
    model.config.save(out_dir / "config.json")
    (out_dir / "cards.json").write_text(Path(cards_path).read_text())


def load(model_dir: Path, device: torch.device | str = "cpu") -> tuple[PolicyValueNet, CardTable]:
    model_dir = Path(model_dir)
    cards = CardTable.load(model_dir / "cards.json")
    model = PolicyValueNet(ModelConfig.load(model_dir / "config.json"), cards.features)
    load_weights(model, model_dir / "model.safetensors")
    model.to(device).eval()
    return model, cards
