"""Entity-attention + per-card & per-tile cross-attention policy-and-value network in MLX (`PolicyValueNet v4`).

State entities (global context, hand/preludes/pending cards, board summary with board-agnostic
coordinates, players with nonlinear attention-pooled tableaus, individual milestones, individual
awards, individual colonies, Turmoil parties, and multi-query hand/tableau summary tokens) are
encoded as separate tokens and processed by Pre-LN Transformer blocks. Choices cross-attend to all
contextualized state entities PLUS every individual card in hand, my tableau (with resources and
tapped state), pending multi-step picks, and every occupied board tile (`board_mem`), and
self-attend across competing choices before scoring. A 3-output value head predicts win logit,
VP margin / 20, and normalized placement logit.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from tmbot.cards import CardTable
from tmbot.encode import (
    AWARD_FEATURES, CHOICE_FEATURES, COLONY_FEATURES, COLONY_TOKENS, GLOBAL_FEATURES, KIND_BUCKETS,
    MAX_PLAYERS, MILESTONE_FEATURES, NAME_BUCKETS, PARTIES, PARTY_FEATURES, PLAYER_FEATURES,
)

TILE_TOKENS = 5 * (MAX_PLAYERS + 1)
NEG_INF = -1e9


@dataclass
class ModelConfig:
    n_cards: int
    card_features: int
    dim: int = 128
    hidden: int = 256
    n_heads: int = 4
    n_state_layers: int = 2
    n_choice_layers: int = 2

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path: Path) -> "ModelConfig":
        return cls(**json.loads(Path(path).read_text()))


def masked_mean(x: mx.array, mask: mx.array) -> mx.array:
    """Averages `x` over its second-to-last axis where `mask` is 1."""
    weights = mask[..., None]
    return (x * weights).sum(axis=-2) / mx.maximum(weights.sum(axis=-2), 1.0)


def masked_max(x: mx.array, mask: mx.array) -> mx.array:
    """Takes the max of `x` over its second-to-last axis where `mask` is 1, returning 0 when all masked."""
    mask_exp = mask[..., None]
    has_any = (mask_exp.sum(axis=-2) > 0).astype(mx.float32)
    masked = mx.where(mask_exp > 0, x, NEG_INF)
    return masked.max(axis=-2) * has_any


def gated_pool(x: mx.array, gate: nn.Linear, mask: mx.array) -> mx.array:
    """Attention-pools `x` over its second-to-last axis where `mask` is 1, returning 0 when all masked."""
    scores = gate(x).squeeze(-1)
    scores = mx.where(mask > 0, scores, NEG_INF)
    weights = mx.softmax(scores, axis=-1) * mask
    return (x * weights[..., None]).sum(axis=-2)


def mlp(sizes: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class MultiHeadAttention(nn.Module):
    """Explicit multi-head attention with identical weight names across MLX, PyTorch and ONNX."""

    def __init__(self, dim: int, n_heads: int) -> None:
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim {dim} must be divisible by n_heads {n_heads}")
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)

    def __call__(self, q: mx.array, k: mx.array, v: mx.array, key_mask: mx.array) -> mx.array:
        b, lq, d = q.shape
        lk = k.shape[1]
        qh = self.q_proj(q).reshape(b, lq, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        kh = self.k_proj(k).reshape(b, lk, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        vh = self.v_proj(v).reshape(b, lk, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        scores = (qh @ kh.transpose(0, 1, 3, 2)) * self.scale
        scores = mx.where(key_mask[:, None, None, :] > 0, scores, NEG_INF)
        weights = mx.softmax(scores, axis=-1)
        out = (weights @ vh).transpose(0, 2, 1, 3).reshape(b, lq, d)
        return self.o_proj(out)


class TransformerBlock(nn.Module):
    """Pre-LN self-attention + FFN block over state entities."""

    def __init__(self, dim: int, n_heads: int, hidden: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(dim, n_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = mlp([dim, hidden, dim])

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        h = self.norm1(x)
        x = x + self.attn(h, h, h, mask)
        x = x + self.ffn(self.norm2(x))
        return x


class ChoiceInteractionBlock(nn.Module):
    """Pre-LN cross-attention to state entities, self-attention across choices, and FFN."""

    def __init__(self, dim: int, n_heads: int, hidden: int) -> None:
        super().__init__()
        self.norm_cross = nn.LayerNorm(dim)
        self.cross_attn = MultiHeadAttention(dim, n_heads)
        self.norm_self = nn.LayerNorm(dim)
        self.self_attn = MultiHeadAttention(dim, n_heads)
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = mlp([dim, hidden, dim])

    def __call__(self, c: mx.array, memory: mx.array, entity_mask: mx.array, choice_mask: mx.array) -> mx.array:
        c = c + self.cross_attn(self.norm_cross(c), memory, memory, entity_mask)
        h = self.norm_self(c)
        c = c + self.self_attn(h, h, h, choice_mask)
        c = c + self.ffn(self.norm_ffn(c))
        return c


class CardEncoder(nn.Module):
    """Embeds card ids as a learned vector plus a projection of the card's static features."""

    def __init__(self, config: ModelConfig, features: np.ndarray) -> None:
        super().__init__()
        self.embedding = nn.Embedding(config.n_cards, config.dim)
        self.project = nn.Linear(config.card_features, config.dim)
        # Leading underscore: a constant, not a trained or saved parameter.
        self._features = mx.array(features)
        mx.eval(self._features)

    def __call__(self, ids: mx.array) -> mx.array:
        return self.embedding(ids) + self.project(self._features[ids])


class MultiQueryPool(nn.Module):
    """Pools a variable-length set `[B, N, d]` into `k` learned summary tokens `[B, k, d]`."""

    def __init__(self, dim: int, k: int) -> None:
        super().__init__()
        self.k = k
        self.gates = nn.Linear(dim, k)
        self.slot_emb = nn.Embedding(k, dim)
        self._slot_ids = mx.arange(k, dtype=mx.int32)
        mx.eval(self._slot_ids)

    def __call__(self, x: mx.array, mask: mx.array) -> tuple[mx.array, mx.array]:
        scores = self.gates(x).transpose(0, 2, 1)  # [B, k, N]
        scores = mx.where(mask[:, None, :] > 0, scores, NEG_INF)
        weights = mx.softmax(scores, axis=-1) * mask[:, None, :]
        has_any = (mask.sum(axis=-1, keepdims=True) > 0).astype(mx.float32)  # [B, 1]
        pooled = (weights @ x) + self.slot_emb(self._slot_ids)[None, :, :]
        pooled = pooled * has_any[:, :, None]
        out_mask = mx.broadcast_to(has_any, (x.shape[0], self.k))
        return pooled, out_mask


class StateEncoder(nn.Module):
    """Produces contextualized state entities `[B, M, d]` and full per-card + per-tile choice memory."""

    def __init__(self, config: ModelConfig, cards: CardEncoder) -> None:
        super().__init__()
        d = config.dim
        self.cards = cards

        self.global_proj = nn.Linear(GLOBAL_FEATURES, d)
        self.prompt = nn.Embedding(NAME_BUCKETS, d)

        # Nonlinear card+resource+tapped binding before attention pooling.
        self.tableau_item = nn.Linear(d + 2, d)
        self.tableau_gate = nn.Linear(d, 1)
        self.player_proj = nn.Linear(PLAYER_FEATURES + d, d)
        self.is_self = nn.Embedding(2, d)

        self.hand_gate = nn.Linear(d, 1)
        self.prelude_gate = nn.Linear(d, 1)
        self.pending_gate = nn.Linear(d, 1)
        self.cards_proj = nn.Linear(3 * d, d)

        # Multi-aspect card summaries for state reasoning and value estimation.
        self.hand_summary = MultiQueryPool(d, 4)
        self.my_tab_summary = MultiQueryPool(d, 4)
        self.opp_tab_summary = MultiQueryPool(d, 2)

        # Per-card and per-tile projections for lossless choice cross-attention memory.
        self.mem_role = nn.Embedding(4, d)
        self.hand_mem_proj = nn.Linear(d, d)
        self.hand_mem_norm = nn.LayerNorm(d)
        self.my_tab_mem_proj = nn.Linear(d, d)
        self.my_tab_mem_norm = nn.LayerNorm(d)
        self.pending_mem_proj = nn.Linear(d, d)
        self.pending_mem_norm = nn.LayerNorm(d)
        self.board_mem_proj = nn.Linear(64, d)
        self.board_mem_norm = nn.LayerNorm(d)

        # Nonlinear tile+owner+board-agnostic-coords binding before mean+max pooling.
        self.tile = nn.Embedding(TILE_TOKENS, 32)
        self.board_item = nn.Linear(34, 64)
        self.board_proj = nn.Linear(128 + TILE_TOKENS, d)

        # Individual entity tokens for milestones, awards, colonies, and Turmoil parties.
        self.milestone = nn.Embedding(NAME_BUCKETS, 32)
        self.award = nn.Embedding(NAME_BUCKETS, 32)
        self.owner = nn.Embedding(MAX_PLAYERS + 1, 16)
        self.milestone_proj = nn.Linear(32 + 16 + MILESTONE_FEATURES, d)
        self.award_proj = nn.Linear(32 + 16 + AWARD_FEATURES, d)

        self.colony = nn.Embedding(COLONY_TOKENS, 32)
        self.colony_proj = nn.Linear(32 + COLONY_FEATURES, d)

        self.party = nn.Embedding(len(PARTIES), 32)
        self.party_proj = nn.Linear(32 + PARTY_FEATURES, d)

        self.blocks = [TransformerBlock(d, config.n_heads, config.hidden) for _ in range(config.n_state_layers)]
        self.final_norm = nn.LayerNorm(d)

        # Constants (leading underscore: excluded from trainable/saved parameters).
        self._is_self_ids = mx.array([1, 0, 0, 0, 0], dtype=mx.int32)
        self._party_ids = mx.arange(len(PARTIES), dtype=mx.int32)
        self._role_hand = mx.array([0], dtype=mx.int32)
        self._role_my_tab = mx.array([1], dtype=mx.int32)
        self._role_pending = mx.array([2], dtype=mx.int32)
        self._role_board = mx.array([3], dtype=mx.int32)
        mx.eval(
            self._is_self_ids, self._party_ids,
            self._role_hand, self._role_my_tab, self._role_pending, self._role_board,
        )

    def _encode_core(
        self, s: Mapping[str, mx.array], prompt: mx.array,
    ) -> tuple[
        mx.array, mx.array,
        mx.array, mx.array,
        mx.array, mx.array,
        mx.array, mx.array,
        mx.array, mx.array,
    ]:
        batch = s["globals"].shape[0]
        ones = mx.ones((batch, 1), dtype=mx.float32)

        global_tok = (self.global_proj(s["globals"]) + self.prompt(prompt))[:, None, :]

        hand_emb = self.cards(s["hand"])
        hand_mask = (s["hand"] > 0).astype(mx.float32)
        prelude_emb = self.cards(s["preludes"])
        prelude_mask = (s["preludes"] > 0).astype(mx.float32)
        pending_emb = self.cards(s["pending"])
        pending_mask = (s["pending"] > 0).astype(mx.float32)

        hand_pool = gated_pool(hand_emb, self.hand_gate, hand_mask)
        prelude_pool = gated_pool(prelude_emb, self.prelude_gate, prelude_mask)
        pending_pool = gated_pool(pending_emb, self.pending_gate, pending_mask)
        cards_tok = self.cards_proj(mx.concatenate([hand_pool, prelude_pool, pending_pool], axis=-1))[:, None, :]

        token = s["board_tile"] * (MAX_PLAYERS + 1) + s["board_owner"]
        occupied = (s["board_tile"] > 0).astype(mx.float32)
        tile_h = nn.silu(self.board_item(mx.concatenate([self.tile(token), s["board_coords"]], axis=-1)))
        counts = (mx.eye(TILE_TOKENS)[token] * occupied[..., None]).sum(axis=1) / 20
        board_tok = self.board_proj(
            mx.concatenate([masked_mean(tile_h, occupied), masked_max(tile_h, occupied), counts], axis=-1),
        )[:, None, :]

        tableau_mask = (s["tableau"] > 0).astype(mx.float32)
        tab_in = mx.concatenate([
            self.cards(s["tableau"]),
            s["tableau_resources"][..., None],
            s["tableau_tapped"][..., None],
        ], axis=-1)
        tab_h = nn.silu(self.tableau_item(tab_in))
        tab_pool = gated_pool(tab_h, self.tableau_gate, tableau_mask)
        player_toks = self.player_proj(mx.concatenate([s["players"], tab_pool], axis=-1)) + self.is_self(self._is_self_ids)
        player_mask = s["player_mask"]

        milestone_mask = (s["milestones"] > 0).astype(mx.float32)
        milestone_toks = self.milestone_proj(mx.concatenate([
            self.milestone(s["milestones"]),
            self.owner(s["milestone_owner"]),
            s["milestone_features"],
        ], axis=-1))

        award_mask = (s["awards"] > 0).astype(mx.float32)
        award_toks = self.award_proj(mx.concatenate([
            self.award(s["awards"]),
            self.owner(s["award_owner"]),
            s["award_features"],
        ], axis=-1))

        colony_mask = (s["colonies"] > 0).astype(mx.float32)
        colony_toks = self.colony_proj(mx.concatenate([
            self.colony(s["colonies"]),
            s["colony_features"],
        ], axis=-1))

        party_mask = (s["parties"][..., 0] > 0).astype(mx.float32)
        party_emb = mx.broadcast_to(self.party(self._party_ids)[None, :, :], (batch, len(PARTIES), 32))
        party_toks = self.party_proj(mx.concatenate([party_emb, s["parties"]], axis=-1))

        hand_sum, hand_sum_mask = self.hand_summary(hand_emb, hand_mask)
        my_tab_h = tab_h[:, 0]
        my_tab_mask = tableau_mask[:, 0]
        my_tab_sum, my_tab_sum_mask = self.my_tab_summary(my_tab_h, my_tab_mask)

        opp_tab_h = tab_h[:, 1:].reshape(batch, -1, tab_h.shape[-1])
        opp_tab_mask = tableau_mask[:, 1:].reshape(batch, -1)
        opp_tab_sum, opp_tab_sum_mask = self.opp_tab_summary(opp_tab_h, opp_tab_mask)

        entities = mx.concatenate([
            global_tok, cards_tok, board_tok, player_toks, milestone_toks, award_toks, colony_toks, party_toks,
            hand_sum, my_tab_sum, opp_tab_sum,
        ], axis=1)
        entity_mask = mx.concatenate([
            ones, ones, ones, player_mask, milestone_mask, award_mask, colony_mask, party_mask,
            hand_sum_mask, my_tab_sum_mask, opp_tab_sum_mask,
        ], axis=1)

        for block in self.blocks:
            entities = block(entities, entity_mask)
        entities = self.final_norm(entities)
        return (
            entities, entity_mask,
            hand_emb, hand_mask,
            my_tab_h, my_tab_mask,
            pending_emb, pending_mask,
            tile_h, occupied,
        )

    def encode_entities(
        self, s: Mapping[str, mx.array], prompt: mx.array,
    ) -> tuple[mx.array, mx.array]:
        """Encodes state entities without building per-card/per-tile choice-attention memory."""
        entities, entity_mask, *_ = self._encode_core(s, prompt)
        return entities, entity_mask

    def __call__(
        self, s: Mapping[str, mx.array], prompt: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        (
            entities, entity_mask,
            hand_emb, hand_mask,
            my_tab_h, my_tab_mask,
            pending_emb, pending_mask,
            tile_h, occupied,
        ) = self._encode_core(s, prompt)

        hand_mem = self.hand_mem_norm(self.hand_mem_proj(hand_emb) + self.mem_role(self._role_hand)[None, :, :])
        my_tab_mem = self.my_tab_mem_norm(self.my_tab_mem_proj(my_tab_h) + self.mem_role(self._role_my_tab)[None, :, :])
        pending_mem = self.pending_mem_norm(self.pending_mem_proj(pending_emb) + self.mem_role(self._role_pending)[None, :, :])
        board_mem = self.board_mem_norm(self.board_mem_proj(tile_h) + self.mem_role(self._role_board)[None, :, :])

        choice_memory = mx.concatenate([entities, hand_mem, my_tab_mem, pending_mem, board_mem], axis=1)
        choice_memory_mask = mx.concatenate([entity_mask, hand_mask, my_tab_mask, pending_mask, occupied], axis=1)
        return entities, entity_mask, choice_memory, choice_memory_mask


class ChoiceEncoder(nn.Module):
    """Encodes each legal choice into a `dim`-wide token."""

    def __init__(self, config: ModelConfig, cards: CardEncoder) -> None:
        super().__init__()
        d = config.dim
        self.cards = cards
        self.card_gate = nn.Linear(d, 1)
        self.kind = nn.Embedding(KIND_BUCKETS, d)
        self.colony = nn.Embedding(COLONY_TOKENS, d)
        self.entity_name = nn.Embedding(NAME_BUCKETS, d)
        self.numeric = nn.Linear(CHOICE_FEATURES, d)
        self.out = mlp([d, config.hidden, d])

    def __call__(self, c: Mapping[str, mx.array]) -> mx.array:
        named = gated_pool(self.cards(c["cards"]), self.card_gate, (c["cards"] > 0).astype(mx.float32))
        x = (
            self.kind(c["kind"])
            + named
            + self.colony(c["colony"])
            + self.entity_name(c["entity_name"])
            + self.numeric(c["numeric"])
        )
        return self.out(nn.silu(x))


class PolicyValueNet(nn.Module):
    """Scores every choice of a decision via entity cross-attention + choice self-attention and predicts outcome."""

    def __init__(self, config: ModelConfig, card_features: np.ndarray) -> None:
        super().__init__()
        self.config = config
        cards = CardEncoder(config, card_features)
        self.state_encoder = StateEncoder(config, cards)
        self.choice_encoder = ChoiceEncoder(config, cards)
        d = config.dim
        self.choice_blocks = [
            ChoiceInteractionBlock(d, config.n_heads, config.hidden) for _ in range(config.n_choice_layers)
        ]
        self.scorer_norm = nn.LayerNorm(d)
        self.scorer = mlp([d, d, 1])
        # Outputs: win logit, VP margin / 20, normalized rank logit.
        self.value = mlp([3 * d, config.hidden, 3])

    def forward_value(self, batch: Mapping[str, mx.array]) -> mx.array:
        """Predicts value outputs `[B, 3]` from state tensors alone, skipping choice attention."""
        state = {k[len("state_"):]: v for k, v in batch.items() if k.startswith("state_")}
        entities, entity_mask = self.state_encoder.encode_entities(state, batch["prompt"])
        val_in = mx.concatenate([entities[:, 0], entities[:, 3], masked_mean(entities, entity_mask)], axis=-1)
        return self.value(val_in)

    def __call__(self, batch: Mapping[str, mx.array]) -> tuple[mx.array, mx.array]:
        """Returns choice logits `[B, C]` (padding at -1e9) and value outputs `[B, 3]`."""
        state = {k[len("state_"):]: v for k, v in batch.items() if k.startswith("state_")}
        choices = {k[len("choice_"):]: v for k, v in batch.items() if k.startswith("choice_")}
        entities, entity_mask, choice_memory, choice_memory_mask = self.state_encoder(state, batch["prompt"])
        c = self.choice_encoder(choices)
        choice_mask = batch["choice_mask"]
        for block in self.choice_blocks:
            c = block(c, choice_memory, choice_memory_mask, choice_mask)
        logits = self.scorer(self.scorer_norm(c)).squeeze(-1)
        logits = mx.where(choice_mask > 0, logits, NEG_INF)
        val_in = mx.concatenate([entities[:, 0], entities[:, 3], masked_mean(entities, entity_mask)], axis=-1)
        return logits, self.value(val_in)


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
