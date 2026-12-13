"""`PolicyValueNet v4` (per-card + per-tile cross-attention memory) in PyTorch, reading and writing the same model directories as MLX.

A model directory holds `model.safetensors`, `config.json` and `cards.json`. Every parameter name
and shape matches `tmbot.model`, so a model trained by either backend plays, serves, self-plays,
and exports cleanly to ONNX. Needs the `torch` extra: `uv sync --extra torch`.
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
    AWARD_FEATURES, CHOICE_FEATURES, COLONY_FEATURES, COLONY_TOKENS, GLOBAL_FEATURES, KIND_BUCKETS,
    MAX_PLAYERS, MILESTONE_FEATURES, NAME_BUCKETS, PARTIES, PARTY_FEATURES, PLAYER_FEATURES,
)
from tmbot.model import NEG_INF, TILE_TOKENS, ModelConfig


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Averages `x` over its second-to-last axis where `mask` is 1."""
    weights = mask[..., None]
    return (x * weights).sum(dim=-2) / weights.sum(dim=-2).clamp(min=1.0)


def masked_max(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Takes the max of `x` over its second-to-last axis where `mask` is 1, returning 0 when all masked."""
    mask_exp = mask[..., None]
    has_any = (mask_exp.sum(dim=-2) > 0).float()
    masked = torch.where(mask_exp > 0, x, torch.full_like(x, NEG_INF))
    return masked.max(dim=-2).values * has_any


def gated_pool(x: torch.Tensor, gate: nn.Linear, mask: torch.Tensor) -> torch.Tensor:
    """Attention-pools `x` over its second-to-last axis where `mask` is 1, returning 0 when all masked."""
    scores = gate(x).squeeze(-1)
    scores = torch.where(mask > 0, scores, torch.full_like(scores, NEG_INF))
    weights = F.softmax(scores, dim=-1) * mask
    return (x * weights[..., None]).sum(dim=-2)


class Embedding(nn.Embedding):
    """An embedding initialised like MLX's, with standard deviation `1 / sqrt(dims)`, and indexed by any integer type."""

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight, std=math.sqrt(1 / self.embedding_dim))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return super().forward(ids.long())


class MLP(nn.Module):
    """Linear layers with SiLU between them, named `layers.N` like MLX's `nn.Sequential`."""

    def __init__(self, sizes: list[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
            layers.append(nn.Linear(a, b))
            if i < len(sizes) - 2:
                layers.append(nn.SiLU())
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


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

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
        b, lq, d = q.shape
        lk = k.shape[1]
        qh = self.q_proj(q).reshape(b, lq, self.n_heads, self.head_dim).transpose(1, 2)
        kh = self.k_proj(k).reshape(b, lk, self.n_heads, self.head_dim).transpose(1, 2)
        vh = self.v_proj(v).reshape(b, lk, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(qh, kh.transpose(-2, -1)) * self.scale
        scores = torch.where(key_mask[:, None, None, :] > 0, scores, torch.full_like(scores, NEG_INF))
        weights = F.softmax(scores, dim=-1)
        out = torch.matmul(weights, vh).transpose(1, 2).reshape(b, lq, d)
        return self.o_proj(out)


class TransformerBlock(nn.Module):
    """Pre-LN self-attention + FFN block over state entities."""

    def __init__(self, dim: int, n_heads: int, hidden: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(dim, n_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = MLP([dim, hidden, dim])

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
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
        self.ffn = MLP([dim, hidden, dim])

    def forward(
        self, c: torch.Tensor, memory: torch.Tensor, entity_mask: torch.Tensor, choice_mask: torch.Tensor,
    ) -> torch.Tensor:
        c = c + self.cross_attn(self.norm_cross(c), memory, memory, entity_mask)
        h = self.norm_self(c)
        c = c + self.self_attn(h, h, h, choice_mask)
        c = c + self.ffn(self.norm_ffn(c))
        return c


class CardEncoder(nn.Module):
    """Embeds card ids as a learned vector plus a projection of the card's static features."""

    def __init__(self, config: ModelConfig, features: np.ndarray) -> None:
        super().__init__()
        self.embedding = Embedding(config.n_cards, config.dim)
        self.project = nn.Linear(config.card_features, config.dim)
        self.register_buffer("features", torch.as_tensor(features, dtype=torch.float32), persistent=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(ids) + self.project(self.features[ids.long()])


class MultiQueryPool(nn.Module):
    """Pools a variable-length set `[B, N, d]` into `k` learned summary tokens `[B, k, d]`."""

    def __init__(self, dim: int, k: int) -> None:
        super().__init__()
        self.k = k
        self.gates = nn.Linear(dim, k)
        self.slot_emb = Embedding(k, dim)
        self.register_buffer("slot_ids", torch.arange(k, dtype=torch.long), persistent=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = self.gates(x).transpose(1, 2)  # [B, k, N]
        scores = torch.where(mask[:, None, :] > 0, scores, torch.full_like(scores, NEG_INF))
        weights = F.softmax(scores, dim=-1) * mask[:, None, :]
        has_any = (mask.sum(dim=-1, keepdim=True) > 0).float()  # [B, 1]
        pooled = torch.matmul(weights, x) + self.slot_emb(self.slot_ids).unsqueeze(0)
        pooled = pooled * has_any.unsqueeze(-1)
        out_mask = has_any.expand(x.shape[0], self.k)
        return pooled, out_mask


class StateEncoder(nn.Module):
    """Produces contextualized state entities `[B, M, d]` and full per-card + per-tile choice memory."""

    def __init__(self, config: ModelConfig, cards: CardEncoder) -> None:
        super().__init__()
        d = config.dim
        self.cards = cards

        self.global_proj = nn.Linear(GLOBAL_FEATURES, d)
        self.prompt = Embedding(NAME_BUCKETS, d)

        self.tableau_item = nn.Linear(d + 2, d)
        self.tableau_gate = nn.Linear(d, 1)
        self.player_proj = nn.Linear(PLAYER_FEATURES + d, d)
        self.is_self = Embedding(2, d)

        self.hand_gate = nn.Linear(d, 1)
        self.prelude_gate = nn.Linear(d, 1)
        self.pending_gate = nn.Linear(d, 1)
        self.cards_proj = nn.Linear(3 * d, d)

        # Multi-aspect card summaries for state reasoning and value estimation.
        self.hand_summary = MultiQueryPool(d, 4)
        self.my_tab_summary = MultiQueryPool(d, 4)
        self.opp_tab_summary = MultiQueryPool(d, 2)

        # Per-card and per-tile projections for lossless choice cross-attention memory.
        self.mem_role = Embedding(4, d)
        self.hand_mem_proj = nn.Linear(d, d)
        self.hand_mem_norm = nn.LayerNorm(d)
        self.my_tab_mem_proj = nn.Linear(d, d)
        self.my_tab_mem_norm = nn.LayerNorm(d)
        self.pending_mem_proj = nn.Linear(d, d)
        self.pending_mem_norm = nn.LayerNorm(d)
        self.board_mem_proj = nn.Linear(64, d)
        self.board_mem_norm = nn.LayerNorm(d)

        self.tile = Embedding(TILE_TOKENS, 32)
        self.board_item = nn.Linear(34, 64)
        self.board_proj = nn.Linear(128 + TILE_TOKENS, d)

        self.milestone = Embedding(NAME_BUCKETS, 32)
        self.award = Embedding(NAME_BUCKETS, 32)
        self.owner = Embedding(MAX_PLAYERS + 1, 16)
        self.milestone_proj = nn.Linear(32 + 16 + MILESTONE_FEATURES, d)
        self.award_proj = nn.Linear(32 + 16 + AWARD_FEATURES, d)

        self.colony = Embedding(COLONY_TOKENS, 32)
        self.colony_proj = nn.Linear(32 + COLONY_FEATURES, d)

        self.party = Embedding(len(PARTIES), 32)
        self.party_proj = nn.Linear(32 + PARTY_FEATURES, d)

        self.blocks = nn.ModuleList([
            TransformerBlock(d, config.n_heads, config.hidden) for _ in range(config.n_state_layers)
        ])
        self.final_norm = nn.LayerNorm(d)

        self.register_buffer("is_self_ids", torch.tensor([1, 0, 0, 0, 0], dtype=torch.long), persistent=False)
        self.register_buffer("party_ids", torch.arange(len(PARTIES), dtype=torch.long), persistent=False)
        self.register_buffer("role_hand", torch.tensor([0], dtype=torch.long), persistent=False)
        self.register_buffer("role_my_tab", torch.tensor([1], dtype=torch.long), persistent=False)
        self.register_buffer("role_pending", torch.tensor([2], dtype=torch.long), persistent=False)
        self.register_buffer("role_board", torch.tensor([3], dtype=torch.long), persistent=False)

    def _encode_core(
        self, s: Mapping[str, torch.Tensor], prompt: torch.Tensor,
    ) -> tuple[
        torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor,
    ]:
        batch = s["globals"].shape[0]
        ones = torch.ones((batch, 1), dtype=torch.float32, device=s["globals"].device)

        global_tok = (self.global_proj(s["globals"]) + self.prompt(prompt)).unsqueeze(1)

        hand_emb = self.cards(s["hand"])
        hand_mask = (s["hand"] > 0).float()
        prelude_emb = self.cards(s["preludes"])
        prelude_mask = (s["preludes"] > 0).float()
        pending_emb = self.cards(s["pending"])
        pending_mask = (s["pending"] > 0).float()

        hand_pool = gated_pool(hand_emb, self.hand_gate, hand_mask)
        prelude_pool = gated_pool(prelude_emb, self.prelude_gate, prelude_mask)
        pending_pool = gated_pool(pending_emb, self.pending_gate, pending_mask)
        cards_tok = self.cards_proj(torch.cat([hand_pool, prelude_pool, pending_pool], dim=-1)).unsqueeze(1)

        token = s["board_tile"].long() * (MAX_PLAYERS + 1) + s["board_owner"].long()
        occupied = (s["board_tile"] > 0).float()
        tile_h = F.silu(self.board_item(torch.cat([self.tile(token), s["board_coords"]], dim=-1)))
        counts = (F.one_hot(token, TILE_TOKENS).float() * occupied[..., None]).sum(dim=1) / 20
        board_tok = self.board_proj(
            torch.cat([masked_mean(tile_h, occupied), masked_max(tile_h, occupied), counts], dim=-1),
        ).unsqueeze(1)

        tableau_mask = (s["tableau"] > 0).float()
        tab_in = torch.cat([
            self.cards(s["tableau"]),
            s["tableau_resources"][..., None],
            s["tableau_tapped"][..., None],
        ], dim=-1)
        tab_h = F.silu(self.tableau_item(tab_in))
        tab_pool = gated_pool(tab_h, self.tableau_gate, tableau_mask)
        player_toks = self.player_proj(torch.cat([s["players"], tab_pool], dim=-1)) + self.is_self(self.is_self_ids)
        player_mask = s["player_mask"]

        milestone_mask = (s["milestones"] > 0).float()
        milestone_toks = self.milestone_proj(torch.cat([
            self.milestone(s["milestones"]),
            self.owner(s["milestone_owner"]),
            s["milestone_features"],
        ], dim=-1))

        award_mask = (s["awards"] > 0).float()
        award_toks = self.award_proj(torch.cat([
            self.award(s["awards"]),
            self.owner(s["award_owner"]),
            s["award_features"],
        ], dim=-1))

        colony_mask = (s["colonies"] > 0).float()
        colony_toks = self.colony_proj(torch.cat([
            self.colony(s["colonies"]),
            s["colony_features"],
        ], dim=-1))

        party_mask = (s["parties"][..., 0] > 0).float()
        party_emb = self.party(self.party_ids).unsqueeze(0).expand(batch, -1, -1)
        party_toks = self.party_proj(torch.cat([party_emb, s["parties"]], dim=-1))

        hand_sum, hand_sum_mask = self.hand_summary(hand_emb, hand_mask)
        my_tab_h = tab_h[:, 0]
        my_tab_mask = tableau_mask[:, 0]
        my_tab_sum, my_tab_sum_mask = self.my_tab_summary(my_tab_h, my_tab_mask)

        opp_tab_h = tab_h[:, 1:].reshape(batch, -1, tab_h.shape[-1])
        opp_tab_mask = tableau_mask[:, 1:].reshape(batch, -1)
        opp_tab_sum, opp_tab_sum_mask = self.opp_tab_summary(opp_tab_h, opp_tab_mask)

        entities = torch.cat([
            global_tok, cards_tok, board_tok, player_toks, milestone_toks, award_toks, colony_toks, party_toks,
            hand_sum, my_tab_sum, opp_tab_sum,
        ], dim=1)
        entity_mask = torch.cat([
            ones, ones, ones, player_mask, milestone_mask, award_mask, colony_mask, party_mask,
            hand_sum_mask, my_tab_sum_mask, opp_tab_sum_mask,
        ], dim=1)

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
        self, s: Mapping[str, torch.Tensor], prompt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encodes state entities without building per-card/per-tile choice-attention memory."""
        entities, entity_mask, *_ = self._encode_core(s, prompt)
        return entities, entity_mask

    def forward(
        self, s: Mapping[str, torch.Tensor], prompt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        (
            entities, entity_mask,
            hand_emb, hand_mask,
            my_tab_h, my_tab_mask,
            pending_emb, pending_mask,
            tile_h, occupied,
        ) = self._encode_core(s, prompt)

        hand_mem = self.hand_mem_norm(self.hand_mem_proj(hand_emb) + self.mem_role(self.role_hand).unsqueeze(0))
        my_tab_mem = self.my_tab_mem_norm(self.my_tab_mem_proj(my_tab_h) + self.mem_role(self.role_my_tab).unsqueeze(0))
        pending_mem = self.pending_mem_norm(self.pending_mem_proj(pending_emb) + self.mem_role(self.role_pending).unsqueeze(0))
        board_mem = self.board_mem_norm(self.board_mem_proj(tile_h) + self.mem_role(self.role_board).unsqueeze(0))

        choice_memory = torch.cat([entities, hand_mem, my_tab_mem, pending_mem, board_mem], dim=1)
        choice_memory_mask = torch.cat([entity_mask, hand_mask, my_tab_mask, pending_mask, occupied], dim=1)
        return entities, entity_mask, choice_memory, choice_memory_mask


class ChoiceEncoder(nn.Module):
    """Encodes each legal choice into a `dim`-wide token."""

    def __init__(self, config: ModelConfig, cards: CardEncoder) -> None:
        super().__init__()
        d = config.dim
        self.cards = cards
        self.card_gate = nn.Linear(d, 1)
        self.kind = Embedding(KIND_BUCKETS, d)
        self.colony = Embedding(COLONY_TOKENS, d)
        self.entity_name = Embedding(NAME_BUCKETS, d)
        self.numeric = nn.Linear(CHOICE_FEATURES, d)
        self.out = MLP([d, config.hidden, d])

    def forward(self, c: Mapping[str, torch.Tensor]) -> torch.Tensor:
        named = gated_pool(self.cards(c["cards"]), self.card_gate, (c["cards"] > 0).float())
        x = (
            self.kind(c["kind"])
            + named
            + self.colony(c["colony"])
            + self.entity_name(c["entity_name"])
            + self.numeric(c["numeric"])
        )
        return self.out(F.silu(x))


class PolicyValueNet(nn.Module):
    """Scores every choice of a decision via entity cross-attention + choice self-attention and predicts outcome."""

    def __init__(self, config: ModelConfig, card_features: np.ndarray) -> None:
        super().__init__()
        self.config = config
        cards = CardEncoder(config, card_features)
        self.state_encoder = StateEncoder(config, cards)
        self.choice_encoder = ChoiceEncoder(config, cards)
        d = config.dim
        self.choice_blocks = nn.ModuleList([
            ChoiceInteractionBlock(d, config.n_heads, config.hidden) for _ in range(config.n_choice_layers)
        ])
        self.scorer_norm = nn.LayerNorm(d)
        self.scorer = MLP([d, d, 1])
        # Outputs: win logit, VP margin / 20, normalized rank logit.
        self.value = MLP([3 * d, config.hidden, 3])

    def forward_value(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Predicts value outputs `[B, 3]` from state tensors alone, skipping choice attention."""
        state = {k[len("state_"):]: v for k, v in batch.items() if k.startswith("state_")}
        entities, entity_mask = self.state_encoder.encode_entities(state, batch["prompt"])
        val_in = torch.cat([entities[:, 0], entities[:, 3], masked_mean(entities, entity_mask)], dim=-1)
        return self.value(val_in)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns choice logits `[B, C]` (padding at -1e9) and value outputs `[B, 3]`."""
        state = {k[len("state_"):]: v for k, v in batch.items() if k.startswith("state_")}
        choices = {k[len("choice_"):]: v for k, v in batch.items() if k.startswith("choice_")}
        entities, entity_mask, choice_memory, choice_memory_mask = self.state_encoder(state, batch["prompt"])
        c = self.choice_encoder(choices)
        choice_mask = batch["choice_mask"]
        for block in self.choice_blocks:
            c = block(c, choice_memory, choice_memory_mask, choice_mask)
        logits = self.scorer(self.scorer_norm(c)).squeeze(-1)
        logits = torch.where(choice_mask > 0, logits, torch.full_like(logits, NEG_INF))
        val_in = torch.cat([entities[:, 0], entities[:, 3], masked_mean(entities, entity_mask)], dim=-1)
        return logits, self.value(val_in)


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
