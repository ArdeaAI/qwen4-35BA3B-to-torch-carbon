"""Gated Grouped-Query Full Attention and optional Qwen Sparse Attention (QSA) indexer."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from qwentorch.config import Qwen4Config
from qwentorch.primitives import RMSNorm, RotaryEmbedding, apply_partial_rotary_pos_emb


@dataclass(slots=True)
class KVCache:
    """Cached key/value tensors (and optional QSA indexer keys) for full-attention layers."""

    keys: torch.Tensor
    values: torch.Tensor
    indexer_keys: torch.Tensor | None = None

    @property
    def seq_len(self) -> int:
        return int(self.keys.shape[2])


class QwenSparseIndexer(nn.Module):
    """Block-level causal key compressor and top-k chunk selector for Qwen Sparse Attention."""

    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.num_q_heads = config.qsa_indexer_heads
        self.num_kv_heads = config.qsa_indexer_kv_heads
        self.head_dim = config.qsa_indexer_head_dim
        self.block_size = config.qsa_block_size
        self.top_blocks = config.qsa_top_blocks
        self.q_per_kv = self.num_q_heads // self.num_kv_heads

        self.q_proj = nn.Linear(config.hidden_size, self.num_q_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        query_positions: torch.Tensor,
        past_indexer_keys: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        batch_size, q_len, _ = hidden_states.shape
        device = hidden_states.device

        idx_q = self.q_proj(hidden_states).view(batch_size, q_len, self.num_q_heads, self.head_dim).transpose(1, 2)
        idx_k_new = self.k_proj(hidden_states).view(batch_size, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        idx_k = idx_k_new if past_indexer_keys is None else torch.cat((past_indexer_keys, idx_k_new), dim=2)

        if hidden_states.is_meta:
            return None, idx_k

        total_k_len = idx_k.shape[2]
        num_blocks = (total_k_len + self.block_size - 1) // self.block_size
        padded_k_len = num_blocks * self.block_size
        pad_tokens = padded_k_len - total_k_len

        if pad_tokens > 0:
            idx_k_padded = F.pad(idx_k, (0, 0, 0, pad_tokens))
            valid_counts = torch.full((num_blocks,), float(self.block_size), device=device, dtype=torch.float32)
            valid_counts[-1] = float(total_k_len - (num_blocks - 1) * self.block_size)
        else:
            idx_k_padded = idx_k
            valid_counts = torch.full((num_blocks,), float(self.block_size), device=device, dtype=torch.float32)

        block_keys = idx_k_padded.view(batch_size, self.num_kv_heads, num_blocks, self.block_size, self.head_dim)
        block_keys_mean = block_keys.to(torch.float32).sum(dim=3) / valid_counts.view(1, 1, num_blocks, 1)
        if self.q_per_kv > 1:
            block_keys_mean = block_keys_mean.repeat_interleave(self.q_per_kv, dim=1)

        scores = torch.matmul(idx_q.to(torch.float32), block_keys_mean.transpose(-2, -1)) * (self.head_dim**-0.5)
        block_scores = scores.mean(dim=1)

        block_starts = (torch.arange(num_blocks, device=device) * self.block_size).view(1, 1, num_blocks)
        future_blocks = block_starts > query_positions.unsqueeze(-1)
        block_scores = block_scores.masked_fill(future_blocks, float("-inf"))

        # Always retain each query's containing local block (and block 0 sink when budget allows)
        local_block = (query_positions // self.block_size).clamp(min=0, max=num_blocks - 1).unsqueeze(-1)
        if self.top_blocks >= 2 and num_blocks >= 2:
            sink_block = torch.zeros_like(local_block)
            block_scores = block_scores.scatter(-1, sink_block, 1e9)
        block_scores = block_scores.scatter(-1, local_block, 2e9)

        selected_k = min(self.top_blocks, num_blocks)
        top_indices = block_scores.topk(selected_k, dim=-1).indices
        selected_blocks = torch.zeros(batch_size, q_len, num_blocks, dtype=torch.bool, device=device)
        selected_blocks.scatter_(-1, top_indices, True)

        selected_tokens = selected_blocks.repeat_interleave(self.block_size, dim=-1)[..., :total_k_len].unsqueeze(1)
        key_positions = torch.arange(total_k_len, device=device).view(1, 1, 1, total_k_len)
        causal_tokens = key_positions <= query_positions.view(batch_size, 1, q_len, 1)
        return selected_tokens & causal_tokens, idx_k


class GatedFullAttention(nn.Module):
    """Grouped-Query Attention with QK-RMSNorm, partial RoPE, sigmoid output gate, and optional QSA."""

    def __init__(self, config: Qwen4Config, layer_index: int) -> None:
        super().__init__()
        self.layer_index = layer_index
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim
        self.attn_output_gate = config.attn_output_gate
        self.qk_norm = config.qk_norm

        q_out_features = self.num_heads * self.head_dim * (2 if self.attn_output_gate else 1)
        self.q_proj = nn.Linear(self.hidden_size, q_out_features, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        self.q_norm: nn.Module = RMSNorm(self.head_dim, eps=config.rms_norm_eps) if self.qk_norm else nn.Identity()
        self.k_norm: nn.Module = RMSNorm(self.head_dim, eps=config.rms_norm_eps) if self.qk_norm else nn.Identity()
        self.rotary_emb = RotaryEmbedding(
            rotary_dim=self.rotary_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
        )
        self.qsa_indexer = QwenSparseIndexer(config) if config.use_qsa else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        cache: KVCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, KVCache | None]:
        batch_size, q_len, _ = hidden_states.shape

        if self.attn_output_gate:
            q_and_gate = self.q_proj(hidden_states).view(batch_size, q_len, self.num_heads, 2 * self.head_dim)
            query, output_gate = q_and_gate.chunk(2, dim=-1)
        else:
            query = self.q_proj(hidden_states).view(batch_size, q_len, self.num_heads, self.head_dim)
            output_gate = None

        key = self.k_proj(hidden_states).view(batch_size, q_len, self.num_kv_heads, self.head_dim)
        value = self.v_proj(hidden_states).view(batch_size, q_len, self.num_kv_heads, self.head_dim)

        query = self.q_norm(query).transpose(1, 2)
        key = self.k_norm(key).transpose(1, 2)
        value = value.transpose(1, 2)

        cos, sin = self.rotary_emb(position_ids, dtype=query.dtype)
        query, key = apply_partial_rotary_pos_emb(query, key, cos, sin, self.rotary_dim)

        past_idx_keys = None if cache is None else cache.indexer_keys
        if cache is not None:
            key = torch.cat((cache.keys, key), dim=2)
            value = torch.cat((cache.values, value), dim=2)

        attn_mask: torch.Tensor | None = None
        next_idx_keys: torch.Tensor | None = None
        if self.qsa_indexer is not None:
            attn_mask, next_idx_keys = self.qsa_indexer(hidden_states, position_ids, past_indexer_keys=past_idx_keys)
        elif cache is not None and q_len > 1 and not hidden_states.is_meta:
            total_k_len = key.shape[2]
            key_positions = torch.arange(total_k_len, device=hidden_states.device).view(1, 1, 1, total_k_len)
            attn_mask = key_positions <= position_ids.view(batch_size, 1, q_len, 1)

        key_expanded = key.repeat_interleave(self.num_kv_groups, dim=1) if self.num_kv_groups > 1 else key
        value_expanded = value.repeat_interleave(self.num_kv_groups, dim=1) if self.num_kv_groups > 1 else value

        use_native_causal = attn_mask is None and cache is None and q_len > 1
        attn_out = F.scaled_dot_product_attention(
            query,
            key_expanded,
            value_expanded,
            attn_mask=attn_mask,
            is_causal=use_native_causal,
        )
        attn_out = attn_out.transpose(1, 2)

        if output_gate is not None:
            attn_out = attn_out * torch.sigmoid(output_gate)

        projected = self.o_proj(attn_out.reshape(batch_size, q_len, self.num_heads * self.head_dim))
        next_cache = KVCache(keys=key, values=value, indexer_keys=next_idx_keys) if use_cache else None
        return projected, next_cache
