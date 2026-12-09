"""Optional Qwen4 auxiliary modules: Per-Layer N-gram Embeddings (PLE) and Multi-Token Prediction (MTP)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from qwentorch.attention import GatedFullAttention
from qwentorch.config import Qwen4Config
from qwentorch.moe import Qwen4SparseMoEBlock
from qwentorch.primitives import CausalConv1d, RMSNorm

_NGRAM_PRIMES: tuple[int, ...] = (1_000_003, 1_000_033, 1_000_037, 1_000_039, 1_000_081, 1_000_099)


@dataclass(slots=True)
class PLELayerCache:
    """Rolling token tail and conv1d buffer for stateful incremental PLE lookups."""

    prev_tokens: torch.Tensor
    conv_state: torch.Tensor | None


@dataclass(slots=True)
class MTPOutput:
    """Future-token logit predictions and optional auxiliary cross-entropy + router losses."""

    logits_per_head: tuple[torch.Tensor, ...]
    loss: torch.Tensor | None
    router_aux_loss: torch.Tensor


class PerLayerNgramEmbedding(nn.Module):
    """Hashed causal n-gram embedding table with depthwise conv1d and sigmoid residual gating."""

    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.ngram_vocab_size = config.ple_ngram_vocab_size
        self.embed_dim = config.ple_embed_dim
        self.ngram_order = config.ple_ngram_order
        self.hidden_size = config.hidden_size

        self.embedding = nn.Embedding(self.ngram_vocab_size, self.embed_dim)
        self.conv1d = CausalConv1d(self.embed_dim, kernel_size=config.ple_conv_kernel_size)
        self.norm = RMSNorm(self.embed_dim, eps=config.rms_norm_eps)
        self.proj = nn.Linear(self.embed_dim, self.hidden_size, bias=False)
        self.gate_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

    def _compute_ngram_ids(
        self,
        input_ids: torch.Tensor,
        prev_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len = input_ids.shape
        context_len = self.ngram_order - 1
        if context_len > 0:
            if prev_tokens is None:
                prefix = torch.zeros(batch_size, context_len, dtype=torch.long, device=input_ids.device)
            else:
                prefix = prev_tokens
            window = torch.cat((prefix, input_ids.to(torch.long)), dim=1)
            next_prev_tokens = window[:, -context_len:]
        else:
            window = input_ids.to(torch.long)
            next_prev_tokens = torch.zeros(batch_size, 0, dtype=torch.long, device=input_ids.device)

        hashed = torch.zeros(batch_size, seq_len, dtype=torch.long, device=input_ids.device)
        for offset in range(self.ngram_order):
            prime = _NGRAM_PRIMES[offset % len(_NGRAM_PRIMES)]
            start = context_len - offset
            slice_tokens = window[:, start : start + seq_len]
            hashed = (hashed + slice_tokens * prime) % self.ngram_vocab_size
        return hashed, next_prev_tokens

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        *,
        cache: PLELayerCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, PLELayerCache | None]:
        prev_tokens = None if cache is None else cache.prev_tokens
        prev_conv = None if cache is None else cache.conv_state

        ngram_ids, next_prev_tokens = self._compute_ngram_ids(input_ids, prev_tokens=prev_tokens)
        looked_up = self.embedding(ngram_ids).to(hidden_states.dtype)
        conv_out, next_conv = self.conv1d(looked_up, prev_conv, return_state=use_cache)
        activated = self.norm(F.silu(conv_out))

        projected = self.proj(activated)
        context_gate = torch.sigmoid(self.gate_proj(hidden_states))
        injected = context_gate * projected

        next_cache = PLELayerCache(prev_tokens=next_prev_tokens, conv_state=next_conv) if use_cache else None
        return injected, next_cache


class MTPPredictorStage(nn.Module):
    """Single Multi-Token Prediction stage fusing (hidden_t, embed_{t+k}) into a hybrid MoE block."""

    def __init__(self, config: Qwen4Config, stage_index: int) -> None:
        super().__init__()
        self.stage_index = stage_index
        self.hidden_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.embed_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.eh_proj = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)

        layer_idx = config.num_hidden_layers + stage_index
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = GatedFullAttention(config, layer_index=layer_idx)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Qwen4SparseMoEBlock(config, layer_index=layer_idx)
        self.final_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        prev_hidden: torch.Tensor,
        next_token_embeds: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fused = self.eh_proj(torch.cat((self.hidden_norm(prev_hidden), self.embed_norm(next_token_embeds)), dim=-1))
        attn_out, _ = self.self_attn(self.input_layernorm(fused), position_ids, use_cache=False)
        hidden = fused + attn_out
        moe_out = self.mlp(self.post_attention_layernorm(hidden))
        hidden = hidden + moe_out.hidden_states
        return hidden, moe_out.router_aux_loss


class MultiTokenPredictionHead(nn.Module):
    """Sequential Multi-Token Prediction draft modules for lookahead training and speculative decoding."""

    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.num_heads = config.mtp_num_heads
        self.vocab_size = config.vocab_size
        self.stages = nn.ModuleList([MTPPredictorStage(config, stage_index=idx) for idx in range(self.num_heads)])

    def forward(
        self,
        trunk_hidden: torch.Tensor,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        embed_tokens: nn.Embedding,
        lm_head: nn.Linear,
        labels: torch.Tensor | None = None,
    ) -> MTPOutput:
        logits_list: list[torch.Tensor] = []
        stage_losses: list[torch.Tensor] = []
        total_aux = trunk_hidden.new_zeros((), dtype=torch.float32)

        cur_hidden = trunk_hidden
        seq_len = input_ids.shape[1]

        for depth_idx, stage in enumerate(self.stages):
            lookahead = depth_idx + 1
            if cur_hidden.shape[1] <= 1 or seq_len <= lookahead:
                break

            span_len = cur_hidden.shape[1] - 1
            next_ids = input_ids[:, lookahead : lookahead + span_len]
            next_embeds = embed_tokens(next_ids)
            stage_pos = position_ids[:, :span_len]

            assert isinstance(stage, MTPPredictorStage)
            cur_hidden, aux_loss = stage(cur_hidden[:, :span_len], next_embeds, stage_pos)
            total_aux = total_aux + aux_loss
            stage_logits = lm_head(stage.final_norm(cur_hidden))
            logits_list.append(stage_logits)

            if labels is not None and seq_len > lookahead + 1 and stage_logits.shape[1] > 1:
                target_slice = labels[:, lookahead + 1 : lookahead + 1 + (stage_logits.shape[1] - 1)]
                has_targets = True if target_slice.is_meta else bool((target_slice != -100).any().item())
                if has_targets:
                    pred_slice = stage_logits[:, :-1, :].contiguous()
                    ce = F.cross_entropy(
                        pred_slice.view(-1, self.vocab_size),
                        target_slice.contiguous().view(-1),
                        ignore_index=-100,
                    )
                    stage_losses.append(ce)

        mtp_loss: torch.Tensor | None = None
        if labels is not None and stage_losses:
            mtp_loss = torch.stack(stage_losses).mean()
        return MTPOutput(logits_per_head=tuple(logits_list), loss=mtp_loss, router_aux_loss=total_aux)

    @torch.no_grad()
    def draft_tokens(
        self,
        last_trunk_hidden: torch.Tensor,
        first_predicted_token: torch.Tensor,
        base_position_id: torch.Tensor,
        embed_tokens: nn.Embedding,
        lm_head: nn.Linear,
        *,
        vocab_limit: int | None = None,
    ) -> torch.Tensor:
        """Speculatively draft mtp_num_heads additional tokens beyond first_predicted_token."""
        drafted: list[torch.Tensor] = []
        cur_hidden = last_trunk_hidden
        cur_tok = first_predicted_token

        for stage in self.stages:
            assert isinstance(stage, MTPPredictorStage)
            tok_embed = embed_tokens(cur_tok)
            cur_hidden, _ = stage(cur_hidden, tok_embed, base_position_id)
            logits = lm_head(stage.final_norm(cur_hidden))
            if vocab_limit is not None and 0 < vocab_limit < logits.shape[-1]:
                logits = logits[..., :vocab_limit]
            cur_tok = logits.argmax(dim=-1)
            drafted.append(cur_tok)

        return torch.cat(drafted, dim=1)
