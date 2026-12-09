"""Full Qwen4-35B-A3B hybrid 3:1 causal LM with optional Vision, QSA, PLE, and MTP."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from qwentorch.attention import GatedFullAttention, KVCache
from qwentorch.config import LayerType, Qwen4Config
from qwentorch.deltanet import DeltaNetCache, GatedDeltaNet
from qwentorch.extensions import MultiTokenPredictionHead, PerLayerNgramEmbedding, PLELayerCache
from qwentorch.moe import Qwen4SparseMoEBlock
from qwentorch.primitives import RMSNorm
from qwentorch.vision import Qwen4VisionTransformer

LayerCache = DeltaNetCache | KVCache


@dataclass(slots=True)
class Qwen4HybridCache:
    """Unified incremental decoding state across GatedDeltaNet, GatedFullAttention/QSA, and PLE layers."""

    layer_caches: list[LayerCache | None]
    ple_caches: dict[int, PLELayerCache] = field(default_factory=dict)
    past_seq_len: int = 0

    @classmethod
    def empty(cls, num_layers: int) -> Qwen4HybridCache:
        return cls(layer_caches=[None] * num_layers, ple_caches={}, past_seq_len=0)


@dataclass(slots=True)
class Qwen4ModelOutput:
    """Structured forward output carrying logits, auxiliary losses, MoE telemetry, and cache state."""

    logits: torch.Tensor
    last_hidden_state: torch.Tensor
    loss: torch.Tensor | None
    ce_loss: torch.Tensor | None
    router_aux_loss: torch.Tensor
    mtp_loss: torch.Tensor | None
    mtp_logits: tuple[torch.Tensor, ...]
    expert_counts: torch.Tensor
    cache: Qwen4HybridCache | None


class Qwen4DecoderLayer(nn.Module):
    """Single Qwen4 layer dispatching GatedDeltaNet (3/4) or GatedFullAttention (1/4) + SparseMoE."""

    def __init__(self, config: Qwen4Config, layer_index: int) -> None:
        super().__init__()
        self.layer_index = layer_index
        self.layer_type: LayerType = config.layer_type(layer_index)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.linear_attn: GatedDeltaNet | None
        self.self_attn: GatedFullAttention | None
        if self.layer_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(config, layer_index=layer_index)
            self.self_attn = None
        else:
            self.linear_attn = None
            self.self_attn = GatedFullAttention(config, layer_index=layer_index)

        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Qwen4SparseMoEBlock(config, layer_index=layer_index)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        layer_cache: LayerCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, LayerCache | None]:
        normed = self.input_layernorm(hidden_states)
        next_cache: LayerCache | None

        if self.linear_attn is not None:
            if layer_cache is not None and not isinstance(layer_cache, DeltaNetCache):
                raise TypeError(f"Layer {self.layer_index} expected DeltaNetCache, got {type(layer_cache).__name__}.")
            attn_out, next_cache = self.linear_attn(normed, cache=layer_cache, use_cache=use_cache)
        else:
            assert self.self_attn is not None
            if layer_cache is not None and not isinstance(layer_cache, KVCache):
                raise TypeError(f"Layer {self.layer_index} expected KVCache, got {type(layer_cache).__name__}.")
            attn_out, next_cache = self.self_attn(normed, position_ids, cache=layer_cache, use_cache=use_cache)

        hidden_states = hidden_states + attn_out
        moe_out = self.mlp(self.post_attention_layernorm(hidden_states))
        hidden_states = hidden_states + moe_out.hidden_states
        return hidden_states, moe_out.router_aux_loss, moe_out.expert_counts, next_cache


def _unique_param_count(module: nn.Module | None) -> int:
    if module is None:
        return 0
    seen: dict[int, int] = {}
    for param in module.parameters():
        seen[id(param)] = param.numel()
    return sum(seen.values())


class Qwen4ForCausalLM(nn.Module):
    """Complete Qwen4-35B-A3B topology in pure PyTorch with toggleable Vision, QSA, PLE, and MTP."""

    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.config = config

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.vision_tower: Qwen4VisionTransformer | None = Qwen4VisionTransformer(config.vision_config) if config.use_vision else None
        self.ple_layers = nn.ModuleDict({str(layer_id): PerLayerNgramEmbedding(config) for layer_id in config.ple_layer_ids}) if config.use_ngram_ple else nn.ModuleDict()
        self.layers = nn.ModuleList([Qwen4DecoderLayer(config, layer_index=idx) for idx in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self.mtp_head: MultiTokenPredictionHead | None = MultiTokenPredictionHead(config) if config.use_mtp else None

    def _fuse_visual_inputs(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        *,
        images: torch.Tensor | None = None,
        videos: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        if images is None and videos is None:
            return hidden_states, []
        if self.vision_tower is None:
            raise ValueError("Visual tensors were supplied, but config.use_vision is False.")

        deepstack_injections: list[tuple[torch.Tensor, torch.Tensor]] = []

        for media_tensor, token_id, label in (
            (images, self.config.image_token_id, "image"),
            (videos, self.config.video_token_id, "video"),
        ):
            if media_tensor is None:
                continue
            encoded = self.vision_tower(media_tensor)
            flat_visual = encoded.visual_embeds.reshape(-1, self.config.hidden_size).to(hidden_states.dtype)
            if hidden_states.is_meta:
                continue

            token_mask = input_ids == token_id
            placeholder_count = int(token_mask.sum().item())
            if placeholder_count != flat_visual.shape[0]:
                raise ValueError(
                    f"Input contains {placeholder_count} {label} placeholder tokens (id={token_id}), but vision_tower produced {flat_visual.shape[0]} merged visual tokens."
                )
            hidden_states = hidden_states.masked_scatter(token_mask.unsqueeze(-1), flat_visual)

            for vit_idx in self.config.vision_config.deepstack_visual_indexes:
                if vit_idx in encoded.deepstack_embeds:
                    ds_flat = encoded.deepstack_embeds[vit_idx].reshape(-1, self.config.hidden_size).to(hidden_states.dtype)
                    deepstack_injections.append((token_mask, ds_flat))

        return hidden_states, deepstack_injections

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        images: torch.Tensor | None = None,
        videos: torch.Tensor | None = None,
        cache: Qwen4HybridCache | None = None,
        use_cache: bool = False,
    ) -> Qwen4ModelOutput:
        batch_size, seq_len = input_ids.shape
        if cache is not None and len(cache.layer_caches) != self.config.num_hidden_layers:
            raise ValueError(f"Cache has {len(cache.layer_caches)} layer slots, expected {self.config.num_hidden_layers}.")

        past_len = 0 if cache is None else cache.past_seq_len
        if position_ids is None:
            position_ids = torch.arange(past_len, past_len + seq_len, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)

        hidden_states = self.embed_tokens(input_ids)
        hidden_states, deepstack_injections = self._fuse_visual_inputs(
            hidden_states,
            input_ids,
            images=images,
            videos=videos,
        )

        next_layer_caches: list[LayerCache | None] = [None] * self.config.num_hidden_layers
        next_ple_caches: dict[int, PLELayerCache] = {}
        aux_losses: list[torch.Tensor] = []
        expert_count_rows: list[torch.Tensor] = []

        for layer_idx, decoder_layer in enumerate(self.layers):
            ple_key = str(layer_idx)
            if ple_key in self.ple_layers:
                ple_module = self.ple_layers[ple_key]
                assert isinstance(ple_module, PerLayerNgramEmbedding)
                prev_ple = None if cache is None else cache.ple_caches.get(layer_idx)
                ple_delta, updated_ple = ple_module(hidden_states, input_ids, cache=prev_ple, use_cache=use_cache)
                hidden_states = hidden_states + ple_delta
                if use_cache and updated_ple is not None:
                    next_ple_caches[layer_idx] = updated_ple

            assert isinstance(decoder_layer, Qwen4DecoderLayer)
            prev_layer_cache = None if cache is None else cache.layer_caches[layer_idx]
            hidden_states, layer_aux, layer_counts, updated_cache = decoder_layer(
                hidden_states,
                position_ids,
                layer_cache=prev_layer_cache,
                use_cache=use_cache,
            )

            if layer_idx < len(deepstack_injections):
                ds_mask, ds_features = deepstack_injections[layer_idx]
                inject_buf = torch.zeros_like(hidden_states).masked_scatter(ds_mask.unsqueeze(-1), ds_features)
                hidden_states = hidden_states + inject_buf

            aux_losses.append(layer_aux)
            expert_count_rows.append(layer_counts)
            if use_cache:
                next_layer_caches[layer_idx] = updated_cache

        router_aux_loss = torch.stack(aux_losses).mean()
        expert_counts = torch.stack(expert_count_rows, dim=0)

        normed_hidden = self.norm(hidden_states)
        logits = self.lm_head(normed_hidden)

        mtp_logits: tuple[torch.Tensor, ...] = ()
        mtp_loss: torch.Tensor | None = None
        if self.mtp_head is not None:
            mtp_out = self.mtp_head(
                trunk_hidden=hidden_states,
                input_ids=input_ids,
                position_ids=position_ids,
                embed_tokens=self.embed_tokens,
                lm_head=self.lm_head,
                labels=labels,
            )
            mtp_logits = mtp_out.logits_per_head
            mtp_loss = mtp_out.loss
            router_aux_loss = router_aux_loss + (mtp_out.router_aux_loss / float(max(self.config.mtp_num_heads, 1)))

        ce_loss: torch.Tensor | None = None
        total_loss: torch.Tensor | None = None
        if labels is not None:
            if seq_len > 1:
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                ce_loss = F.cross_entropy(
                    shift_logits.view(-1, self.config.vocab_size),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )
            else:
                ce_loss = logits.sum() * 0.0

            total_loss = ce_loss + self.config.router_aux_loss_coef * router_aux_loss
            if mtp_loss is not None:
                total_loss = total_loss + self.config.mtp_loss_weight * mtp_loss

        next_hybrid_cache = (
            Qwen4HybridCache(
                layer_caches=next_layer_caches,
                ple_caches=next_ple_caches,
                past_seq_len=past_len + seq_len,
            )
            if use_cache
            else None
        )

        return Qwen4ModelOutput(
            logits=logits,
            last_hidden_state=hidden_states,
            loss=total_loss,
            ce_loss=ce_loss,
            router_aux_loss=router_aux_loss,
            mtp_loss=mtp_loss,
            mtp_logits=mtp_logits,
            expert_counts=expert_counts,
            cache=next_hybrid_cache,
        )

    def parameter_summary(self) -> dict[str, int]:
        """Compute exact total and per-token active parameter counts (safe on meta device)."""
        grand_total = _unique_param_count(self)
        vision_params = _unique_param_count(self.vision_tower)
        ple_params = _unique_param_count(self.ple_layers)
        mtp_params = _unique_param_count(self.mtp_head)

        trunk_routed_expert_params = 0
        for layer in self.layers:
            assert isinstance(layer, Qwen4DecoderLayer)
            trunk_routed_expert_params += _unique_param_count(layer.mlp.experts)

        trunk_total = grand_total - vision_params - ple_params - mtp_params
        active_routed = (trunk_routed_expert_params * self.config.num_experts_per_tok) // self.config.num_experts
        trunk_active_per_token = (trunk_total - trunk_routed_expert_params) + active_routed

        return {
            "grand_total_params": grand_total,
            "trunk_total_params": trunk_total,
            "trunk_active_params_per_token": trunk_active_per_token,
            "trunk_routed_expert_params": trunk_routed_expert_params,
            "vision_params": vision_params,
            "ple_params": ple_params,
            "mtp_params": mtp_params,
        }
