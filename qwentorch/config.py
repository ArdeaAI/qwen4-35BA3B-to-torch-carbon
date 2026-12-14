"""Typed configurations for Qwen4-35B-A3B multimodal/text presets, training, and inference."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch

LayerType = Literal["linear_attention", "full_attention"]
DeltaAddressingMode = Literal["standard", "koda", "centered_qk", "koda_sham"]
PresetName = Literal["qwen4_35b_a3b", "small", "nano"]
TrainStage = Literal["pretrain", "sft", "dpo"]
PromptMode = Literal["auto", "raw", "chat"]

DELTA_ADDRESSING_MODES: tuple[DeltaAddressingMode, ...] = ("standard", "koda", "centered_qk", "koda_sham")


@dataclass(frozen=True, slots=True)
class Qwen4VisionConfig:
    """Vision Transformer and spatial patch-merger parameters matching Qwen/Qwen4-35B-A3B vision_config."""

    depth: int = 27
    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_heads: int = 16
    in_channels: int = 3
    patch_size: int = 16
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    num_position_embeddings: int = 2304
    out_hidden_size: int = 2048
    hidden_act: Literal["gelu_pytorch_tanh"] = "gelu_pytorch_tanh"
    layer_norm_eps: float = 1e-6
    rope_theta: float = 10_000.0
    deepstack_visual_indexes: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.depth <= 0 or self.hidden_size <= 0 or self.intermediate_size <= 0:
            raise ValueError("Vision depth, hidden_size, and intermediate_size must be positive.")
        if self.num_heads <= 0 or self.hidden_size % self.num_heads != 0:
            raise ValueError("Vision hidden_size must be divisible by num_heads.")
        if self.head_dim % 4 != 0:
            raise ValueError("Vision head_dim must be divisible by 4 for 2D spatial rotary embeddings.")
        if self.in_channels <= 0 or self.patch_size <= 0 or self.temporal_patch_size <= 0 or self.spatial_merge_size <= 0:
            raise ValueError("Vision patch and channel dimensions must be positive.")
        if self.num_position_embeddings <= 0 or self.pos_grid_size * self.pos_grid_size != self.num_position_embeddings:
            raise ValueError("Vision num_position_embeddings must be a positive perfect square.")
        if self.out_hidden_size <= 0 or self.layer_norm_eps <= 0.0:
            raise ValueError("Vision out_hidden_size and layer_norm_eps must be positive.")
        if any(idx < 0 or idx >= self.depth for idx in self.deepstack_visual_indexes):
            raise ValueError("All deepstack_visual_indexes must lie within [0, depth).")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def pos_grid_size(self) -> int:
        return math.isqrt(self.num_position_embeddings)

    @property
    def patch_input_dim(self) -> int:
        return self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size

    @property
    def merged_hidden_size(self) -> int:
        return self.hidden_size * (self.spatial_merge_size**2)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["deepstack_visual_indexes"] = list(self.deepstack_visual_indexes)
        return payload

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Qwen4VisionConfig:
        normalized = dict(raw)
        if "deepstack_visual_indexes" in normalized:
            normalized["deepstack_visual_indexes"] = tuple(int(item) for item in normalized["deepstack_visual_indexes"])
        return cls(**normalized)

    @classmethod
    def qwen4_35b_a3b(cls, *, out_hidden_size: int = 2048) -> Qwen4VisionConfig:
        return cls(out_hidden_size=out_hidden_size)

    @classmethod
    def small(cls, *, out_hidden_size: int = 512) -> Qwen4VisionConfig:
        return cls(
            depth=4,
            hidden_size=256,
            intermediate_size=768,
            num_heads=8,
            patch_size=8,
            temporal_patch_size=2,
            spatial_merge_size=2,
            num_position_embeddings=256,
            out_hidden_size=out_hidden_size,
        )

    @classmethod
    def nano(cls, *, out_hidden_size: int = 192) -> Qwen4VisionConfig:
        return cls(
            depth=2,
            hidden_size=96,
            intermediate_size=256,
            num_heads=4,
            patch_size=4,
            temporal_patch_size=2,
            spatial_merge_size=2,
            num_position_embeddings=64,
            out_hidden_size=out_hidden_size,
        )


@dataclass(frozen=True, slots=True)
class Qwen4Config:
    """Full Qwen4-35B-A3B model configuration including optional Vision, QSA, PLE, and MTP modules."""

    vocab_size: int = 248_320
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    full_attention_interval: int = 4

    # Full / Gated Grouped-Query Attention (every 4th layer in 35B-A3B)
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10_000_000.0
    max_position_embeddings: int = 1_048_576
    attn_output_gate: bool = True
    qk_norm: bool = True

    # Optional Qwen Sparse Attention (QSA) block-level token indexer on full-attention layers
    use_qsa: bool = False
    qsa_indexer_heads: int = 4
    qsa_indexer_kv_heads: int = 1
    qsa_indexer_head_dim: int = 64
    qsa_block_size: int = 4
    qsa_top_blocks: int = 64

    # Gated DeltaNet Linear Attention (3 of every 4 layers in 35B-A3B)
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    delta_addressing: DeltaAddressingMode = "standard"
    koda_gamma: float = 1.0
    koda_ridge: float = 0.25

    # Routed + Shared Mixture-of-Experts
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    norm_topk_prob: bool = True
    router_aux_loss_coef: float = 0.01
    hidden_act: Literal["silu"] = "silu"

    # Normalization and output projection
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = False

    # Optional Per-Layer N-gram Embeddings (PLE / Engram table, ~20.5B sidecar in 35B-A3B)
    use_ngram_ple: bool = False
    ple_ngram_vocab_size: int = 10_000_000
    ple_embed_dim: int = 2048
    ple_ngram_order: int = 3
    ple_conv_kernel_size: int = 4
    ple_layer_ids: tuple[int, ...] = (2,)

    # Optional Multi-Token Prediction (MTP) speculative draft head
    use_mtp: bool = False
    mtp_num_heads: int = 1
    mtp_loss_weight: float = 0.3

    # Optional Multimodal Vision Tower (Qwen4MoeVision)
    use_vision: bool = False
    image_token_id: int = 248_056
    video_token_id: int = 248_057
    vision_config: Qwen4VisionConfig = field(default_factory=Qwen4VisionConfig)

    def __post_init__(self) -> None:
        if self.vocab_size <= 0 or self.hidden_size <= 0 or self.num_hidden_layers <= 0:
            raise ValueError("vocab_size, hidden_size, and num_hidden_layers must be positive.")
        if self.full_attention_interval < 1:
            raise ValueError("full_attention_interval must be >= 1.")
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0:
            raise ValueError("num_attention_heads and num_key_value_heads must be positive.")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads.")
        if self.head_dim <= 0 or self.head_dim % 2 != 0:
            raise ValueError("head_dim must be a positive even integer.")
        if not (0.0 < self.partial_rotary_factor <= 1.0):
            raise ValueError("partial_rotary_factor must be in (0.0, 1.0].")
        if self.rotary_dim <= 0 or self.rotary_dim % 2 != 0:
            raise ValueError("head_dim * partial_rotary_factor must yield a positive even rotary_dim.")
        if self.use_qsa:
            if self.qsa_indexer_heads <= 0 or self.qsa_indexer_kv_heads <= 0 or self.qsa_indexer_head_dim <= 0:
                raise ValueError("QSA indexer head counts and dimension must be positive.")
            if self.qsa_indexer_heads % self.qsa_indexer_kv_heads != 0:
                raise ValueError("qsa_indexer_heads must be divisible by qsa_indexer_kv_heads.")
            if self.qsa_block_size < 1 or self.qsa_top_blocks < 1:
                raise ValueError("qsa_block_size and qsa_top_blocks must be >= 1.")
        if self.linear_num_key_heads <= 0 or self.linear_num_value_heads <= 0:
            raise ValueError("linear_num_key_heads and linear_num_value_heads must be positive.")
        if self.linear_num_value_heads % self.linear_num_key_heads != 0:
            raise ValueError("linear_num_value_heads must be divisible by linear_num_key_heads.")
        if self.linear_key_head_dim <= 0 or self.linear_value_head_dim <= 0 or self.linear_conv_kernel_dim <= 0:
            raise ValueError("Linear attention head dimensions and conv kernel size must be positive.")
        if self.delta_addressing not in DELTA_ADDRESSING_MODES:
            raise ValueError(f"Unsupported delta_addressing mode: {self.delta_addressing!r}")
        if not math.isfinite(self.koda_gamma) or not (0.0 <= self.koda_gamma <= 1.0):
            raise ValueError("koda_gamma must lie in [0.0, 1.0].")
        if not math.isfinite(self.koda_ridge) or self.koda_ridge <= 0.0:
            raise ValueError("koda_ridge must be positive.")
        if self.delta_addressing == "koda_sham" and self.linear_key_head_dim % 2 != 0:
            raise ValueError("koda_sham requires an even linear_key_head_dim.")
        if self.num_experts < 1 or not (1 <= self.num_experts_per_tok <= self.num_experts):
            raise ValueError("num_experts_per_tok must satisfy 1 <= num_experts_per_tok <= num_experts.")
        if self.moe_intermediate_size <= 0 or self.shared_expert_intermediate_size <= 0:
            raise ValueError("MoE intermediate dimensions must be positive.")
        if self.rms_norm_eps <= 0.0:
            raise ValueError("rms_norm_eps must be positive.")
        if self.use_ngram_ple:
            if self.ple_ngram_vocab_size <= 0 or self.ple_embed_dim <= 0 or self.ple_ngram_order < 1 or self.ple_conv_kernel_size < 1:
                raise ValueError("PLE dimensions, ngram order, and conv kernel must be positive when use_ngram_ple is enabled.")
            if any(layer_id < 0 or layer_id >= self.num_hidden_layers for layer_id in self.ple_layer_ids):
                raise ValueError("All ple_layer_ids must lie within [0, num_hidden_layers).")
        if self.use_mtp and (self.mtp_num_heads < 1 or self.mtp_loss_weight < 0.0):
            raise ValueError("mtp_num_heads >= 1 and mtp_loss_weight >= 0.0 are required when use_mtp is enabled.")
        if self.use_vision:
            if self.vision_config.out_hidden_size != self.hidden_size:
                raise ValueError(f"vision_config.out_hidden_size ({self.vision_config.out_hidden_size}) must match hidden_size ({self.hidden_size}).")
            if not (0 <= self.image_token_id < self.vocab_size) or not (0 <= self.video_token_id < self.vocab_size):
                raise ValueError("image_token_id and video_token_id must lie within [0, vocab_size).")
            if self.image_token_id == self.video_token_id:
                raise ValueError("image_token_id and video_token_id must be distinct.")

    @property
    def rotary_dim(self) -> int:
        return int(round(self.head_dim * self.partial_rotary_factor))

    def layer_type(self, layer_index: int) -> LayerType:
        if layer_index < 0 or layer_index >= self.num_hidden_layers:
            raise IndexError(f"layer_index {layer_index} out of range [0, {self.num_hidden_layers}).")
        if (layer_index + 1) % self.full_attention_interval == 0:
            return "full_attention"
        return "linear_attention"

    def layer_types(self) -> tuple[LayerType, ...]:
        return tuple(self.layer_type(index) for index in range(self.num_hidden_layers))

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["ple_layer_ids"] = list(self.ple_layer_ids)
        payload["vision_config"] = self.vision_config.to_dict()
        return payload

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Qwen4Config:
        normalized = dict(raw)
        if "ple_layer_ids" in normalized:
            normalized["ple_layer_ids"] = tuple(int(item) for item in normalized["ple_layer_ids"])
        if "vision_config" in normalized and isinstance(normalized["vision_config"], dict):
            normalized["vision_config"] = Qwen4VisionConfig.from_dict(normalized["vision_config"])
        return cls(**normalized)

    @classmethod
    def qwen4_35b_a3b(
        cls,
        *,
        use_vision: bool = False,
        use_qsa: bool = False,
        use_ngram_ple: bool = False,
        use_mtp: bool = False,
        delta_addressing: DeltaAddressingMode = "standard",
        koda_gamma: float = 1.0,
        koda_ridge: float = 0.25,
    ) -> Qwen4Config:
        """Canonical 40-layer, 256-expert Qwen4-35B-A3B topology with optional sidecars."""
        return cls(
            use_vision=use_vision,
            use_qsa=use_qsa,
            use_ngram_ple=use_ngram_ple,
            use_mtp=use_mtp,
            delta_addressing=delta_addressing,
            koda_gamma=koda_gamma,
            koda_ridge=koda_ridge,
            vision_config=Qwen4VisionConfig.qwen4_35b_a3b(out_hidden_size=2048),
        )

    @classmethod
    def small(
        cls,
        *,
        vocab_size: int = 8192,
        use_vision: bool = False,
        use_qsa: bool = False,
        use_ngram_ple: bool = False,
        use_mtp: bool = False,
        delta_addressing: DeltaAddressingMode = "standard",
        koda_gamma: float = 1.0,
        koda_ridge: float = 0.25,
    ) -> Qwen4Config:
        """12-layer (3x 4-layer hybrid block) scaled preset for local Apple Silicon MPS training."""
        return cls(
            vocab_size=vocab_size,
            hidden_size=512,
            num_hidden_layers=12,
            full_attention_interval=4,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=64,
            partial_rotary_factor=0.25,
            max_position_embeddings=8192,
            use_qsa=use_qsa,
            qsa_indexer_heads=4,
            qsa_indexer_kv_heads=1,
            qsa_indexer_head_dim=32,
            qsa_block_size=4,
            qsa_top_blocks=8,
            linear_num_key_heads=8,
            linear_num_value_heads=16,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_conv_kernel_dim=4,
            delta_addressing=delta_addressing,
            koda_gamma=koda_gamma,
            koda_ridge=koda_ridge,
            num_experts=16,
            num_experts_per_tok=2,
            moe_intermediate_size=256,
            shared_expert_intermediate_size=256,
            use_ngram_ple=use_ngram_ple,
            ple_ngram_vocab_size=8192,
            ple_embed_dim=512,
            ple_layer_ids=(2,),
            use_mtp=use_mtp,
            use_vision=use_vision,
            image_token_id=vocab_size - 2,
            video_token_id=vocab_size - 1,
            vision_config=Qwen4VisionConfig.small(out_hidden_size=512),
        )

    @classmethod
    def nano(
        cls,
        *,
        vocab_size: int = 2048,
        use_vision: bool = False,
        use_qsa: bool = False,
        use_ngram_ple: bool = False,
        use_mtp: bool = False,
        delta_addressing: DeltaAddressingMode = "standard",
        koda_gamma: float = 1.0,
        koda_ridge: float = 0.25,
    ) -> Qwen4Config:
        """4-layer (1x 4-layer hybrid block) scaled preset for fast iteration and unit tests."""
        return cls(
            vocab_size=vocab_size,
            hidden_size=192,
            num_hidden_layers=4,
            full_attention_interval=4,
            num_attention_heads=6,
            num_key_value_heads=2,
            head_dim=32,
            partial_rotary_factor=0.25,
            max_position_embeddings=2048,
            use_qsa=use_qsa,
            qsa_indexer_heads=2,
            qsa_indexer_kv_heads=1,
            qsa_indexer_head_dim=16,
            qsa_block_size=4,
            qsa_top_blocks=2,
            linear_num_key_heads=4,
            linear_num_value_heads=8,
            linear_key_head_dim=24,
            linear_value_head_dim=24,
            linear_conv_kernel_dim=4,
            delta_addressing=delta_addressing,
            koda_gamma=koda_gamma,
            koda_ridge=koda_ridge,
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=128,
            shared_expert_intermediate_size=128,
            use_ngram_ple=use_ngram_ple,
            ple_ngram_vocab_size=2048,
            ple_embed_dim=192,
            ple_layer_ids=(1,),
            use_mtp=use_mtp,
            use_vision=use_vision,
            image_token_id=vocab_size - 2,
            video_token_id=vocab_size - 1,
            vision_config=Qwen4VisionConfig.nano(out_hidden_size=192),
        )

    @classmethod
    def from_preset(
        cls,
        preset: PresetName,
        *,
        use_vision: bool = False,
        use_qsa: bool = False,
        use_ngram_ple: bool = False,
        use_mtp: bool = False,
        delta_addressing: DeltaAddressingMode = "standard",
        koda_gamma: float = 1.0,
        koda_ridge: float = 0.25,
    ) -> Qwen4Config:
        if preset == "qwen4_35b_a3b":
            return cls.qwen4_35b_a3b(
                use_vision=use_vision,
                use_qsa=use_qsa,
                use_ngram_ple=use_ngram_ple,
                use_mtp=use_mtp,
                delta_addressing=delta_addressing,
                koda_gamma=koda_gamma,
                koda_ridge=koda_ridge,
            )
        if preset == "small":
            return cls.small(
                use_vision=use_vision,
                use_qsa=use_qsa,
                use_ngram_ple=use_ngram_ple,
                use_mtp=use_mtp,
                delta_addressing=delta_addressing,
                koda_gamma=koda_gamma,
                koda_ridge=koda_ridge,
            )
        if preset == "nano":
            return cls.nano(
                use_vision=use_vision,
                use_qsa=use_qsa,
                use_ngram_ple=use_ngram_ple,
                use_mtp=use_mtp,
                delta_addressing=delta_addressing,
                koda_gamma=koda_gamma,
                koda_ridge=koda_ridge,
            )
        raise ValueError(f"Unknown model preset: {preset!r}")


Qwen4TextConfig = Qwen4Config


def parse_positive_steps(raw: str) -> int:
    """Parse and validate a positive integer optimizer step count."""
    cleaned = raw.strip()
    if not cleaned or not cleaned.isascii():
        raise ValueError(f"max_steps must be a positive integer (>= 1), got {raw!r}.")
    sign_stripped = cleaned[1:] if cleaned[0] in ("+", "-") else cleaned
    if not sign_stripped.isdigit():
        raise ValueError(f"max_steps must be a positive integer (>= 1), got {raw!r}.")
    value = int(cleaned, 10)
    if value <= 0:
        raise ValueError(f"max_steps must be a positive integer (>= 1), got {value}.")
    return value


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Parameters governing a pre-training or post-training run."""

    stage: TrainStage = "pretrain"
    preset: PresetName = "nano"
    slug: str = "pretrain-default"
    dataset_path: Path | None = None
    base_run: str | None = None
    batch_size: int = 8
    seq_len: int = 128
    max_steps: int = 200
    learning_rate: float = 3e-4
    dpo_beta: float = 0.1
    seed: int = 42
    device: str | None = None
    use_vision: bool = False
    use_qsa: bool = False
    use_ngram_ple: bool = False
    use_mtp: bool = False
    delta_addressing: DeltaAddressingMode = "standard"
    koda_gamma: float = 1.0
    koda_ridge: float = 0.25

    def __post_init__(self) -> None:
        if self.stage not in ("pretrain", "sft", "dpo"):
            raise ValueError(f"Unsupported training stage: {self.stage!r}")
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size <= 0:
            raise ValueError("batch_size, seq_len, and max_steps must be positive.")
        if isinstance(self.seq_len, bool) or not isinstance(self.seq_len, int) or self.seq_len <= 0:
            raise ValueError("batch_size, seq_len, and max_steps must be positive.")
        if isinstance(self.max_steps, bool) or not isinstance(self.max_steps, int) or self.max_steps <= 0:
            raise ValueError(f"max_steps must be a positive integer (>= 1), got {self.max_steps!r}.")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive.")
        if self.dpo_beta <= 0.0:
            raise ValueError("dpo_beta must be positive.")
        if self.delta_addressing not in DELTA_ADDRESSING_MODES:
            raise ValueError(f"Unsupported delta_addressing mode: {self.delta_addressing!r}")
        if not math.isfinite(self.koda_gamma) or not (0.0 <= self.koda_gamma <= 1.0):
            raise ValueError("koda_gamma must lie in [0.0, 1.0].")
        if not math.isfinite(self.koda_ridge) or self.koda_ridge <= 0.0:
            raise ValueError("koda_ridge must be positive.")


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    """Parameters governing autoregressive prompt completion."""

    prompt: str
    run_selector: str = "latest"
    max_new_tokens: int = 128
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.95
    mode: PromptMode = "auto"
    seed: int | None = None
    speculative_mtp: bool = False
    device: str | None = None

    def __post_init__(self) -> None:
        if not self.prompt:
            raise ValueError("prompt must be non-empty.")
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive.")
        if self.temperature < 0.0:
            raise ValueError("temperature must be >= 0.0.")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0.")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p must lie in (0.0, 1.0].")
        if self.mode not in ("auto", "raw", "chat"):
            raise ValueError(f"Unsupported prompt mode: {self.mode!r}")


def resolve_device(preferred: str | None = None) -> torch.device:
    """Select an execution device, failing explicitly if a requested backend is unavailable."""
    if preferred is not None:
        requested = preferred.strip().lower()
        if requested == "mps":
            if not torch.backends.mps.is_available():
                raise ValueError("Requested device 'mps', but PyTorch MPS backend is unavailable.")
            return torch.device("mps")
        if requested.startswith("cuda"):
            if not torch.cuda.is_available():
                raise ValueError(f"Requested device {preferred!r}, but CUDA is unavailable.")
            return torch.device(requested)
        if requested in ("cpu", "meta"):
            return torch.device(requested)
        raise ValueError(f"Unsupported device specification: {preferred!r}")

    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
