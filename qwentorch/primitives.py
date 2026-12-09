"""Core normalization, partial RoPE, and causal depthwise conv1d primitives."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization computed in float32 for numerical stability."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_fp32 = hidden_states.to(torch.float32)
        variance = hidden_fp32.pow(2).mean(dim=-1, keepdim=True)
        normed = hidden_fp32 * torch.rsqrt(variance + self.eps)
        return normed.to(input_dtype) * self.weight


class RMSNormGated(nn.Module):
    """SiLU-gated Root Mean Square Normalization used on Gated DeltaNet head outputs."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_fp32 = hidden_states.to(torch.float32)
        gate_fp32 = gate.to(torch.float32)
        variance = hidden_fp32.pow(2).mean(dim=-1, keepdim=True)
        normed = hidden_fp32 * torch.rsqrt(variance + self.eps)
        gated = normed * F.silu(gate_fp32)
        return gated.to(input_dtype) * self.weight


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate paired half-dimensions (-x2, x1) for rotary position embeddings."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    """Partial Rotary Position Embedding supporting arbitrary rotary_dim <= head_dim."""

    inv_freq: torch.Tensor

    def __init__(self, rotary_dim: int, max_position_embeddings: int = 1_048_576, base: float = 10_000_000.0) -> None:
        super().__init__()
        if rotary_dim <= 0 or rotary_dim % 2 != 0:
            raise ValueError(f"rotary_dim must be a positive even integer, got {rotary_dim}.")
        self.rotary_dim = rotary_dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        exponents = torch.arange(0, rotary_dim, 2, dtype=torch.float32) / float(rotary_dim)
        inv_freq = 1.0 / (base**exponents)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: (batch, seq_len) -> cos, sin: (batch, seq_len, rotary_dim)
        positions = position_ids.to(torch.float32).unsqueeze(-1)
        freqs = positions * self.inv_freq.to(torch.float32).view(1, 1, -1)
        angles = torch.cat((freqs, freqs), dim=-1)
        return angles.cos().to(dtype), angles.sin().to(dtype)


def apply_partial_rotary_pos_emb(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to the leading rotary_dim channels of query and key."""
    cos_expanded = cos.unsqueeze(1)
    sin_expanded = sin.unsqueeze(1)

    q_rot, q_pass = query[..., :rotary_dim], query[..., rotary_dim:]
    k_rot, k_pass = key[..., :rotary_dim], key[..., rotary_dim:]

    q_rot_out = (q_rot * cos_expanded) + (rotate_half(q_rot) * sin_expanded)
    k_rot_out = (k_rot * cos_expanded) + (rotate_half(k_rot) * sin_expanded)

    if rotary_dim == query.shape[-1]:
        return q_rot_out, k_rot_out
    return torch.cat((q_rot_out, q_pass), dim=-1), torch.cat((k_rot_out, k_pass), dim=-1)


class CausalConv1d(nn.Module):
    """Causal depthwise 1D convolution with exact rolling state for incremental decoding."""

    def __init__(self, channels: int, kernel_size: int = 4) -> None:
        super().__init__()
        if channels <= 0 or kernel_size < 1:
            raise ValueError("CausalConv1d requires channels > 0 and kernel_size >= 1.")
        self.channels = channels
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=kernel_size,
            groups=channels,
            padding=0,
            bias=True,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        conv_state: torch.Tensor | None = None,
        *,
        return_state: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size, _, _ = hidden_states.shape
        x_channels_first = hidden_states.transpose(1, 2)

        if self.kernel_size > 1:
            if conv_state is None:
                prefix = torch.zeros(
                    batch_size,
                    self.channels,
                    self.kernel_size - 1,
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                )
            else:
                prefix = conv_state
            padded = torch.cat((prefix, x_channels_first), dim=-1)
            next_state = padded[..., -(self.kernel_size - 1) :] if return_state else None
        else:
            padded = x_channels_first
            next_state = torch.zeros(batch_size, self.channels, 0, dtype=hidden_states.dtype, device=hidden_states.device) if return_state else None

        out = self.conv(padded).transpose(1, 2)
        return out, next_state
