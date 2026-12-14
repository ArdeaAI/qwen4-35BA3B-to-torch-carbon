"""Gated DeltaNet linear attention block used in 3 of every 4 Qwen4 decoder layers."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from qwentorch.config import DeltaAddressingMode, Qwen4Config
from qwentorch.primitives import CausalConv1d, RMSNormGated, rotate_half


def center_and_normalize_qk(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    query_scale: float,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project query and key onto the zero-mean hypersphere equator before L2 normalization."""
    q_centered = query.to(torch.float32)
    k_centered = key.to(torch.float32)
    q_centered = q_centered - q_centered.mean(dim=-1, keepdim=True)
    k_centered = k_centered - k_centered.mean(dim=-1, keepdim=True)
    q_normed = q_centered * torch.rsqrt((q_centered * q_centered).sum(dim=-1, keepdim=True) + eps) * query_scale
    k_normed = k_centered * torch.rsqrt((k_centered * k_centered).sum(dim=-1, keepdim=True) + eps)
    return q_normed, k_normed


def compute_oblique_write_key(
    state: torch.Tensor,
    k_step: torch.Tensor,
    v_predicted: torch.Tensor,
    *,
    gamma: float = 1.0,
    ridge: float = 0.25,
    sham_orthogonal: bool = False,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute Krylov-Oblique Delta Addressing (KODA) write direction in span{k_t, S_{t-1} S_{t-1}^T k_t}.

    Preserves <write_key, k_step> == <k_step, k_step> (exact current-token write gain) while deflecting
    away from occupied singular directions of `state` without storing a d_k x d_k covariance matrix.
    When `sham_orthogonal=True`, applies an isometric `rotate_half` twist inside k_step^perp that preserves
    both <write_key, k_step> and ||write_key||_2 while decoupling from the occupied-subspace echo.
    """
    s1 = (v_predicted * v_predicted).sum(dim=-1, keepdim=True)
    g_step = torch.matmul(state, v_predicted.unsqueeze(-1)).squeeze(-1)
    g_dot_k = (g_step * k_step).sum(dim=-1, keepdim=True)
    g_perp = g_step - g_dot_k * k_step
    g_perp_norm2 = (g_perp * g_perp).sum(dim=-1, keepdim=True)

    h_perp = torch.matmul(state.transpose(-2, -1), g_perp.unsqueeze(-1)).squeeze(-1)
    h_perp_norm2 = (h_perp * h_perp).sum(dim=-1, keepdim=True)

    denom = h_perp_norm2 + (ridge * s1 * g_perp_norm2) + eps
    kappa = gamma * (g_perp_norm2 / denom)

    if sham_orthogonal:
        j_k = rotate_half(k_step)
        j_g = rotate_half(g_perp)
        alpha = (g_perp * j_k).sum(dim=-1, keepdim=True)
        deflection_dir = j_g + alpha * (k_step + j_k)
    else:
        deflection_dir = g_perp

    return k_step - kappa * deflection_dir


def compute_step_interference_ratio(
    state: torch.Tensor,
    k_step: torch.Tensor,
    write_key: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Measure retroactive crosstalk energy ||S^T write_key||_2^2 / (||S^T k_step||_2^2 + eps) per head."""
    base_proj = torch.matmul(state.transpose(-2, -1), k_step.unsqueeze(-1)).squeeze(-1)
    oblique_proj = torch.matmul(state.transpose(-2, -1), write_key.unsqueeze(-1)).squeeze(-1)
    base_energy = (base_proj * base_proj).sum(dim=-1)
    oblique_energy = (oblique_proj * oblique_proj).sum(dim=-1)
    return oblique_energy / (base_energy + eps)


def compute_state_effective_rank(recurrent_state: torch.Tensor, *, eps: float = 1e-12) -> torch.Tensor:
    """Compute Roy-Vetterli spectral-entropy effective rank of recurrent states (CPU float32 SVD for MPS safety)."""
    cpu_state = recurrent_state.detach().cpu().to(torch.float32)
    singular_values = torch.linalg.svdvals(cpu_state)
    total = singular_values.sum(dim=-1, keepdim=True).clamp_min(eps)
    probs = singular_values / total
    entropy = -(probs * torch.log(probs.clamp_min(eps))).sum(dim=-1)
    return torch.exp(entropy)


@dataclass(slots=True)
class DeltaNetCache:
    """Rolling causal conv1d buffer and recurrent key-value memory matrix for GatedDeltaNet."""

    conv_state: torch.Tensor
    recurrent_state: torch.Tensor
    seq_len: int = 0


class GatedDeltaNet(nn.Module):
    """Gated Delta-Rule linear attention with causal short conv and gated RMSNorm readout."""

    def __init__(self, config: Qwen4Config, layer_index: int) -> None:
        super().__init__()
        self.layer_index = layer_index
        self.hidden_size = config.hidden_size
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim

        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.v_per_k_group = self.num_v_heads // self.num_k_heads
        self.delta_addressing: DeltaAddressingMode = config.delta_addressing
        self.koda_gamma = config.koda_gamma
        self.koda_ridge = config.koda_ridge

        # Fused input projections matching Qwen4 GatedDeltaNet parameter layout
        self.in_proj_qkvz = nn.Linear(self.hidden_size, self.conv_dim + self.value_dim, bias=False)
        self.in_proj_ba = nn.Linear(self.hidden_size, 2 * self.num_v_heads, bias=False)

        self.conv1d = CausalConv1d(self.conv_dim, kernel_size=config.linear_conv_kernel_dim)
        self.A_log = nn.Parameter(torch.log(torch.linspace(1.0, 16.0, self.num_v_heads, dtype=torch.float32)))
        self.dt_bias = nn.Parameter(torch.full((self.num_v_heads,), 0.1, dtype=torch.float32))

        self.norm = RMSNormGated(self.head_v_dim, eps=config.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        cache: DeltaNetCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, DeltaNetCache | None]:
        batch_size, seq_len, _ = hidden_states.shape
        input_dtype = hidden_states.dtype

        qkvz = self.in_proj_qkvz(hidden_states)
        qkv, z_gate = torch.split(qkvz, [self.conv_dim, self.value_dim], dim=-1)

        ba = self.in_proj_ba(hidden_states)
        beta_raw, alpha_raw = ba.chunk(2, dim=-1)

        prev_conv = None if cache is None else cache.conv_state
        qkv_conv, next_conv = self.conv1d(qkv, prev_conv, return_state=use_cache)
        qkv_act = F.silu(qkv_conv)

        query, key, value = torch.split(qkv_act, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.view(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        key = key.view(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        value = value.view(batch_size, seq_len, self.num_v_heads, self.head_v_dim)

        if self.v_per_k_group > 1:
            query = query.repeat_interleave(self.v_per_k_group, dim=2)
            key = key.repeat_interleave(self.v_per_k_group, dim=2)

        if self.delta_addressing == "centered_qk":
            q_fp32, k_fp32 = center_and_normalize_qk(query, key, query_scale=self.head_k_dim**-0.5)
        else:
            q_fp32 = F.normalize(query.to(torch.float32), p=2.0, dim=-1, eps=1e-6) * (self.head_k_dim**-0.5)
            k_fp32 = F.normalize(key.to(torch.float32), p=2.0, dim=-1, eps=1e-6)
        v_fp32 = value.to(torch.float32)

        beta = torch.sigmoid(beta_raw.to(torch.float32))
        decay_rate = -torch.exp(self.A_log.to(torch.float32)).view(1, 1, -1) * F.softplus(alpha_raw.to(torch.float32) + self.dt_bias.to(torch.float32).view(1, 1, -1))
        alpha = torch.exp(decay_rate)

        if cache is None:
            state = torch.zeros(
                batch_size,
                self.num_v_heads,
                self.head_k_dim,
                self.head_v_dim,
                dtype=torch.float32,
                device=hidden_states.device,
            )
            past_len = 0
        else:
            state = cache.recurrent_state
            past_len = cache.seq_len

        if hidden_states.is_meta:
            outputs = torch.empty(
                batch_size,
                seq_len,
                self.num_v_heads,
                self.head_v_dim,
                dtype=input_dtype,
                device=hidden_states.device,
            )
        else:
            step_outputs: list[torch.Tensor] = []
            use_oblique = self.delta_addressing in ("koda", "koda_sham")
            use_sham = self.delta_addressing == "koda_sham"
            for step in range(seq_len):
                state = state * alpha[:, step, :, None, None]
                k_step = k_fp32[:, step]
                v_predicted = (state * k_step.unsqueeze(-1)).sum(dim=-2)
                delta = beta[:, step].unsqueeze(-1) * (v_fp32[:, step] - v_predicted)
                if use_oblique:
                    write_key = compute_oblique_write_key(
                        state,
                        k_step,
                        v_predicted,
                        gamma=self.koda_gamma,
                        ridge=self.koda_ridge,
                        sham_orthogonal=use_sham,
                    )
                    state = state + write_key.unsqueeze(-1) * delta.unsqueeze(-2)
                else:
                    state = state + k_step.unsqueeze(-1) * delta.unsqueeze(-2)
                readout = (state * q_fp32[:, step].unsqueeze(-1)).sum(dim=-2)
                step_outputs.append(readout)
            outputs = torch.stack(step_outputs, dim=1).to(input_dtype)

        z_reshaped = z_gate.view(batch_size, seq_len, self.num_v_heads, self.head_v_dim)
        gated_out = self.norm(outputs, z_reshaped).reshape(batch_size, seq_len, self.value_dim)
        projected = self.out_proj(gated_out)

        next_cache: DeltaNetCache | None = None
        if use_cache:
            assert next_conv is not None
            next_cache = DeltaNetCache(conv_state=next_conv, recurrent_state=state, seq_len=past_len + seq_len)
        return projected, next_cache
