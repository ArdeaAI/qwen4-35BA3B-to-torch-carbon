"""Gated DeltaNet linear attention block used in 3 of every 4 Qwen4 decoder layers."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from qwentorch.config import Qwen4Config
from qwentorch.primitives import CausalConv1d, RMSNormGated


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
            for step in range(seq_len):
                state = state * alpha[:, step, :, None, None]
                k_step = k_fp32[:, step]
                v_predicted = (state * k_step.unsqueeze(-1)).sum(dim=-2)
                delta = beta[:, step].unsqueeze(-1) * (v_fp32[:, step] - v_predicted)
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
