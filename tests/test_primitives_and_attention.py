"""Unit tests for RMSNorm, partial RoPE, CausalConv1d, GatedDeltaNet, and GatedFullAttention/QSA."""

from __future__ import annotations

import pytest
import torch

from qwentorch.attention import GatedFullAttention
from qwentorch.config import Qwen4Config
from qwentorch.deltanet import GatedDeltaNet
from qwentorch.primitives import CausalConv1d, RMSNorm, RMSNormGated, RotaryEmbedding, apply_partial_rotary_pos_emb


def test_rmsnorm_and_gated_rmsnorm_shapes_and_gradients() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 6, 32, requires_grad=True)
    gate = torch.randn(2, 6, 32, requires_grad=True)

    norm = RMSNorm(32)
    out = norm(x)
    assert out.shape == x.shape
    rms = out.detach().pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-4)

    gated_norm = RMSNormGated(32)
    gated_out = gated_norm(x, gate)
    gated_out.sum().backward()
    assert x.grad is not None and gate.grad is not None


def test_partial_rotary_leaves_unrotated_slice_untouched() -> None:
    torch.manual_seed(1)
    head_dim = 32
    rotary_dim = 8
    rope = RotaryEmbedding(rotary_dim=rotary_dim, max_position_embeddings=128)

    query = torch.randn(2, 4, 5, head_dim)
    key = torch.randn(2, 2, 5, head_dim)
    positions = torch.arange(5).unsqueeze(0).expand(2, -1)
    cos, sin = rope(positions, dtype=query.dtype)

    q_out, k_out = apply_partial_rotary_pos_emb(query, key, cos, sin, rotary_dim=rotary_dim)
    assert q_out.shape == query.shape
    assert k_out.shape == key.shape
    assert torch.equal(q_out[..., rotary_dim:], query[..., rotary_dim:])
    assert torch.equal(k_out[..., rotary_dim:], key[..., rotary_dim:])
    assert not torch.allclose(q_out[..., :rotary_dim], query[..., :rotary_dim])


def test_causal_conv1d_causality_and_incremental_state_parity() -> None:
    torch.manual_seed(2)
    conv = CausalConv1d(channels=16, kernel_size=4)
    x = torch.randn(2, 9, 16)

    perturbed = x.clone()
    perturbed[:, 5:, :] += 10.0
    out_clean, _ = conv(x)
    out_perturbed, _ = conv(perturbed)
    assert torch.allclose(out_clean[:, :5, :], out_perturbed[:, :5, :], atol=1e-6)

    # Prefill shorter than kernel_size - 1 (T=2 < 3) followed by single-step streaming
    prefill, state = conv(x[:, :2, :], return_state=True)
    chunks = [prefill]
    for step in range(2, 9):
        step_out, state = conv(x[:, step : step + 1, :], state, return_state=True)
        chunks.append(step_out)
    streamed = torch.cat(chunks, dim=1)
    assert torch.allclose(out_clean, streamed, atol=1e-6)


def test_gated_deltanet_causality_and_recurrent_cache_parity() -> None:
    torch.manual_seed(3)
    config = Qwen4Config.nano()
    layer = GatedDeltaNet(config, layer_index=0)
    x = torch.randn(2, 10, config.hidden_size)

    perturbed = x.clone()
    perturbed[:, 4:, :] *= -3.0
    full_clean, _ = layer(x)
    full_perturbed, _ = layer(perturbed)
    assert torch.allclose(full_clean[:, :4, :], full_perturbed[:, :4, :], atol=1e-5)

    prefill_out, cache = layer(x[:, :4, :], use_cache=True)
    pieces = [prefill_out]
    for idx in range(4, 10):
        step_out, cache = layer(x[:, idx : idx + 1, :], cache=cache, use_cache=True)
        pieces.append(step_out)
    streamed = torch.cat(pieces, dim=1)
    assert cache is not None and cache.seq_len == 10
    assert torch.allclose(full_clean, streamed, atol=1e-5)


@pytest.mark.parametrize("use_qsa", [False, True])
def test_gated_full_attention_causality_and_kv_cache_parity(use_qsa: bool) -> None:
    torch.manual_seed(4)
    config = Qwen4Config.nano(use_qsa=use_qsa)
    attn = GatedFullAttention(config, layer_index=3)

    # seq_len=16 exceeds nano QSA block_size(4) * top_blocks(2) = 8 so sparse block selection is active
    seq_len = 16
    x = torch.randn(2, seq_len, config.hidden_size)
    pos = torch.arange(seq_len).unsqueeze(0).expand(2, -1)

    perturbed = x.clone()
    perturbed[:, 9:, :] += 5.0
    full_clean, _ = attn(x, pos)
    full_perturbed, _ = attn(perturbed, pos)
    assert torch.allclose(full_clean[:, :9, :], full_perturbed[:, :9, :], atol=1e-5)

    prefill_len = 7
    prefill_out, cache = attn(x[:, :prefill_len, :], pos[:, :prefill_len], use_cache=True)
    pieces = [prefill_out]
    for step in range(prefill_len, seq_len):
        step_out, cache = attn(x[:, step : step + 1, :], pos[:, step : step + 1], cache=cache, use_cache=True)
        pieces.append(step_out)
    streamed = torch.cat(pieces, dim=1)
    assert cache is not None and cache.seq_len == seq_len
    assert torch.allclose(full_clean, streamed, atol=1e-5)
