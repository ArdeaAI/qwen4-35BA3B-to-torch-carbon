"""Unit tests for SparseMoE, PLE, MTP, Vision ViT, hybrid caching, MPS execution, and 35B-A3B meta verification."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from qwentorch.config import Qwen4Config
from qwentorch.extensions import MTPPredictorStage, PerLayerNgramEmbedding
from qwentorch.model import Qwen4ForCausalLM
from qwentorch.moe import Qwen4SparseMoEBlock


def test_sparse_moe_routing_counts_and_gradient_flow() -> None:
    torch.manual_seed(10)
    config = Qwen4Config.nano()
    moe = Qwen4SparseMoEBlock(config, layer_index=0)
    x = torch.randn(3, 5, config.hidden_size, requires_grad=True)

    out = moe(x)
    assert out.hidden_states.shape == x.shape
    assert int(out.expert_counts.sum().item()) == 3 * 5 * config.num_experts_per_tok

    total = out.hidden_states.sum() + out.router_aux_loss
    total.backward()
    assert x.grad is not None
    assert moe.gate.weight.grad is not None
    assert moe.experts.gate_up_proj.grad is not None
    assert moe.experts.down_proj.grad is not None
    assert moe.shared_expert.gate_proj.weight.grad is not None
    assert moe.shared_expert_gate.weight.grad is not None


def test_full_multimodal_model_with_vision_qsa_ple_and_mtp() -> None:
    torch.manual_seed(11)
    base_nano = Qwen4Config.nano(use_vision=True, use_qsa=True, use_ngram_ple=True, use_mtp=True)
    vision_with_deepstack = replace(base_nano.vision_config, deepstack_visual_indexes=(0,))
    config = replace(base_nano, mtp_num_heads=2, vision_config=vision_with_deepstack)

    model = Qwen4ForCausalLM(config)

    # Nano ViT: patch_size=4, spatial_merge_size=2 -> 16x16 image yields (4/2)*(4/2) = 4 merged tokens
    # 5D video with T=4 frames, temporal_patch_size=2, 8x8 spatial -> (4/2) * (2/2)*(2/2) = 2 merged tokens
    images = torch.randn(2, 3, 16, 16)
    videos = torch.randn(2, 3, 4, 8, 8)

    input_ids = torch.randint(0, config.vocab_size - 10, (2, 14))
    input_ids[:, 1:5] = config.image_token_id
    input_ids[:, 6:8] = config.video_token_id
    labels = input_ids.clone()

    output = model(input_ids, labels=labels, images=images, videos=videos)
    assert output.logits.shape == (2, 14, config.vocab_size)
    assert output.loss is not None and torch.isfinite(output.loss)
    assert output.ce_loss is not None and torch.isfinite(output.ce_loss)
    assert output.mtp_loss is not None and torch.isfinite(output.mtp_loss)
    assert len(output.mtp_logits) == 2
    assert output.expert_counts.shape == (config.num_hidden_layers, config.num_experts)

    output.loss.backward()
    assert model.vision_tower is not None
    assert model.vision_tower.patch_embed.weight.grad is not None
    ple_layer = model.ple_layers["1"]
    assert isinstance(ple_layer, PerLayerNgramEmbedding)
    assert ple_layer.embedding.weight.grad is not None
    assert model.mtp_head is not None
    mtp_stage = model.mtp_head.stages[0]
    assert isinstance(mtp_stage, MTPPredictorStage)
    assert mtp_stage.eh_proj.weight.grad is not None

    # Speculative MTP token drafting from final step hidden state
    last_hidden = output.last_hidden_state[:, -1:, :].detach()
    first_tok = output.logits[:, -1:, :].argmax(dim=-1)
    base_pos = torch.full((2, 1), 14, dtype=torch.long)
    drafted = model.mtp_head.draft_tokens(last_hidden, first_tok, base_pos, model.embed_tokens, model.lm_head)
    assert drafted.shape == (2, 2)
    assert int(drafted.min().item()) >= 0 and int(drafted.max().item()) < config.vocab_size


def test_vision_dynamic_resolution_and_mismatch_errors() -> None:
    torch.manual_seed(12)
    text_only_model = Qwen4ForCausalLM(Qwen4Config.nano(use_vision=False))
    with pytest.raises(ValueError, match="use_vision is False"):
        text_only_model(torch.zeros(1, 4, dtype=torch.long), images=torch.randn(1, 3, 8, 8))

    mm_config = Qwen4Config.nano(use_vision=True)
    mm_model = Qwen4ForCausalLM(mm_config)

    # 40x32 exceeds base pos_grid_size*patch_size (8*4=32), exercising 2D bilinear pos_embed interpolation
    # Merged visual tokens = (40 / 8) * (32 / 8) = 5 * 4 = 20
    hi_res_image = torch.randn(1, 3, 40, 32)
    bad_ids = torch.zeros(1, 10, dtype=torch.long)
    bad_ids[:, :4] = mm_config.image_token_id
    with pytest.raises(ValueError, match="placeholder tokens"):
        mm_model(bad_ids, images=hi_res_image)

    valid_ids = torch.zeros(1, 24, dtype=torch.long)
    valid_ids[:, 2:22] = mm_config.image_token_id
    valid_out = mm_model(valid_ids, images=hi_res_image)
    assert valid_out.logits.shape == (1, 24, mm_config.vocab_size)


@pytest.mark.parametrize("use_qsa", [False, True])
def test_hybrid_cache_incremental_decoding_matches_full_forward(use_qsa: bool) -> None:
    torch.manual_seed(13)
    config = Qwen4Config.nano(use_qsa=use_qsa, use_ngram_ple=True)
    model = Qwen4ForCausalLM(config)
    model.eval()

    input_ids = torch.randint(0, config.vocab_size, (2, 12))
    with torch.no_grad():
        full_out = model(input_ids, use_cache=False)

        prefill_out = model(input_ids[:, :5], use_cache=True)
        cache = prefill_out.cache
        step_logits = [prefill_out.logits]
        for step in range(5, 12):
            step_out = model(input_ids[:, step : step + 1], cache=cache, use_cache=True)
            cache = step_out.cache
            step_logits.append(step_out.logits)
        streamed_logits = torch.cat(step_logits, dim=1)

    assert cache is not None and cache.past_seq_len == 12
    assert torch.allclose(full_out.logits, streamed_logits, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS backend not available on host")
def test_apple_silicon_mps_forward_backward_smoke() -> None:
    torch.manual_seed(14)
    device = torch.device("mps")
    config = Qwen4Config.nano(use_vision=True, use_qsa=True, use_ngram_ple=True, use_mtp=True)
    model = Qwen4ForCausalLM(config).to(device)

    images = torch.randn(1, 3, 8, 8, device=device)
    input_ids = torch.randint(0, config.vocab_size - 5, (1, 8), device=device)
    input_ids[:, 1:2] = config.image_token_id
    out = model(input_ids, labels=input_ids, images=images)
    assert out.loss is not None
    out.loss.backward()
    assert torch.isfinite(out.loss.detach().cpu())


def test_canonical_qwen4_35b_a3b_topology_and_param_budget_on_meta_device() -> None:
    config = Qwen4Config.qwen4_35b_a3b(
        use_vision=True,
        use_qsa=True,
        use_ngram_ple=True,
        use_mtp=True,
    )
    with torch.device("meta"):
        model = Qwen4ForCausalLM(config)
        meta_ids = torch.zeros(2, 16, dtype=torch.long, device="meta")
        meta_images = torch.empty(1, 3, 32, 32, device="meta")
        meta_out = model(meta_ids, labels=meta_ids, images=meta_images)

    assert meta_out.logits.shape == (2, 16, 248_320)
    assert meta_out.loss is not None
    assert len(meta_out.mtp_logits) == 1
    assert len(model.layers) == 40
    assert model.vision_tower is not None and len(model.vision_tower.blocks) == 27

    summary = model.parameter_summary()
    # Base 35B-A3B text trunk: ~34.7B total parameters, ~2.93B active per token
    assert 34_000_000_000 <= summary["trunk_total_params"] <= 36_000_000_000
    assert 2_800_000_000 <= summary["trunk_active_params_per_token"] <= 3_500_000_000
    # 20.48B PLE n-gram table + ~430M 27-layer ViT + ~860M MTP stage
    assert 20_000_000_000 <= summary["ple_params"] <= 21_000_000_000
    assert 350_000_000 <= summary["vision_params"] <= 600_000_000
    assert 800_000_000 <= summary["mtp_params"] <= 2_000_000_000
