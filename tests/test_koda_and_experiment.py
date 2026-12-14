"""Focused tests for Krylov-Oblique Delta Addressing (KODA), baseline preservation, and experiment wiring."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from qwentorch import (
    DELTA_ADDRESSING_MODES,
    DeltaAddressingMode,
    GatedDeltaNet,
    Qwen4Config,
    Qwen4ForCausalLM,
    TrainConfig,
    WorkspacePaths,
    center_and_normalize_qk,
    compute_oblique_write_key,
    compute_state_effective_rank,
    compute_step_interference_ratio,
)
from qwentorch.cli import build_train_parser
from qwentorch.experiment import (
    ExperimentConfig,
    build_arm_specs,
    build_experiment_parser,
    experiment_main,
    prepare_experiment_datasets,
    run_experiment,
)

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def test_default_baseline_preservation_and_zero_gamma_identity() -> None:
    default_cfg = Qwen4Config.nano()
    assert default_cfg.delta_addressing == "standard"
    assert default_cfg.koda_gamma == 1.0
    assert default_cfg.koda_ridge == 0.25
    assert TrainConfig().delta_addressing == "standard"

    explicit_std_cfg = Qwen4Config.nano(delta_addressing="standard")
    zero_gamma_koda_cfg = Qwen4Config.nano(delta_addressing="koda", koda_gamma=0.0)

    torch.manual_seed(101)
    model_default = Qwen4ForCausalLM(default_cfg)
    torch.manual_seed(101)
    model_std = Qwen4ForCausalLM(explicit_std_cfg)
    torch.manual_seed(101)
    model_zero_koda = Qwen4ForCausalLM(zero_gamma_koda_cfg)

    input_ids = torch.randint(0, default_cfg.vocab_size, (2, 16))
    with torch.no_grad():
        out_default = model_default(input_ids, labels=input_ids, use_cache=True)
        out_std = model_std(input_ids, labels=input_ids, use_cache=True)
        out_zero = model_zero_koda(input_ids, labels=input_ids, use_cache=True)

    assert torch.equal(out_default.logits, out_std.logits)
    assert out_default.loss is not None and out_std.loss is not None and out_zero.loss is not None
    assert torch.equal(out_default.loss, out_std.loss)
    assert torch.allclose(out_default.logits, out_zero.logits, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_default.loss, out_zero.loss, atol=1e-5, rtol=1e-5)


def test_config_serialization_legacy_compat_and_validation() -> None:
    for mode in DELTA_ADDRESSING_MODES:
        cfg = Qwen4Config.from_preset("nano", use_qsa=True, delta_addressing=mode, koda_gamma=0.8, koda_ridge=0.5)
        restored = Qwen4Config.from_dict(json.loads(json.dumps(cfg.to_dict())))
        assert restored == cfg

    # Legacy config payload without KODA fields restores cleanly to standard baseline defaults
    legacy_payload = Qwen4Config.nano().to_dict()
    legacy_payload.pop("delta_addressing")
    legacy_payload.pop("koda_gamma")
    legacy_payload.pop("koda_ridge")
    restored_legacy = Qwen4Config.from_dict(legacy_payload)
    assert restored_legacy.delta_addressing == "standard"
    assert restored_legacy.koda_gamma == 1.0
    assert restored_legacy.koda_ridge == 0.25

    with pytest.raises(ValueError, match="delta_addressing"):
        Qwen4Config.from_dict({**Qwen4Config.nano().to_dict(), "delta_addressing": "unknown"})

    for bad_gamma in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="koda_gamma"):
            Qwen4Config.nano(delta_addressing="koda", koda_gamma=bad_gamma)
        with pytest.raises(ValueError, match="koda_gamma"):
            TrainConfig(delta_addressing="koda", koda_gamma=bad_gamma)

    for bad_ridge in (0.0, -0.25, float("inf")):
        with pytest.raises(ValueError, match="koda_ridge"):
            Qwen4Config.nano(delta_addressing="koda", koda_ridge=bad_ridge)
        with pytest.raises(ValueError, match="koda_ridge"):
            TrainConfig(delta_addressing="koda", koda_ridge=bad_ridge)

    with pytest.raises(ValueError, match="even linear_key_head_dim"):
        replace(Qwen4Config.nano(), linear_key_head_dim=23, delta_addressing="koda_sham")

    train_parser = build_train_parser()
    parsed_default = train_parser.parse_args([])
    assert parsed_default.delta_addressing == "standard"
    parsed_koda = train_parser.parse_args(["--delta-addressing", "koda", "--koda-gamma", "0.9", "--koda-ridge", "0.3"])
    assert parsed_koda.delta_addressing == "koda"
    assert parsed_koda.koda_gamma == pytest.approx(0.9)
    assert parsed_koda.koda_ridge == pytest.approx(0.3)


def test_koda_algebraic_invariants_crosstalk_contraction_and_norm_bounds() -> None:
    torch.manual_seed(202)
    batch_size, num_heads, head_dim = 2, 4, 24

    # Construct a rank-4 isotropic occupied memory subspace S = sum_{r=1}^4 sigma * u_r w_r^T
    q_u, _ = torch.linalg.qr(torch.randn(batch_size, num_heads, head_dim, 4))
    q_w, _ = torch.linalg.qr(torch.randn(batch_size, num_heads, head_dim, 4))
    sigma = 2.5
    state = sigma * torch.matmul(q_u, q_w.transpose(-2, -1))

    # Positive-orthant SiLU key colliding partially with occupied subspace
    raw_k = F.silu(torch.randn(batch_size, num_heads, head_dim) + 0.5)
    k_step = F.normalize(raw_k, p=2.0, dim=-1)
    v_predicted = (state * k_step.unsqueeze(-1)).sum(dim=-2)

    write_koda = compute_oblique_write_key(state, k_step, v_predicted, gamma=1.0, ridge=0.25, sham_orthogonal=False)
    write_sham = compute_oblique_write_key(state, k_step, v_predicted, gamma=1.0, ridge=0.25, sham_orthogonal=True)

    # 1. Exact current-token read-write alignment <write_key, k_step> == 1.0
    dot_koda = (write_koda * k_step).sum(dim=-1)
    dot_sham = (write_sham * k_step).sum(dim=-1)
    assert torch.allclose(dot_koda, torch.ones_like(dot_koda), atol=1e-5)
    assert torch.allclose(dot_sham, torch.ones_like(dot_sham), atol=1e-5)

    # 2. Exact L2 norm parity between KODA and sham control
    norm_koda = write_koda.norm(p=2.0, dim=-1)
    norm_sham = write_sham.norm(p=2.0, dim=-1)
    assert torch.allclose(norm_koda, norm_sham, atol=1e-5)

    # 3. Scale invariance in S -> c * S and >95% crosstalk suppression on occupied subspace
    v_pred_scaled = ((17.0 * state) * k_step.unsqueeze(-1)).sum(dim=-2)
    write_koda_scaled = compute_oblique_write_key(17.0 * state, k_step, v_pred_scaled, gamma=1.0, ridge=0.25)
    assert torch.allclose(write_koda, write_koda_scaled, atol=1e-5)

    ratio_koda = compute_step_interference_ratio(state, k_step, write_koda)
    ratio_sham = compute_step_interference_ratio(state, k_step, write_sham)
    assert float(ratio_koda.max().item()) < 0.05
    assert float(ratio_sham.mean().item()) > 0.95

    # 4. Exact in-place overwrite recovery when k_step equals an occupied rank-1 key (g_perp == 0)
    u_first = q_u[..., 0]
    w_first = q_w[..., 0]
    rank1_state = sigma * torch.matmul(u_first.unsqueeze(-1), w_first.unsqueeze(-2))
    v_pred_exact = (rank1_state * u_first.unsqueeze(-1)).sum(dim=-2)
    write_exact = compute_oblique_write_key(rank1_state, u_first, v_pred_exact, gamma=1.0, ridge=0.25)
    assert torch.allclose(write_exact, u_first, atol=1e-5)

    # 5. Universal Cauchy-Schwarz + AM-GM norm bound under extreme singular value ratios (100:1)
    gamma, ridge = 0.9, 0.2
    theoretical_cap = math.sqrt(1.0 + (gamma * gamma) / (4.0 * ridge)) + 1e-5
    scales = torch.tensor([100.0, 10.0, 1.0, 0.1]).view(1, 1, 1, 4)
    skew_state = torch.matmul(q_u * scales, q_w.transpose(-2, -1))
    for mix in (0.01, 0.25, 0.75, 0.99, 0.9999):
        probe_k = F.normalize(mix * q_u[..., 0] + (1.0 - mix) * torch.randn_like(k_step), p=2.0, dim=-1)
        probe_v_pred = (skew_state * probe_k.unsqueeze(-1)).sum(dim=-2)
        probe_write = compute_oblique_write_key(skew_state, probe_k, probe_v_pred, gamma=gamma, ridge=ridge)
        norms = probe_write.norm(p=2.0, dim=-1)
        assert float(norms.min().item()) >= 1.0 - 1e-5
        assert float(norms.max().item()) <= theoretical_cap

    # 6. Centered QK helper removes positive mean and normalizes cleanly
    q_c, k_c = center_and_normalize_qk(raw_k, raw_k, query_scale=head_dim**-0.5)
    assert torch.allclose(k_c.mean(dim=-1), torch.zeros(batch_size, num_heads), atol=1e-6)
    assert torch.allclose(k_c.norm(p=2.0, dim=-1), torch.ones(batch_size, num_heads), atol=1e-5)
    assert torch.allclose(q_c.norm(p=2.0, dim=-1), torch.full((batch_size, num_heads), head_dim**-0.5), atol=1e-5)

    # 7. Effective rank distinguishes rank-1 collapse from rank-4 isotropic occupancy
    erank_1 = compute_state_effective_rank(rank1_state)
    erank_4 = compute_state_effective_rank(state)
    assert torch.allclose(erank_1, torch.ones_like(erank_1), atol=1e-4)
    assert torch.allclose(erank_4, torch.full_like(erank_4, 4.0), atol=1e-4)


@pytest.mark.parametrize("mode", DELTA_ADDRESSING_MODES)
def test_all_addressing_modes_causality_cache_parity_and_finite_gradients(mode: DeltaAddressingMode) -> None:
    torch.manual_seed(303)
    config = Qwen4Config.nano(use_qsa=True, use_ngram_ple=True, delta_addressing=mode)
    layer = GatedDeltaNet(config, layer_index=0)
    x = torch.randn(2, 11, config.hidden_size)

    # Prefix causality check
    perturbed = x.clone()
    perturbed[:, 5:, :] = -7.0 * perturbed[:, 5:, :] + 3.0
    clean_out, _ = layer(x)
    pert_out, _ = layer(perturbed)
    assert torch.allclose(clean_out[:, :5, :], pert_out[:, :5, :], atol=1e-5)

    # Full hybrid model incremental cache parity (prefill + token-by-token streaming)
    model = Qwen4ForCausalLM(config)
    model.eval()
    input_ids = torch.randint(0, config.vocab_size, (2, 12))
    with torch.no_grad():
        uncached = model(input_ids, use_cache=False)
        prefill = model(input_ids[:, :5], use_cache=True)
        cache = prefill.cache
        pieces = [prefill.logits]
        for idx in range(5, 12):
            step_out = model(input_ids[:, idx : idx + 1], cache=cache, use_cache=True)
            cache = step_out.cache
            pieces.append(step_out.logits)
        streamed = torch.cat(pieces, dim=1)
    assert torch.allclose(uncached.logits, streamed, atol=1e-4, rtol=1e-4)

    # Smooth finite backward gradients starting from empty state == 0 at step 0
    model.train()
    train_out = model(input_ids, labels=input_ids)
    assert train_out.loss is not None and bool(torch.isfinite(train_out.loss).item())
    train_out.loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name} in mode={mode}"
        assert bool(torch.isfinite(param.grad).all().item()), f"Non-finite gradient for {name} in mode={mode}"


def test_exact_zero_extra_parameter_parity_across_all_scales_on_meta_device() -> None:
    for preset_name in ("nano", "small", "qwen4_35b_a3b"):
        baseline_cfg = Qwen4Config.from_preset(preset_name, use_qsa=True, delta_addressing="standard")
        with torch.device("meta"):
            baseline_summary = Qwen4ForCausalLM(baseline_cfg).parameter_summary()

        for mode in ("koda", "centered_qk", "koda_sham"):
            arm_cfg = Qwen4Config.from_preset(preset_name, use_qsa=True, delta_addressing=mode)
            with torch.device("meta"):
                arm_model = Qwen4ForCausalLM(arm_cfg)
                meta_ids = torch.zeros(2, 12, dtype=torch.long, device="meta")
                meta_out = arm_model(meta_ids, labels=meta_ids)
            assert meta_out.logits.shape == (2, 12, arm_cfg.vocab_size)
            assert arm_model.parameter_summary() == baseline_summary


def test_experiment_dataset_preparation_cli_guards_and_end_to_end_wiring(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = build_experiment_parser()
    default_args = parser.parse_args([])
    assert default_args.preset == "nano"
    assert default_args.max_steps == 360
    assert default_args.seeds == "11,22,33"

    # Invalid arguments exit cleanly with code 1
    assert experiment_main(["--workspace", str(tmp_path), "--seq-len", "32"]) == 1
    assert "seq_len >= 96" in capsys.readouterr().err

    workspace = WorkspacePaths.from_root(tmp_path)
    micro_cfg = ExperimentConfig(
        preset="nano",
        seeds=(7,),
        data_seed=99,
        max_steps=2,
        extra_compute_multiplier=1.5,
        batch_size=2,
        seq_len=176,
        vocab_size=320,
        learning_rate=1e-3,
        facts_per_episode=4,
        queries_per_episode=2,
        prose_sentences_per_episode=2,
        train_episodes=8,
        val_episodes=4,
        eval_interval=1,
        slug="unit-koda-study",
        device="cpu",
    )

    arms = build_arm_specs(micro_cfg)
    assert [arm.name for arm in arms] == ["standard", "centered_qk", "koda_sham", "standard_extra_compute", "koda"]
    assert arms[3].max_steps == 3

    benchmark = prepare_experiment_datasets(micro_cfg, workspace)
    assert benchmark.train_path.is_file()
    assert benchmark.val_path.is_file()
    assert benchmark.manifest_path.is_file()
    assert benchmark.tokenizer_path.is_file()
    assert len(benchmark.train_episodes) == 8
    assert len(benchmark.val_episodes) == 4
    assert benchmark.val_query_count == 8

    for ep in benchmark.val_episodes:
        assert ep.audit_start_pos > 12
        assert int(ep.prose_mask.sum().item()) > 8
        assert int(ep.recall_mask.sum().item()) >= 2
        # All recall query targets must lie strictly beyond QSA block 0 [0..3]
        first_recall_idx = int(torch.nonzero(ep.recall_mask, as_tuple=False)[0].item())
        assert first_recall_idx >= 16

    paths = run_experiment(micro_cfg, workspace, quiet=True)
    assert paths.settings_path.is_file()
    assert paths.measurements_json_path.is_file()
    assert paths.measurements_jsonl_path.is_file()
    assert paths.summary_md_path.is_file()
    assert paths.figure_path.is_file()
    assert paths.figure_path.read_bytes()[:8] == _PNG_SIGNATURE

    settings = json.loads(paths.settings_path.read_text(encoding="utf-8"))
    measurements = json.loads(paths.measurements_json_path.read_text(encoding="utf-8"))
    jsonl_rows = [json.loads(line) for line in paths.measurements_jsonl_path.read_text(encoding="utf-8").splitlines()]
    summary_text = paths.summary_md_path.read_text(encoding="utf-8")

    assert len(measurements["arm_summaries"]) == 5
    assert len(measurements["runs"]) == 5
    assert len(jsonl_rows) == 5
    assert settings["parameter_parity_summary"]["grand_total_params"] > 0
    assert len({row["grand_total_params"] for row in jsonl_rows}) == 1
    assert "KODA Controlled Experiment Summary" in summary_text
    assert "`koda`" in summary_text and "`koda_sham`" in summary_text and "`centered_qk`" in summary_text
