"""Phase 1 tests covering model config presets, run directory layout, and CLI wiring."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from qwentorch import (
    GenerationConfig,
    Qwen4TextConfig,
    TrainConfig,
    WorkspacePaths,
    format_run_id,
    resolve_device,
    sanitize_slug,
)
from qwentorch.cli import app_main, build_train_parser, prompt_main, train_main
from qwentorch.config import parse_positive_steps


def test_qwen4_35b_a3b_canonical_hybrid_schedule() -> None:
    config = Qwen4TextConfig.qwen4_35b_a3b()
    assert config.num_hidden_layers == 40
    assert config.rotary_dim == 64

    schedule = config.layer_types()
    assert len(schedule) == 40
    assert schedule.count("linear_attention") == 30
    assert schedule.count("full_attention") == 10
    full_indices = [idx for idx, kind in enumerate(schedule) if kind == "full_attention"]
    assert full_indices == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]


def test_scaled_presets_and_json_roundtrip() -> None:
    for preset_name, expected_layers in (("nano", 4), ("small", 12), ("qwen4_35b_a3b", 40)):
        preset = Qwen4TextConfig.from_preset(
            preset_name,
            use_vision=True,
            use_qsa=True,
            use_ngram_ple=True,
            use_mtp=True,
        )
        assert preset.num_hidden_layers == expected_layers
        serialized = json.dumps(preset.to_dict())
        restored = Qwen4TextConfig.from_dict(json.loads(serialized))
        assert restored == preset


def test_config_rejects_invalid_invariants() -> None:
    with pytest.raises(ValueError, match="divisible by num_key_value_heads"):
        Qwen4TextConfig(num_attention_heads=15, num_key_value_heads=2)

    with pytest.raises(ValueError, match="rotary_dim"):
        Qwen4TextConfig(head_dim=32, partial_rotary_factor=0.03125)

    with pytest.raises(ValueError, match="num_experts_per_tok"):
        Qwen4TextConfig(num_experts=8, num_experts_per_tok=9)

    with pytest.raises(ValueError, match="ple_layer_ids"):
        Qwen4TextConfig.nano(use_ngram_ple=True).__class__(
            num_hidden_layers=4,
            use_ngram_ple=True,
            ple_layer_ids=(4,),
        )

    with pytest.raises(IndexError):
        Qwen4TextConfig.nano().layer_type(4)


def test_train_and_generation_config_validation() -> None:
    assert TrainConfig().max_steps == 200
    assert parse_positive_steps("37") == 37
    assert parse_positive_steps("  1 ") == 1

    for bad_raw in ("", "   ", "0", "-5", "+0", "abc", "3.5"):
        with pytest.raises(ValueError, match="positive integer"):
            parse_positive_steps(bad_raw)

    for bad_steps in (0, -1, -37, True):
        with pytest.raises(ValueError, match="positive"):
            TrainConfig(max_steps=bad_steps)

    with pytest.raises(ValueError, match="positive"):
        TrainConfig(batch_size=0)

    with pytest.raises(ValueError, match="non-empty"):
        GenerationConfig(prompt="")


def test_cli_train_step_defaults_overrides_and_invalid_inputs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = build_train_parser()
    for stage in ("pretrain", "sft", "dpo"):
        default_args = parser.parse_args(["--stage", stage])
        assert default_args.max_steps == 200
        custom_args = parser.parse_args(["--stage", stage, "--max-steps", "37"])
        assert custom_args.max_steps == 37

    workspace = WorkspacePaths.from_root(tmp_path)
    for stage in ("pretrain", "sft", "dpo"):
        for bad_numeric in ("0", "-7"):
            rc = train_main(["--workspace", str(tmp_path), "--stage", stage, "--max-steps", bad_numeric])
            assert rc == 1
            err = capsys.readouterr().err
            assert "max_steps must be a positive integer" in err

        for bad_token in ("abc", "3.5"):
            with pytest.raises(SystemExit) as exc_info:
                train_main(["--workspace", str(tmp_path), "--stage", stage, "--max-steps", bad_token])
            assert exc_info.value.code == 2
            capsys.readouterr()

    assert workspace.list_runs() == []


def test_resolve_device_explicit_and_failure_modes() -> None:
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("meta").type == "meta"
    assert resolve_device(None).type in ("mps", "cuda", "cpu")

    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_device("tpu0")


def test_slug_and_run_paths_lifecycle(tmp_path: Path) -> None:
    assert sanitize_slug("  PreTrain / Tiny_Shakespeare!! ") == "pretrain-tiny-shakespeare"
    with pytest.raises(ValueError, match="no alphanumeric"):
        sanitize_slug("   ---   ")

    ts_first = datetime(2026, 12, 8, 11, 30, 5)
    ts_second = datetime(2026, 12, 8, 12, 45, 9)
    assert format_run_id("First Run", timestamp=ts_first) == "20261208_113005-first-run"

    workspace = WorkspacePaths.from_root(tmp_path)
    with pytest.raises(FileNotFoundError):
        workspace.resolve_run("latest")

    first = workspace.create_run("First Run", timestamp=ts_first)
    assert first.model_dir.is_dir()
    assert first.results_dir.is_dir()
    assert first.model_dir.name == first.results_dir.name == "20261208_113005-first-run"

    with pytest.raises(FileExistsError):
        workspace.create_run("First Run", timestamp=ts_first)

    second = workspace.create_run("Second Run", timestamp=ts_second)
    assert [run.run_id for run in workspace.list_runs()] == [first.run_id, second.run_id]
    assert workspace.resolve_run("latest") == second
    assert workspace.resolve_run(first.run_id) == first

    with pytest.raises(ValueError, match="YYYYMMDD_HHMMSS"):
        workspace.resolve_run("invalid_run_name")


def test_cli_entrypoints_help_and_phase_boundaries(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for entry, help_args in (
        (train_main, ["--help"]),
        (prompt_main, ["--help"]),
        (app_main, ["--help"]),
    ):
        with pytest.raises(SystemExit) as exc_info:
            entry(help_args)
        assert exc_info.value.code == 0
    capsys.readouterr()

    assert train_main(["--workspace", str(tmp_path), "--stage", "sft"]) == 1
    assert (tmp_path / "datasets" / "pretrain").is_dir()
    assert (tmp_path / "datasets" / "posttrain").is_dir()
    assert (tmp_path / "models").is_dir()
    assert (tmp_path / "results").is_dir()

    assert prompt_main(["Hello world", "--workspace", str(tmp_path)]) == 1
    assert app_main(["--workspace", str(tmp_path)]) == 1

    captured = capsys.readouterr()
    assert "No saved model runs found" in captured.err
    assert "Interactive terminal (TTY) required" in captured.err


def test_runtime_dependencies_import_cleanly() -> None:
    import matplotlib
    import numpy
    import pyratatui
    import tokenizers
    import torch

    assert matplotlib.__name__ == "matplotlib"
    assert numpy.__name__ == "numpy"
    assert pyratatui.__name__ == "pyratatui"
    assert tokenizers.__name__ == "tokenizers"
    assert torch.__name__ == "torch"
