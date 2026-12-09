"""Phase 2 tests for Byte-Level BPE tokenizer, dataset windowing, pre-training convergence, snapshots, and PNG charts."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
import torch

from qwentorch import Qwen4Tokenizer, TrainConfig, WorkspacePaths, load_run_snapshot
from qwentorch.cli import train_main
from qwentorch.data import (
    CausalPretrainDataset,
    ensure_default_pretrain_corpus,
    resolve_pretrain_corpus_files,
    tokenize_corpus_files,
)
from qwentorch.train import cosine_lr_at_step, run_training

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def test_bpe_tokenizer_roundtrip_chatml_and_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="vocab_size must be >="):
        Qwen4Tokenizer.train_from_texts(["hello"], vocab_size=100)

    sample_texts = [
        "Gated DeltaNet updates recurrent state with alpha decay and beta error correction.",
        "Sparse Mixture of Experts activates top-k SwiGLU experts alongside a shared expert.",
    ] * 8
    tokenizer = Qwen4Tokenizer.train_from_texts(sample_texts, vocab_size=400)
    assert 262 <= tokenizer.vocab_size <= 400

    tok_path = tmp_path / "tokenizer.json"
    tokenizer.save(tok_path)
    reloaded = Qwen4Tokenizer.load(tok_path)

    # Unseen ASCII, code punctuation, and multi-byte UTF-8 round-trip cleanly via byte-level alphabet
    probe = "Unseen symbols: {x_t -> y_t} & cafe \u03b1\u03b2\u03b3!"
    ids = reloaded.encode(probe, add_eos=True)
    assert ids[-1] == reloaded.eos_token_id
    assert reloaded.decode(ids, skip_special_tokens=True) == probe

    chat = reloaded.format_chat([("user", "What is RoPE?"), ("assistant", "Rotary embeddings.")], add_generation_prompt=True)
    assert chat.startswith("<|im_start|>user\nWhat is RoPE?<|im_end|>\n")
    assert chat.endswith("<|im_start|>assistant\n")

    with pytest.raises(FileNotFoundError):
        Qwen4Tokenizer.load(tmp_path / "missing.json")


def test_default_corpus_and_causal_dataset_windowing(tmp_path: Path) -> None:
    workspace = WorkspacePaths.from_root(tmp_path)
    default_files = resolve_pretrain_corpus_files(workspace)
    assert len(default_files) == 1
    assert default_files[0].name == "foundations.txt"
    assert default_files[0] == ensure_default_pretrain_corpus(workspace)

    tokenizer = Qwen4Tokenizer.train_from_files(default_files, vocab_size=512)
    stream = tokenize_corpus_files(default_files, tokenizer)
    assert stream.ndim == 1 and stream.numel() > 1024

    dataset = CausalPretrainDataset(stream, seq_len=64)
    assert len(dataset) > 10
    assert dataset[0].shape == (64,)
    assert torch.equal(dataset[len(dataset) - 1], stream[-64:])

    with pytest.raises(ValueError, match="shorter than seq_len"):
        CausalPretrainDataset(stream[:10], seq_len=32)

    with pytest.raises(ValueError, match="seq_len >= 2"):
        CausalPretrainDataset(stream, seq_len=1)


def test_cosine_lr_warmup_and_floor() -> None:
    peak = 1e-3
    lrs = [cosine_lr_at_step(step, max_steps=100, peak_lr=peak) for step in range(1, 101)]
    assert lrs[0] < lrs[9] == pytest.approx(peak)
    assert lrs[-1] == pytest.approx(peak * 0.1)
    assert lrs[50] < peak and lrs[50] > peak * 0.1


def test_pretrain_convergence_snapshot_reload_and_matplotlib_charts(tmp_path: Path) -> None:
    workspace = WorkspacePaths.from_root(tmp_path)
    workspace.ensure_base_dirs()

    # Compact patterned corpus so 20 steps on CPU measurably drops cross-entropy loss
    corpus_file = workspace.pretrain_datasets_dir / "mini_pattern.txt"
    corpus_file.write_text(
        ("Hybrid Gated DeltaNet and Sparse MoE route tokens cleanly across layers.\n" * 40),
        encoding="utf-8",
    )

    train_cfg = TrainConfig(
        stage="pretrain",
        preset="nano",
        slug="unit-pretrain",
        dataset_path=corpus_file,
        batch_size=2,
        seq_len=32,
        max_steps=20,
        learning_rate=3e-3,
        seed=7,
        device="cpu",
        use_qsa=True,
        use_ngram_ple=True,
        use_mtp=True,
    )
    run_paths = run_training(train_cfg, workspace, quiet=True)

    assert run_paths.model_dir.name == run_paths.results_dir.name == run_paths.run_id
    assert run_paths.config_path.is_file()
    assert run_paths.tokenizer_path.is_file()
    assert run_paths.checkpoint_path.is_file()
    assert run_paths.metadata_path.is_file()
    assert run_paths.metrics_path.is_file()
    assert run_paths.summary_path.is_file()

    for chart_path in (run_paths.training_curves_path, run_paths.expert_routing_path):
        assert chart_path.is_file()
        raw_bytes = chart_path.read_bytes()
        assert len(raw_bytes) > 1024
        assert raw_bytes[:8] == _PNG_SIGNATURE

    records = [json.loads(line) for line in run_paths.metrics_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 20
    assert records[0]["step"] == 1 and records[-1]["step"] == 20
    assert records[-1]["ce_loss"] < records[0]["ce_loss"] - 1.5
    assert records[-1]["mtp_loss"] is not None

    summary = json.loads(run_paths.summary_path.read_text(encoding="utf-8"))
    expert_totals = sum(sum(row) for row in summary["expert_counts_per_layer"])
    assert expert_totals == 20 * 2 * 32 * 4 * 2

    # Reload via 'latest' selector and confirm forward execution matches saved config
    restored = load_run_snapshot(workspace.resolve_run("latest"), device="cpu")
    assert restored.run_paths == run_paths
    probe_ids = torch.tensor([restored.tokenizer.encode("Hybrid Gated DeltaNet")[:8]], dtype=torch.long)
    with torch.no_grad():
        logits_first = restored.model(probe_ids).logits
        logits_second = load_run_snapshot(run_paths, device="cpu").model(probe_ids).logits
    assert torch.equal(logits_first, logits_second)

    # Ensure unique timestamp prefix if continued within the same second using a distinct slug
    continued_cfg = TrainConfig(
        stage="pretrain",
        preset="nano",
        slug="unit-continued",
        dataset_path=corpus_file,
        base_run="latest",
        batch_size=2,
        seq_len=32,
        max_steps=3,
        learning_rate=1e-3,
        device="cpu",
    )
    continued_paths = run_training(continued_cfg, workspace, quiet=True)
    assert continued_paths.run_id != run_paths.run_id
    assert continued_paths.checkpoint_path.is_file()


def test_cli_train_smoke_and_failure_guards_leave_no_orphan_runs(tmp_path: Path) -> None:
    workspace = WorkspacePaths.from_root(tmp_path)

    with pytest.raises(ValueError, match="exceeds single-workstation training memory"):
        run_training(TrainConfig(preset="qwen4_35b_a3b", device="cpu"), workspace, quiet=True)
    assert workspace.list_runs() == []

    with pytest.raises(FileNotFoundError):
        run_training(TrainConfig(dataset_path=tmp_path / "nonexistent.txt", device="cpu"), workspace, quiet=True)
    assert workspace.list_runs() == []

    time.sleep(0.01)
    rc = train_main(
        [
            "--workspace",
            str(tmp_path),
            "--preset",
            "nano",
            "--slug",
            "cli-smoke",
            "--max-steps",
            "3",
            "--batch-size",
            "2",
            "--seq-len",
            "32",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    latest = workspace.resolve_run("latest")
    assert latest.run_id.endswith("-cli-smoke")
    assert latest.training_curves_path.is_file()
    assert latest.expert_routing_path.is_file()
