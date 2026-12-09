"""Phase 3 tests for stateful hybrid generation, MTP speculative parity, sampling, and `uv run prompt`."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from qwentorch import (
    GenerationConfig,
    TrainConfig,
    WorkspacePaths,
    generate_from_loaded,
    load_run_snapshot,
    sample_next_token,
)
from qwentorch.cli import prompt_main
from qwentorch.train import run_training


def test_sample_next_token_greedy_topk_topp_and_vocab_limit() -> None:
    # Untrained slot 7 has the largest raw logit (+50.0), but vocab_limit=6 masks slots >= 6
    logits = torch.tensor([[0.1, 1.5, 4.0, 3.8, -1.0, 0.2, 50.0, 60.0]])
    greedy = sample_next_token(logits, temperature=0.0, vocab_limit=6)
    assert int(greedy.item()) == 2

    gen_a = torch.Generator(device="cpu").manual_seed(99)
    gen_b = torch.Generator(device="cpu").manual_seed(99)
    draws_a = [int(sample_next_token(logits, temperature=1.0, top_k=2, top_p=1.0, vocab_limit=6, generator=gen_a).item()) for _ in range(40)]
    draws_b = [int(sample_next_token(logits, temperature=1.0, top_k=2, top_p=1.0, vocab_limit=6, generator=gen_b).item()) for _ in range(40)]
    assert draws_a == draws_b
    assert set(draws_a).issubset({2, 3})

    # Tiny top_p still retains the top-1 token without producing NaNs
    gen_c = torch.Generator(device="cpu").manual_seed(12)
    tiny_p_draws = [int(sample_next_token(logits, temperature=0.9, top_k=0, top_p=1e-5, vocab_limit=6, generator=gen_c).item()) for _ in range(10)]
    assert tiny_p_draws == [2] * 10


def test_cached_uncached_and_speculative_mtp_exact_greedy_parity(tmp_path: Path) -> None:
    workspace = WorkspacePaths.from_root(tmp_path)
    workspace.ensure_base_dirs()
    corpus_file = workspace.pretrain_datasets_dir / "gen_corpus.txt"
    corpus_file.write_text(
        ("Linear attention and Sparse MoE generate tokens through recurrent DeltaNet caches.\n" * 45),
        encoding="utf-8",
    )

    train_cfg = TrainConfig(
        stage="pretrain",
        preset="nano",
        slug="gen-mtp-test",
        dataset_path=corpus_file,
        batch_size=2,
        seq_len=32,
        max_steps=14,
        learning_rate=3e-3,
        seed=21,
        device="cpu",
        use_ngram_ple=True,
        use_mtp=True,
    )
    run_paths = run_training(train_cfg, workspace, quiet=True)
    loaded = load_run_snapshot(run_paths, device="cpu")

    base_gen = GenerationConfig(
        prompt="Linear attention and",
        run_selector=run_paths.run_id,
        max_new_tokens=16,
        temperature=0.0,
        device="cpu",
    )

    streamed_pieces: list[str] = []
    uncached_res = generate_from_loaded(loaded, base_gen, use_cache=False)
    cached_res = generate_from_loaded(loaded, base_gen, use_cache=True, on_token=streamed_pieces.append)
    spec_res = generate_from_loaded(loaded, replace(base_gen, speculative_mtp=True), use_cache=True)

    assert len(cached_res.generated_token_ids) > 0
    assert uncached_res.generated_token_ids == cached_res.generated_token_ids
    assert spec_res.generated_token_ids == cached_res.generated_token_ids
    assert "".join(streamed_pieces) == cached_res.generated_text
    assert spec_res.mtp_drafted_tokens > 0
    assert 0 <= spec_res.mtp_accepted_tokens <= spec_res.mtp_drafted_tokens


def test_prompt_modes_and_cli_entrypoint(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    workspace = WorkspacePaths.from_root(tmp_path)
    run_paths = run_training(
        TrainConfig(
            stage="pretrain",
            preset="nano",
            slug="cli-prompt",
            batch_size=2,
            seq_len=32,
            max_steps=4,
            device="cpu",
        ),
        workspace,
        quiet=True,
    )
    capsys.readouterr()

    rc = prompt_main(
        [
            "During pre-training",
            "--workspace",
            str(tmp_path),
            "--max-new-tokens",
            "12",
            "--temperature",
            "0.7",
            "--seed",
            "123",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert f"run={run_paths.run_id}" in captured.err
    assert "mode=raw" in captured.err
    assert captured.out.startswith("During pre-training")

    # Auto mode switches to ChatML formatting when snapshot metadata reports sft/dpo stage
    loaded = load_run_snapshot(run_paths, device="cpu")
    loaded.metadata["stage"] = "sft"
    chat_res = generate_from_loaded(
        loaded,
        GenerationConfig(prompt="Explain RoPE.", max_new_tokens=8, temperature=0.0, mode="auto", device="cpu"),
    )
    assert chat_res.mode_used == "chat"
    assert chat_res.formatted_prompt.startswith("<|im_start|>user\nExplain RoPE.<|im_end|>\n<|im_start|>assistant\n")
    assert not chat_res.rendered_output.startswith("Explain RoPE.")

    # Invalid CLI arguments fail with exit code 1 rather than an unhandled traceback
    bad_rc = prompt_main(["Hello", "--workspace", str(tmp_path), "--top-p", "1.5"])
    assert bad_rc == 1
    err_out = capsys.readouterr().err
    assert "top_p" in err_out
