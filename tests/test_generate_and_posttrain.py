"""Phase 3 and Phase 4 tests for stateful generation, MTP drafting, SFT ChatML masking, and DPO alignment."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from qwentorch import (
    GenerationConfig,
    Qwen4Tokenizer,
    TrainConfig,
    WorkspacePaths,
    generate_from_loaded,
    load_run_snapshot,
    run_prompt_detailed,
    sample_next_token,
)
from qwentorch.cli import prompt_main, train_main
from qwentorch.data import (
    DPOPreferenceDataset,
    SFTChatDataset,
    encode_chat_supervised,
    ensure_default_dpo_dataset,
    ensure_default_pretrain_corpus,
    ensure_default_sft_dataset,
)
from qwentorch.train import run_training

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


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


def test_encode_chat_supervised_masks_prompts_and_headers(tmp_path: Path) -> None:
    workspace = WorkspacePaths.from_root(tmp_path)
    corpus = ensure_default_pretrain_corpus(workspace)
    tokenizer = Qwen4Tokenizer.train_from_files([corpus], vocab_size=512)

    turns = [
        ("system", "Answer concisely."),
        ("user", "What is DeltaNet?"),
        ("assistant", "Linear recurrent memory."),
        ("user", "What is MoE?"),
        ("assistant", "Top-k sparse experts."),
    ]
    input_ids, labels = encode_chat_supervised(turns, tokenizer, max_seq_len=256)
    assert len(input_ids) == len(labels)

    supervised_ids = [tok for tok, lbl in zip(input_ids, labels, strict=True) if lbl != -100]
    assert supervised_ids.count(tokenizer.im_end_token_id) == 2
    assert tokenizer.im_start_token_id not in supervised_ids

    supervised_text = tokenizer.decode(supervised_ids, skip_special_tokens=True)
    assert "Linear recurrent memory." in supervised_text
    assert "Top-k sparse experts." in supervised_text
    assert "Answer concisely." not in supervised_text
    assert "What is DeltaNet?" not in supervised_text
    assert "What is MoE?" not in supervised_text

    with pytest.raises(ValueError, match="assistant turn"):
        encode_chat_supervised([("user", "Only a prompt")], tokenizer, max_seq_len=64)


def test_default_posttrain_datasets_and_missing_base_guards(tmp_path: Path) -> None:
    workspace = WorkspacePaths.from_root(tmp_path)
    assert train_main(["--workspace", str(tmp_path), "--stage", "sft"]) == 1
    assert train_main(["--workspace", str(tmp_path), "--stage", "dpo"]) == 1
    assert workspace.list_runs() == []

    corpus = ensure_default_pretrain_corpus(workspace)
    tokenizer = Qwen4Tokenizer.train_from_files([corpus], vocab_size=512)

    sft_path = ensure_default_sft_dataset(workspace)
    dpo_path = ensure_default_dpo_dataset(workspace)
    sft_ds = SFTChatDataset(sft_path, tokenizer, seq_len=128)
    dpo_ds = DPOPreferenceDataset(dpo_path, tokenizer, seq_len=128)
    assert len(sft_ds) >= 10
    assert len(dpo_ds) >= 6


def test_full_pretrain_sft_dpo_pipeline_lineage_charts_and_alignment(tmp_path: Path) -> None:
    workspace = WorkspacePaths.from_root(tmp_path)
    workspace.ensure_base_dirs()

    pretrain_file = workspace.pretrain_datasets_dir / "domain.txt"
    pretrain_file.write_text(
        ("DeltaNet uses recurrent alpha decay and beta updates. Sparse MoE routes top-k experts.\n" * 40),
        encoding="utf-8",
    )

    pretrain_run = run_training(
        TrainConfig(
            stage="pretrain",
            preset="nano",
            slug="stage1-base",
            dataset_path=pretrain_file,
            batch_size=2,
            seq_len=32,
            max_steps=8,
            learning_rate=3e-3,
            device="cpu",
            use_mtp=True,
        ),
        workspace,
        quiet=True,
    )

    sft_file = workspace.posttrain_datasets_dir / "mini_sft.jsonl"
    sft_rows = [
        {"prompt": "Define DeltaNet.", "response": "Recurrent alpha decay."},
        {"prompt": "Define MoE.", "response": "Top-k sparse experts."},
    ] * 4
    sft_file.write_text("\n".join(json.dumps(r) for r in sft_rows) + "\n", encoding="utf-8")

    sft_run = run_training(
        TrainConfig(
            stage="sft",
            slug="stage2-sft",
            dataset_path=sft_file,
            batch_size=2,
            seq_len=64,
            max_steps=18,
            learning_rate=3e-3,
            device="cpu",
        ),
        workspace,
        quiet=True,
    )
    sft_meta = json.loads(sft_run.metadata_path.read_text(encoding="utf-8"))
    assert sft_meta["stage"] == "sft"
    assert sft_meta["parent_run_id"] == pretrain_run.run_id
    assert sft_meta["final_ce_loss"] < sft_meta["initial_ce_loss"] - 1.5
    assert sft_run.training_curves_path.read_bytes()[:8] == _PNG_SIGNATURE
    assert sft_run.expert_routing_path.read_bytes()[:8] == _PNG_SIGNATURE

    dpo_file = workspace.posttrain_datasets_dir / "mini_dpo.jsonl"
    dpo_rows = [
        {
            "prompt": "Define DeltaNet.",
            "chosen": "Recurrent alpha decay.",
            "rejected": "Chapter 1 rambling dense quadratic textbook notes.",
        },
        {
            "prompt": "Define MoE.",
            "chosen": "Top-k sparse experts.",
            "rejected": "All experts run densely with static weights.",
        },
    ] * 4
    dpo_file.write_text("\n".join(json.dumps(r) for r in dpo_rows) + "\n", encoding="utf-8")

    dpo_run = run_training(
        TrainConfig(
            stage="dpo",
            slug="stage3-dpo",
            dataset_path=dpo_file,
            batch_size=2,
            seq_len=64,
            max_steps=16,
            learning_rate=1e-3,
            dpo_beta=0.2,
            device="cpu",
        ),
        workspace,
        quiet=True,
    )

    dpo_meta = json.loads(dpo_run.metadata_path.read_text(encoding="utf-8"))
    assert dpo_meta["stage"] == "dpo"
    assert dpo_meta["parent_run_id"] == sft_run.run_id

    dpo_records = [json.loads(line) for line in dpo_run.metrics_path.read_text(encoding="utf-8").splitlines()]
    assert len(dpo_records) == 16
    # Step 1 policy == ref_model -> margin == 0 and DPO loss == ln(2)
    assert dpo_records[0]["ce_loss"] == pytest.approx(math.log(2.0), abs=1e-4)
    assert dpo_records[0]["dpo_reward_margin"] == pytest.approx(0.0, abs=1e-5)
    assert dpo_records[-1]["ce_loss"] < 0.30
    assert dpo_records[-1]["dpo_reward_margin"] > 0.5
    assert dpo_records[-1]["dpo_reward_accuracy"] == pytest.approx(1.0)

    for chart in (dpo_run.training_curves_path, dpo_run.expert_routing_path, dpo_run.dpo_alignment_path):
        assert chart.is_file()
        assert chart.read_bytes()[:8] == _PNG_SIGNATURE

    # Prompting 'latest' automatically selects the DPO snapshot in ChatML mode and answers concisely
    aligned = run_prompt_detailed(
        GenerationConfig(prompt="Define DeltaNet.", max_new_tokens=16, temperature=0.0, device="cpu"),
        workspace,
    )
    assert aligned.run_id == dpo_run.run_id
    assert aligned.stage == "dpo"
    assert aligned.mode_used == "chat"
    assert "Recurrent alpha decay" in aligned.rendered_output


def test_exact_37_optimizer_updates_across_multi_epoch_and_partial_epoch_for_all_stages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = WorkspacePaths.from_root(tmp_path)
    workspace.ensure_base_dirs()

    # Tiny pretrain text yielding < 37 batches per epoch and non-divisible batch count per epoch
    pretrain_file = workspace.pretrain_datasets_dir / "tiny_37.txt"
    pretrain_file.write_text(
        ("Qwen4 Gated DeltaNet and Sparse MoE perform exact step-counted updates.\n" * 6),
        encoding="utf-8",
    )

    # 3 SFT examples with batch_size=2 -> 2 batches/epoch; 37 steps = 18 epochs + 1 partial-epoch batch
    sft_file = workspace.posttrain_datasets_dir / "tiny_37_sft.jsonl"
    sft_rows = [
        {"prompt": "Q1?", "response": "DeltaNet state."},
        {"prompt": "Q2?", "response": "Sparse MoE router."},
        {"prompt": "Q3?", "response": "Partial RoPE angles."},
    ]
    sft_file.write_text("\n".join(json.dumps(r) for r in sft_rows) + "\n", encoding="utf-8")

    # 5 DPO pairs with batch_size=2 -> 3 batches/epoch; 37 steps = 12 epochs + 1 partial-epoch batch
    dpo_file = workspace.posttrain_datasets_dir / "tiny_37_dpo.jsonl"
    dpo_rows = [{"prompt": f"Prompt {idx}?", "chosen": "Concise answer.", "rejected": "Unaligned rambling notes."} for idx in range(5)]
    dpo_file.write_text("\n".join(json.dumps(r) for r in dpo_rows) + "\n", encoding="utf-8")

    orig_adamw_step = torch.optim.AdamW.step
    step_call_counts: list[int] = []

    for stage, dataset_file in (
        ("pretrain", pretrain_file),
        ("sft", sft_file),
        ("dpo", dpo_file),
    ):
        calls = 0

        def _counted_step(self: torch.optim.AdamW, closure: object = None) -> object:
            nonlocal calls
            calls += 1
            if closure is None:
                return orig_adamw_step(self)
            return orig_adamw_step(self, closure)  # type: ignore[arg-type]

        monkeypatch.setattr(torch.optim.AdamW, "step", _counted_step)
        capsys.readouterr()

        rc = train_main(
            [
                "--workspace",
                str(tmp_path),
                "--stage",
                stage,
                "--preset",
                "nano",
                "--slug",
                f"{stage}-37",
                "--dataset",
                str(dataset_file),
                "--batch-size",
                "2",
                "--seq-len",
                "24",
                "--max-steps",
                "37",
                "--device",
                "cpu",
            ]
        )
        assert rc == 0
        assert calls == 37
        step_call_counts.append(calls)

        out = capsys.readouterr().out
        out_lines = [line for line in out.splitlines() if line.strip()]
        assert "steps=37" in out_lines[0]
        assert any("step   37/37" in line for line in out_lines)
        assert any("snapshot saved (37/37 steps)" in line for line in out_lines)

        latest = workspace.resolve_run("latest")
        assert latest.run_id.endswith(f"-{stage}-37")
        meta = json.loads(latest.metadata_path.read_text(encoding="utf-8"))
        summary = json.loads(latest.summary_path.read_text(encoding="utf-8"))
        metrics = [json.loads(line) for line in latest.metrics_path.read_text(encoding="utf-8").splitlines()]

        assert meta["completed_steps"] == 37
        assert meta["train_config"]["max_steps"] == 37
        assert summary["completed_steps"] == 37
        assert len(metrics) == 37
        assert [m["step"] for m in metrics] == list(range(1, 38))

        loaded = load_run_snapshot(latest, device="cpu")
        assert loaded.metadata["completed_steps"] == 37

    assert step_call_counts == [37, 37, 37]
