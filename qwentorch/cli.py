"""Command-line entrypoints for `uv run train`, `uv run prompt`, and `uv run app`."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from qwentorch.artifacts import WorkspacePaths
from qwentorch.config import DELTA_ADDRESSING_MODES, GenerationConfig, PresetName, PromptMode, TrainConfig, TrainStage
from qwentorch.generate import run_prompt_detailed
from qwentorch.train import run_training
from qwentorch.tui import run_tui

_PRESET_CHOICES: tuple[PresetName, ...] = ("nano", "small", "qwen4_35b_a3b")
_STAGE_CHOICES: tuple[TrainStage, ...] = ("pretrain", "sft", "dpo")
_PROMPT_MODE_CHOICES: tuple[PromptMode, ...] = ("auto", "raw", "chat")


_STAGE_DEFAULT_LR: dict[TrainStage, float] = {
    "pretrain": 3e-4,
    "sft": 2e-4,
    "dpo": 1e-4,
}


def build_train_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="train",
        description="Run Qwen4 PyTorch pre-training or post-training and record snapshots + matplotlib charts.",
    )
    parser.add_argument("--stage", choices=_STAGE_CHOICES, default="pretrain", help="Training phase to run.")
    parser.add_argument("--preset", choices=_PRESET_CHOICES, default="nano", help="Model scale preset.")
    parser.add_argument("--slug", default=None, help="Run label suffix for YYYYMMDD_HHMMSS-<slug>.")
    parser.add_argument("--dataset", type=Path, default=None, help="Optional explicit dataset file path.")
    parser.add_argument("--base-run", default=None, help="Base snapshot selector ('latest' or run_id) for post-training.")
    parser.add_argument("--batch-size", type=int, default=8, help="Micro-batch size.")
    parser.add_argument("--seq-len", type=int, default=128, help="Context sequence length.")
    parser.add_argument("--max-steps", type=int, default=200, help="Number of optimizer steps.")
    parser.add_argument("--lr", type=float, default=None, help="Peak learning rate (defaults by stage: 3e-4 pretrain, 2e-4 sft, 1e-4 dpo).")
    parser.add_argument("--dpo-beta", type=float, default=0.1, help="Implicit reward KL temperature beta for DPO.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", default=None, help="Execution device override (mps, cuda, cpu).")
    parser.add_argument("--use-vision", action="store_true", help="Enable Qwen4 Vision Transformer tower.")
    parser.add_argument("--use-qsa", action="store_true", help="Enable Qwen Sparse Attention block indexer.")
    parser.add_argument("--use-ngram-ple", action="store_true", help="Enable Per-Layer N-gram Embeddings.")
    parser.add_argument("--use-mtp", action="store_true", help="Enable Multi-Token Prediction head.")
    parser.add_argument(
        "--delta-addressing",
        choices=DELTA_ADDRESSING_MODES,
        default="standard",
        help="GatedDeltaNet recurrent write addressing mode (default: standard; opt-in: koda, centered_qk, koda_sham).",
    )
    parser.add_argument("--koda-gamma", type=float, default=1.0, help="KODA nullspace deflection strength in [0, 1].")
    parser.add_argument("--koda-ridge", type=float, default=0.25, help="KODA scale-invariant Tikhonov ridge damping (> 0).")
    parser.add_argument("--workspace", type=Path, default=None, help="Workspace root override.")
    return parser


def build_prompt_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prompt",
        description="Generate completions from a saved Qwen4 PyTorch snapshot in ./models/.",
    )
    parser.add_argument("prompt", help="Input prompt text.")
    parser.add_argument("--run", default="latest", help="Run identifier ('latest' or YYYYMMDD_HHMMSS-<slug>).")
    parser.add_argument("--max-new-tokens", type=int, default=128, help="Maximum tokens to generate.")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature (0 for greedy).")
    parser.add_argument("--top-k", type=int, default=40, help="Top-k sampling cutoff (0 to disable).")
    parser.add_argument("--top-p", type=float, default=0.95, help="Nucleus top-p sampling cutoff in (0, 1].")
    parser.add_argument("--mode", choices=_PROMPT_MODE_CHOICES, default="auto", help="Prompt formatting mode (auto, raw, chat).")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed for reproducible sampling.")
    parser.add_argument("--speculative-mtp", action="store_true", help="Use MTP head for greedy speculative drafting when available.")
    parser.add_argument("--device", default=None, help="Execution device override (mps, cuda, cpu).")
    parser.add_argument("--workspace", type=Path, default=None, help="Workspace root override.")
    return parser


def build_app_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="app",
        description="Launch the keyboard-driven Ratatui TUI for datasets, runs, and prompting.",
    )
    parser.add_argument("--inline-height", type=int, default=22, help="Inline primary-buffer viewport height in rows (preserves scrollback).")
    parser.add_argument("--fullscreen", action="store_true", help="Use fullscreen viewport instead of inline primary buffer.")
    parser.add_argument("--workspace", type=Path, default=None, help="Workspace root override.")
    return parser


def train_main(argv: Sequence[str] | None = None) -> int:
    args = build_train_parser().parse_args(argv)
    default_slug = f"{args.stage}-{args.preset}"
    effective_lr = _STAGE_DEFAULT_LR[args.stage] if args.lr is None else args.lr
    try:
        config = TrainConfig(
            stage=args.stage,
            preset=args.preset,
            slug=default_slug if args.slug is None else args.slug,
            dataset_path=args.dataset,
            base_run=args.base_run,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            max_steps=args.max_steps,
            learning_rate=effective_lr,
            dpo_beta=args.dpo_beta,
            seed=args.seed,
            device=args.device,
            use_vision=args.use_vision,
            use_qsa=args.use_qsa,
            use_ngram_ple=args.use_ngram_ple,
            use_mtp=args.use_mtp,
            delta_addressing=args.delta_addressing,
            koda_gamma=args.koda_gamma,
            koda_ridge=args.koda_ridge,
        )
        workspace = WorkspacePaths.from_root(args.workspace)
        workspace.ensure_base_dirs()
        run_training(config, workspace)
    except NotImplementedError as exc:
        print(f"train: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, ValueError) as exc:
        print(f"train: {exc}", file=sys.stderr)
        return 1
    return 0


def prompt_main(argv: Sequence[str] | None = None) -> int:
    args = build_prompt_parser().parse_args(argv)
    try:
        config = GenerationConfig(
            prompt=args.prompt,
            run_selector=args.run,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            mode=args.mode,
            seed=args.seed,
            speculative_mtp=args.speculative_mtp,
            device=args.device,
        )
        workspace = WorkspacePaths.from_root(args.workspace)
        result = run_prompt_detailed(config, workspace)
    except NotImplementedError as exc:
        print(f"prompt: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, ValueError) as exc:
        print(f"prompt: {exc}", file=sys.stderr)
        return 1

    mtp_note = ""
    if result.mtp_drafted_tokens > 0:
        mtp_note = f" mtp={result.mtp_accepted_tokens}/{result.mtp_drafted_tokens}"
    print(
        f"[prompt] run={result.run_id} stage={result.stage} mode={result.mode_used} "
        f"device={result.device} ({len(result.generated_token_ids)} tok, {result.tokens_per_sec:,.0f} tok/s{mtp_note})",
        file=sys.stderr,
    )
    print(result.rendered_output)
    return 0


def app_main(argv: Sequence[str] | None = None) -> int:
    args = build_app_parser().parse_args(argv)
    inline_height = None if args.fullscreen else args.inline_height
    workspace = WorkspacePaths.from_root(args.workspace)
    workspace.ensure_base_dirs()
    try:
        run_tui(workspace, inline_height=inline_height)
    except NotImplementedError as exc:
        print(f"app: {exc}", file=sys.stderr)
        return 2
    except (RuntimeError, ValueError) as exc:
        print(f"app: {exc}", file=sys.stderr)
        return 1
    return 0
