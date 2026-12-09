"""Standalone BPE tokenizer training, serialization, and chat formatting (Phase 2)."""

from __future__ import annotations

from pathlib import Path


class Qwen4Tokenizer:
    """BPE tokenizer wrapper backed by HuggingFace `tokenizers` (implemented in Phase 2)."""

    @classmethod
    def load(cls, path: Path) -> Qwen4Tokenizer:
        raise NotImplementedError("Qwen4Tokenizer is scheduled for Phase 2.")
