"""Stateful autoregressive decoding across DeltaNet and KV caches (Phase 3)."""

from __future__ import annotations

from qwentorch.artifacts import WorkspacePaths
from qwentorch.config import GenerationConfig


def run_prompt(config: GenerationConfig, workspace: WorkspacePaths) -> str:
    """Load a saved snapshot from ./models/ and generate a completion."""
    raise NotImplementedError("Prompt inference pipeline is scheduled for Phase 3.")
