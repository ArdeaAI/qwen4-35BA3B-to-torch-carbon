"""Dataset organization under ./datasets/ for pre-training and post-training (Phases 2 and 4)."""

from __future__ import annotations

from pathlib import Path

from qwentorch.artifacts import WorkspacePaths


def ensure_default_pretrain_corpus(workspace: WorkspacePaths) -> Path:
    """Ensure a starter pre-training corpus exists under ./datasets/pretrain/ (Phase 2)."""
    raise NotImplementedError("Pre-training dataset provisioning is scheduled for Phase 2.")
