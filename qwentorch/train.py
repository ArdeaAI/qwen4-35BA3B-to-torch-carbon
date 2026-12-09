"""Pre-training, SFT, and DPO training loops with snapshot and chart output (Phases 2 and 4)."""

from __future__ import annotations

from qwentorch.artifacts import RunPaths, WorkspacePaths
from qwentorch.config import TrainConfig


def run_training(config: TrainConfig, workspace: WorkspacePaths) -> RunPaths:
    """Execute a pre-training or post-training run and persist snapshots + figures."""
    raise NotImplementedError(f"Training pipeline (stage={config.stage!r}) is scheduled for Phase 2 (pretrain) and Phase 4 (posttrain).")
