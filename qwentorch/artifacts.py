"""Workspace directory layout and YYYYMMDD_HHMMSS-<slug> run artifact management."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

_DEFAULT_WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
_SLUG_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_RUN_ID_RE = re.compile(r"^\d{8}_\d{6}-[a-z0-9][a-z0-9-]*$")


def sanitize_slug(slug: str) -> str:
    """Normalize an arbitrary run label into a lowercase kebab-case slug."""
    cleaned = _SLUG_NON_ALNUM_RE.sub("-", slug.strip().lower()).strip("-")
    if not cleaned:
        raise ValueError(f"Run slug {slug!r} contains no alphanumeric characters.")
    return cleaned


def format_run_id(slug: str, timestamp: datetime | None = None) -> str:
    """Format a run directory identifier as YYYYMMDD_HHMMSS-<slug>."""
    effective_time = datetime.now() if timestamp is None else timestamp
    return f"{effective_time.strftime('%Y%m%d_%H%M%S')}-{sanitize_slug(slug)}"


@dataclass(frozen=True, slots=True)
class RunPaths:
    """Paired snapshot and diagnostic artifact paths for a single training run."""

    run_id: str
    model_dir: Path
    results_dir: Path

    @property
    def config_path(self) -> Path:
        return self.model_dir / "config.json"

    @property
    def checkpoint_path(self) -> Path:
        return self.model_dir / "model.pt"

    @property
    def tokenizer_path(self) -> Path:
        return self.model_dir / "tokenizer.json"

    @property
    def metadata_path(self) -> Path:
        return self.model_dir / "run_meta.json"

    @property
    def metrics_path(self) -> Path:
        return self.results_dir / "metrics.jsonl"

    @property
    def summary_path(self) -> Path:
        return self.results_dir / "summary.json"


@dataclass(frozen=True, slots=True)
class WorkspacePaths:
    """Top-level workspace directories for datasets, model snapshots, and run results."""

    root: Path = _DEFAULT_WORKSPACE_ROOT

    @classmethod
    def from_root(cls, root: Path | str | None = None) -> WorkspacePaths:
        resolved = _DEFAULT_WORKSPACE_ROOT if root is None else Path(root).expanduser().resolve()
        return cls(root=resolved)

    @property
    def datasets_dir(self) -> Path:
        return self.root / "datasets"

    @property
    def pretrain_datasets_dir(self) -> Path:
        return self.datasets_dir / "pretrain"

    @property
    def posttrain_datasets_dir(self) -> Path:
        return self.datasets_dir / "posttrain"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def results_dir(self) -> Path:
        return self.root / "results"

    def ensure_base_dirs(self) -> None:
        for directory in (
            self.pretrain_datasets_dir,
            self.posttrain_datasets_dir,
            self.models_dir,
            self.results_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def run_paths_for(self, run_id: str) -> RunPaths:
        if not _RUN_ID_RE.match(run_id):
            raise ValueError(f"Run identifier {run_id!r} does not match YYYYMMDD_HHMMSS-<slug>.")
        return RunPaths(
            run_id=run_id,
            model_dir=self.models_dir / run_id,
            results_dir=self.results_dir / run_id,
        )

    def create_run(self, slug: str, timestamp: datetime | None = None) -> RunPaths:
        """Create paired models/<run_id> and results/<run_id> directories without overwriting."""
        self.ensure_base_dirs()
        run_id = format_run_id(slug, timestamp=timestamp)
        paths = self.run_paths_for(run_id)
        if paths.model_dir.exists() or paths.results_dir.exists():
            raise FileExistsError(f"Run artifact directory already exists for {run_id!r}.")
        paths.model_dir.mkdir(parents=True, exist_ok=False)
        paths.results_dir.mkdir(parents=True, exist_ok=False)
        return paths

    def list_runs(self) -> list[RunPaths]:
        """Return all valid snapshot runs sorted chronologically by YYYYMMDD_HHMMSS prefix."""
        if not self.models_dir.is_dir():
            return []
        discovered = [entry.name for entry in self.models_dir.iterdir() if entry.is_dir() and _RUN_ID_RE.match(entry.name)]
        discovered.sort()
        return [self.run_paths_for(run_id) for run_id in discovered]

    def resolve_run(self, selector: str = "latest") -> RunPaths:
        """Resolve 'latest' or an explicit YYYYMMDD_HHMMSS-<slug> run identifier."""
        cleaned = selector.strip()
        if cleaned == "latest":
            runs = self.list_runs()
            if not runs:
                raise FileNotFoundError(f"No saved model runs found under {self.models_dir}.")
            return runs[-1]

        paths = self.run_paths_for(cleaned)
        if not paths.model_dir.is_dir():
            raise FileNotFoundError(f"Model snapshot directory does not exist: {paths.model_dir}")
        return paths
