"""Workspace directory layout, YYYYMMDD_HHMMSS-<slug> run snapshots, and matplotlib diagnostics."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from qwentorch.config import Qwen4Config, TrainConfig
from qwentorch.model import Qwen4ForCausalLM
from qwentorch.tokenizer import Qwen4Tokenizer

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

    @property
    def training_curves_path(self) -> Path:
        return self.results_dir / "training_curves.png"

    @property
    def expert_routing_path(self) -> Path:
        return self.results_dir / "expert_routing.png"

    @property
    def dpo_alignment_path(self) -> Path:
        return self.results_dir / "dpo_alignment.png"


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


@dataclass(frozen=True, slots=True)
class StepMetrics:
    """Per-step optimization telemetry written to metrics.jsonl and plotted by matplotlib."""

    step: int
    total_loss: float
    ce_loss: float
    perplexity: float
    router_aux_loss: float
    mtp_loss: float | None
    learning_rate: float
    grad_norm: float
    tokens_per_sec: float
    elapsed_sec: float
    dpo_chosen_reward: float | None = None
    dpo_rejected_reward: float | None = None
    dpo_reward_margin: float | None = None
    dpo_reward_accuracy: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class LoadedSnapshot:
    """Restored model checkpoint, configuration, tokenizer, and run metadata."""

    run_paths: RunPaths
    model_config: Qwen4Config
    tokenizer: Qwen4Tokenizer
    model: Qwen4ForCausalLM
    metadata: dict[str, Any]


def append_step_metric(metrics_path: Path, metric: StepMetrics) -> None:
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(metric.to_dict()) + "\n")


def _serialize_train_config(train_config: TrainConfig) -> dict[str, Any]:
    payload = asdict(train_config)
    if payload["dataset_path"] is not None:
        payload["dataset_path"] = str(payload["dataset_path"])
    return payload


def save_run_snapshot(
    run_paths: RunPaths,
    *,
    model: Qwen4ForCausalLM,
    model_config: Qwen4Config,
    tokenizer: Qwen4Tokenizer,
    train_config: TrainConfig,
    device: torch.device,
    corpus_files: Sequence[Path],
    total_corpus_tokens: int,
    metrics: Sequence[StepMetrics],
    parent_run_id: str | None = None,
) -> dict[str, Any]:
    """Persist config.json, tokenizer.json, weights-only model.pt, and run_meta.json."""
    run_paths.model_dir.mkdir(parents=True, exist_ok=True)
    run_paths.config_path.write_text(json.dumps(model_config.to_dict(), indent=2) + "\n", encoding="utf-8")
    tokenizer.save(run_paths.tokenizer_path)

    cpu_state_dict = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    torch.save(cpu_state_dict, run_paths.checkpoint_path)

    final_metric = metrics[-1] if metrics else None
    metadata: dict[str, Any] = {
        "run_id": run_paths.run_id,
        "parent_run_id": parent_run_id,
        "stage": train_config.stage,
        "preset": train_config.preset,
        "device": str(device),
        "train_config": _serialize_train_config(train_config),
        "parameter_summary": model.parameter_summary(),
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "corpus_files": [str(path) for path in corpus_files],
        "total_corpus_tokens": total_corpus_tokens,
        "completed_steps": len(metrics),
        "initial_ce_loss": None if not metrics else metrics[0].ce_loss,
        "final_ce_loss": None if final_metric is None else final_metric.ce_loss,
        "final_perplexity": None if final_metric is None else final_metric.perplexity,
        "final_dpo_margin": None if final_metric is None else final_metric.dpo_reward_margin,
        "final_dpo_accuracy": None if final_metric is None else final_metric.dpo_reward_accuracy,
        "elapsed_sec": 0.0 if final_metric is None else final_metric.elapsed_sec,
    }
    run_paths.metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def load_run_snapshot(run_paths: RunPaths, *, device: torch.device | str = "cpu") -> LoadedSnapshot:
    """Restore a saved snapshot from ./models/<run_id>/ using safe weights_only=True loading."""
    for required in (run_paths.config_path, run_paths.tokenizer_path, run_paths.checkpoint_path):
        if not required.is_file():
            raise FileNotFoundError(f"Snapshot is missing required file: {required}")

    model_config = Qwen4Config.from_dict(json.loads(run_paths.config_path.read_text(encoding="utf-8")))
    tokenizer = Qwen4Tokenizer.load(run_paths.tokenizer_path)
    target_device = torch.device(device) if isinstance(device, str) else device

    model = Qwen4ForCausalLM(model_config)
    state_dict = torch.load(run_paths.checkpoint_path, map_location="cpu", weights_only=True)
    if model_config.tie_word_embeddings and "lm_head.weight" not in state_dict and "embed_tokens.weight" in state_dict:
        state_dict["lm_head.weight"] = state_dict["embed_tokens.weight"]
    model.load_state_dict(state_dict, strict=True)
    model.to(target_device)
    model.eval()

    metadata: dict[str, Any] = {}
    if run_paths.metadata_path.is_file():
        metadata = json.loads(run_paths.metadata_path.read_text(encoding="utf-8"))

    return LoadedSnapshot(
        run_paths=run_paths,
        model_config=model_config,
        tokenizer=tokenizer,
        model=model,
        metadata=metadata,
    )


def _ema_smooth(values: Sequence[float], alpha: float = 0.2) -> list[float]:
    if not values:
        return []
    smoothed: list[float] = [values[0]]
    for val in values[1:]:
        smoothed.append(alpha * val + (1.0 - alpha) * smoothed[-1])
    return smoothed


def _save_figure(fig: Figure, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas = FigureCanvasAgg(fig)
    canvas.print_png(str(output_path))


def render_training_charts(
    run_paths: RunPaths,
    *,
    metrics: Sequence[StepMetrics],
    cumulative_expert_counts: torch.Tensor,
    model_config: Qwen4Config,
    stage: str = "pretrain",
) -> dict[str, Path]:
    """Render headless PNG diagnostic plots into ./results/<run_id>/."""
    if not metrics:
        raise ValueError("Cannot render training charts with empty metrics.")

    steps = [m.step for m in metrics]
    ce_losses = [m.ce_loss for m in metrics]
    total_losses = [m.total_loss for m in metrics]
    perplexities = [min(m.perplexity, 1e5) for m in metrics]
    lrs = [m.learning_rate for m in metrics]
    grad_norms = [m.grad_norm for m in metrics]
    aux_losses = [m.router_aux_loss for m in metrics]
    throughputs = [m.tokens_per_sec for m in metrics]
    mtp_losses = [m.mtp_loss for m in metrics if m.mtp_loss is not None]
    dpo_margins = [m.dpo_reward_margin for m in metrics if m.dpo_reward_margin is not None]

    is_dpo = stage == "dpo" and len(dpo_margins) == len(steps)
    primary_label = "DPO Loss" if is_dpo else ("SFT Assistant CE" if stage == "sft" else "CE Loss")

    fig_curves = Figure(figsize=(12, 8), dpi=160, layout="constrained")
    fig_curves.suptitle(f"Qwen4 {stage.upper()} Diagnostics ({run_paths.run_id})", fontsize=13, fontweight="bold")
    axes = fig_curves.subplots(2, 2)

    ax_loss = axes[0, 0]
    ax_loss.plot(steps, ce_losses, color="#9ecae1", linewidth=1.0, alpha=0.65, label=f"{primary_label} (raw)")
    ax_loss.plot(steps, _ema_smooth(ce_losses), color="#08519c", linewidth=2.0, label=f"{primary_label} (EMA)")
    ax_loss.plot(steps, _ema_smooth(total_losses), color="#d95f02", linewidth=1.4, linestyle="--", label="Total Loss (EMA)")
    ax_loss.set_title(f"{stage.upper()} Objective Loss")
    ax_loss.set_xlabel("Step")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(fontsize=8)

    ax_second = axes[0, 1]
    if is_dpo:
        ax_second.plot(steps, dpo_margins, color="#9ecae1", linewidth=1.0, alpha=0.65, label="Margin (raw)")
        ax_second.plot(steps, _ema_smooth(dpo_margins), color="#238b45", linewidth=2.0, label="Margin (EMA)")
        ax_second.axhline(0.0, color="#636363", linestyle=":", linewidth=1.2)
        ax_second.set_title("DPO Implicit Reward Margin (chosen - rejected)")
        ax_second.set_xlabel("Step")
        ax_second.set_ylabel("Margin")
        ax_second.legend(fontsize=8)
    else:
        ax_second.plot(steps, perplexities, color="#41ab5d", linewidth=1.8)
        ax_second.set_title("Perplexity (exp(CE))")
        ax_second.set_xlabel("Step")
        ax_second.set_ylabel("Perplexity")
        if max(perplexities) / max(min(perplexities), 1e-6) > 10.0:
            ax_second.set_yscale("log")
    ax_second.grid(True, alpha=0.3)

    ax_lr = axes[1, 0]
    ax_lr.plot(steps, lrs, color="#756bb1", linewidth=1.8, label="Learning Rate")
    ax_lr.set_title("LR Schedule & Gradient L2 Norm")
    ax_lr.set_xlabel("Step")
    ax_lr.set_ylabel("Learning Rate", color="#756bb1")
    ax_lr.grid(True, alpha=0.3)
    ax_grad = ax_lr.twinx()
    ax_grad.plot(steps, _ema_smooth(grad_norms), color="#cb181d", linewidth=1.3, alpha=0.8, label="Grad Norm (EMA)")
    ax_grad.set_ylabel("Grad Norm", color="#cb181d")

    ax_aux = axes[1, 1]
    ax_aux.plot(steps, _ema_smooth(aux_losses), color="#2b8cbe", linewidth=1.8, label="MoE Router Aux Loss")
    if len(mtp_losses) == len(steps):
        ax_aux.plot(steps, _ema_smooth(mtp_losses), color="#e7298a", linewidth=1.5, label="MTP Lookahead Loss")
    ax_aux.set_title(f"Router Aux Loss (avg {sum(throughputs) / len(throughputs):.0f} tok/s)")
    ax_aux.set_xlabel("Step")
    ax_aux.set_ylabel("Aux Loss")
    ax_aux.grid(True, alpha=0.3)
    ax_aux.legend(fontsize=8)

    _save_figure(fig_curves, run_paths.training_curves_path)

    counts_np = cumulative_expert_counts.detach().cpu().to(torch.float64).numpy()
    row_totals = np.maximum(counts_np.sum(axis=1, keepdims=True), 1.0)
    layer_share_pct = (counts_np / row_totals) * 100.0
    num_layers, num_experts = layer_share_pct.shape
    ideal_pct = 100.0 / float(num_experts)

    fig_moe = Figure(figsize=(12, 5.5), dpi=160, layout="constrained")
    fig_moe.suptitle(f"Sparse MoE Expert Utilization ({run_paths.run_id})", fontsize=13, fontweight="bold")
    ax_heat, ax_bar = fig_moe.subplots(1, 2)

    im = ax_heat.imshow(layer_share_pct, aspect="auto", cmap="viridis", vmin=0.0)
    fig_moe.colorbar(im, ax=ax_heat, label="Dispatch Share (%)")
    ax_heat.set_title("Per-Layer Expert Dispatch Share (%)")
    ax_heat.set_xlabel("Expert ID")
    ax_heat.set_ylabel("Decoder Layer")

    y_stride = max(1, math.ceil(num_layers / 16))
    y_ticks = list(range(0, num_layers, y_stride))
    y_labels = [f"L{idx} ({'Full' if model_config.layer_type(idx) == 'full_attention' else 'Delta'})" for idx in y_ticks]
    ax_heat.set_yticks(y_ticks, labels=y_labels, fontsize=8)
    x_stride = max(1, math.ceil(num_experts / 16))
    x_ticks = list(range(0, num_experts, x_stride))
    ax_heat.set_xticks(x_ticks, labels=[str(idx) for idx in x_ticks], fontsize=8)

    global_share_pct = (counts_np.sum(axis=0) / max(float(counts_np.sum()), 1.0)) * 100.0
    ax_bar.bar(np.arange(num_experts), global_share_pct, color="#3182bd", alpha=0.85)
    ax_bar.axhline(ideal_pct, color="#de2d26", linestyle="--", linewidth=1.5, label=f"Uniform ({ideal_pct:.1f}%)")
    ax_bar.set_title("Aggregate Expert Load Distribution")
    ax_bar.set_xlabel("Expert ID")
    ax_bar.set_ylabel("Share of Dispatches (%)")
    ax_bar.set_xticks(x_ticks, labels=[str(idx) for idx in x_ticks], fontsize=8)
    ax_bar.grid(True, axis="y", alpha=0.3)
    ax_bar.legend(fontsize=8)

    _save_figure(fig_moe, run_paths.expert_routing_path)

    rendered_charts: dict[str, Path] = {
        "training_curves": run_paths.training_curves_path,
        "expert_routing": run_paths.expert_routing_path,
    }

    if is_dpo:
        chosen_rewards = [m.dpo_chosen_reward if m.dpo_chosen_reward is not None else 0.0 for m in metrics]
        rejected_rewards = [m.dpo_rejected_reward if m.dpo_rejected_reward is not None else 0.0 for m in metrics]
        win_rates = [(m.dpo_reward_accuracy if m.dpo_reward_accuracy is not None else 0.0) * 100.0 for m in metrics]

        fig_dpo = Figure(figsize=(12, 5), dpi=160, layout="constrained")
        fig_dpo.suptitle(f"Direct Preference Optimization Alignment ({run_paths.run_id})", fontsize=13, fontweight="bold")
        ax_rew, ax_acc = fig_dpo.subplots(1, 2)

        ax_rew.plot(steps, _ema_smooth(chosen_rewards), color="#238b45", linewidth=2.0, label="Chosen Reward r_w (EMA)")
        ax_rew.plot(steps, _ema_smooth(rejected_rewards), color="#cb181d", linewidth=2.0, label="Rejected Reward r_l (EMA)")
        ax_rew.plot(steps, _ema_smooth(dpo_margins), color="#08519c", linewidth=1.6, linestyle="--", label="Margin r_w - r_l")
        ax_rew.axhline(0.0, color="#636363", linestyle=":", linewidth=1.1)
        ax_rew.set_title("Implicit KL-Regularized Policy Rewards")
        ax_rew.set_xlabel("Step")
        ax_rew.set_ylabel("Implicit Reward (beta * log(pi / pi_ref))")
        ax_rew.grid(True, alpha=0.3)
        ax_rew.legend(fontsize=8)

        ax_acc.plot(steps, _ema_smooth(win_rates), color="#6a51a3", linewidth=2.0, label="Preference Win-Rate (%)")
        ax_acc.axhline(50.0, color="#636363", linestyle=":", linewidth=1.1, label="Random Baseline (50%)")
        ax_acc.set_ylim(-2.0, 105.0)
        ax_acc.set_title("Preference Accuracy (r_w > r_l)")
        ax_acc.set_xlabel("Step")
        ax_acc.set_ylabel("Accuracy (%)")
        ax_acc.grid(True, alpha=0.3)
        ax_acc.legend(fontsize=8)

        _save_figure(fig_dpo, run_paths.dpo_alignment_path)
        rendered_charts["dpo_alignment"] = run_paths.dpo_alignment_path

    return rendered_charts


def write_run_summary(
    run_paths: RunPaths,
    *,
    metadata: dict[str, Any],
    metrics: Sequence[StepMetrics],
    cumulative_expert_counts: torch.Tensor,
    chart_paths: dict[str, Path],
) -> dict[str, Any]:
    """Write summary.json combining run metadata, loss reduction stats, and chart locations."""
    counts_list = cumulative_expert_counts.detach().cpu().to(torch.long).tolist()
    min_ce = min(m.ce_loss for m in metrics)
    summary: dict[str, Any] = {
        **metadata,
        "min_ce_loss": min_ce,
        "min_perplexity": math.exp(min(min_ce, 20.0)),
        "charts": {key: str(path) for key, path in chart_paths.items()},
        "expert_counts_per_layer": counts_list,
    }
    run_paths.summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
