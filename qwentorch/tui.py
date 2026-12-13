"""Keyboard-only Ratatui (`pyratatui`) workbench preserving scrollback, mouse, and Ctrl-C."""

from __future__ import annotations

import json
import shutil
import sys
import termios
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from pyratatui import (
    Block,
    BorderType,
    Color,
    Constraint,
    Direction,
    Gauge,
    Layout,
    List,
    ListItem,
    ListState,
    Paragraph,
    Rect,
    Sparkline,
    Style,
    Tabs,
    Terminal,
)

from qwentorch.artifacts import RunPaths, StepMetrics, WorkspacePaths, load_run_snapshot
from qwentorch.config import (
    GenerationConfig,
    PresetName,
    PromptMode,
    Qwen4Config,
    TrainConfig,
    TrainStage,
    parse_positive_steps,
    resolve_device,
)
from qwentorch.data import ensure_default_dpo_dataset, ensure_default_pretrain_corpus, ensure_default_sft_dataset
from qwentorch.generate import GenerationResult, generate_from_loaded
from qwentorch.train import run_training

TabIndex = Literal[0, 1, 2, 3]
EditableField = Literal["max_steps", "slug", "prompt"]

_TAB_TITLES: list[str] = [" 1. Train ", " 2. Prompt ", " 3. Runs & Charts ", " 4. Datasets "]
_STAGE_CYCLE: tuple[TrainStage, ...] = ("pretrain", "sft", "dpo")
_PRESET_CYCLE: tuple[PresetName, ...] = ("nano", "small")
_STEPS_CYCLE: tuple[int, ...] = (10, 30, 60, 120, 200, 400)
_DEFAULT_STEPS_IDX: int = 2
_BATCH_SEQ_CYCLE: tuple[tuple[int, int], ...] = ((4, 64), (8, 128), (4, 256))
_MODE_CYCLE: tuple[PromptMode, ...] = ("auto", "raw", "chat")
_TEMP_CYCLE: tuple[float, ...] = (0.0, 0.4, 0.8, 1.0)
_MAX_NEW_TOKENS_CYCLE: tuple[int, ...] = (32, 64, 128, 256)


class FrameRenderer(Protocol):
    """Structural protocol matching pyratatui.Frame for real and headless test rendering."""

    @property
    def area(self) -> Rect: ...

    def render_widget(self, widget: object, area: Rect) -> None: ...

    def render_stateful_list(self, widget: List, area: Rect, state: ListState) -> None: ...


@dataclass(frozen=True, slots=True)
class DatasetEntry:
    """Discovered corpus or post-training JSONL file under ./datasets/."""

    path: Path
    stage_hint: TrainStage
    size_bytes: int
    line_count: int


def _scale_losses_for_sparkline(values: Sequence[float], width_cap: int = 64) -> list[int]:
    if not values:
        return []
    window = list(values[-width_cap:])
    low = min(window)
    high = max(window)
    span = high - low
    if span < 1e-6:
        return [50 for _ in window]
    return [max(1, min(100, int(round(1.0 + 99.0 * (val - low) / span)))) for val in window]


def _restore_posix_isig(fd: int) -> bool:
    """Re-enable POSIX ISIG after raw-mode init so Ctrl-C delivers native kernel SIGINT."""
    try:
        attrs = termios.tcgetattr(fd)
        attrs[3] |= termios.ISIG
        termios.tcsetattr(fd, termios.TCSANOW, attrs)
        return bool(termios.tcgetattr(fd)[3] & termios.ISIG)
    except termios.error, OSError, ValueError:
        return False


class TuiApp:
    """Keyboard-driven 4-tab Ratatui controller for training, prompting, runs, and datasets."""

    def __init__(self, workspace: WorkspacePaths, *, device_override: str | None = None) -> None:
        self.workspace = workspace
        self.workspace.ensure_base_dirs()
        self.device_override = device_override
        self.device_label = str(resolve_device(device_override))

        self.active_tab: int = 0
        self.cursors: list[int] = [0, 0, 0, 0]
        self.editing_field: EditableField | None = None

        # Train configuration state
        self.train_stage: TrainStage = "pretrain"
        self.train_preset: PresetName = "nano"
        self.train_base_run: str | None = None
        self.train_dataset: Path | None = None
        self.train_max_steps_idx: int = _DEFAULT_STEPS_IDX
        self._train_max_steps: int = _STEPS_CYCLE[_DEFAULT_STEPS_IDX]
        self._max_steps_input: str = str(self._train_max_steps)
        self._max_steps_select_all: bool = False
        self.train_batch_seq_idx: int = 0
        self.train_use_qsa: bool = False
        self.train_use_ple: bool = False
        self.train_use_mtp: bool = False
        self.train_slug: str = "pretrain-nano"
        self._slug_customized: bool = False

        # Live training telemetry
        self.is_running_job: bool = False
        self.live_step: tuple[int, int] | None = None
        self.live_losses: list[float] = []
        self.last_metric: StepMetrics | None = None
        self.train_log_lines: list[str] = []

        # Prompt configuration & live streaming state
        self.prompt_run_selector: str = "latest"
        self.prompt_mode: PromptMode = "auto"
        self.prompt_temp_idx: int = 0
        self.prompt_max_tokens_idx: int = 1
        self.prompt_speculative_mtp: bool = False
        self.prompt_text: str = "What is Gated DeltaNet?"
        self.prompt_output_text: str = "Press Enter on '>> Generate Completion <<' to run stateful inference."
        self.last_generation: GenerationResult | None = None

        # Cached workspace listings
        self.runs: list[RunPaths] = []
        self.datasets: list[DatasetEntry] = []
        self.status_message: str = "Ready. Use Arrows to navigate, Space to toggle/cycle, Enter to run, q to quit."
        self.refresh_workspace()

    @property
    def train_max_steps(self) -> int:
        return self._train_max_steps

    @train_max_steps.setter
    def train_max_steps(self, value: int) -> None:
        self._train_max_steps = value
        self._max_steps_input = str(value)
        if value in _STEPS_CYCLE:
            self.train_max_steps_idx = _STEPS_CYCLE.index(value)
        if not self.is_running_job:
            self.live_step = None

    @property
    def train_batch_size(self) -> int:
        return _BATCH_SEQ_CYCLE[self.train_batch_seq_idx][0]

    @property
    def train_seq_len(self) -> int:
        return _BATCH_SEQ_CYCLE[self.train_batch_seq_idx][1]

    @property
    def prompt_temperature(self) -> float:
        return _TEMP_CYCLE[self.prompt_temp_idx]

    @property
    def prompt_max_new_tokens(self) -> int:
        return _MAX_NEW_TOKENS_CYCLE[self.prompt_max_tokens_idx]

    def refresh_workspace(self) -> None:
        self.workspace.ensure_base_dirs()
        # Newest runs first for quick inspection
        self.runs = list(reversed(self.workspace.list_runs()))
        discovered: list[DatasetEntry] = []
        for folder, default_stage in (
            (self.workspace.pretrain_datasets_dir, "pretrain"),
            (self.workspace.posttrain_datasets_dir, "sft"),
        ):
            if not folder.is_dir():
                continue
            for path in sorted(folder.iterdir()):
                if not path.is_file() or path.name.startswith("."):
                    continue
                stat = path.stat()
                try:
                    line_count = len(path.read_text(encoding="utf-8", errors="replace").splitlines())
                except OSError:
                    line_count = 0
                hint: TrainStage = "pretrain" if default_stage == "pretrain" else ("dpo" if "dpo" in path.name.lower() else "sft")
                discovered.append(DatasetEntry(path=path, stage_hint=hint, size_bytes=stat.st_size, line_count=line_count))
        self.datasets = discovered

        self.cursors[2] = min(self.cursors[2], max(0, len(self.runs) - 1))
        # Tab 3 always includes row 0 ("Provision Default Starter Datasets") + len(self.datasets)
        self.cursors[3] = min(self.cursors[3], len(self.datasets))

    def _sync_default_slug(self) -> None:
        if not self._slug_customized:
            self.train_slug = f"{self.train_stage}-{self.train_preset}"

    def _tab_item_count(self, tab: int) -> int:
        if tab == 0:
            return 11
        if tab == 1:
            return 7
        if tab == 2:
            return max(1, len(self.runs))
        return 1 + len(self.datasets)

    def handle_key_code(
        self,
        code: str,
        *,
        ctrl: bool = False,
        redraw: Callable[[], None] | None = None,
    ) -> bool:
        """Process a single key event; return True when the user requests clean exit."""
        if ctrl and code.lower() == "c":
            raise KeyboardInterrupt

        if self.editing_field is not None:
            self._handle_edit_key(code)
            return False

        if code == "q":
            return True

        if code == "Left":
            self.active_tab = (self.active_tab - 1) % len(_TAB_TITLES)
            self.refresh_workspace()
            return False

        if code == "Right":
            self.active_tab = (self.active_tab + 1) % len(_TAB_TITLES)
            self.refresh_workspace()
            return False

        if code == "Up":
            count = self._tab_item_count(self.active_tab)
            self.cursors[self.active_tab] = (self.cursors[self.active_tab] - 1) % count
            return False

        if code == "Down":
            count = self._tab_item_count(self.active_tab)
            self.cursors[self.active_tab] = (self.cursors[self.active_tab] + 1) % count
            return False

        if code == "Backspace":
            self._handle_backspace()
            return False

        if code in (" ", "Space"):
            self._handle_activate(is_enter=False, redraw=redraw)
            return False

        if code == "Enter":
            self._handle_activate(is_enter=True, redraw=redraw)
            return False

        return False

    def _handle_edit_key(self, code: str) -> None:
        field = self.editing_field
        assert field is not None
        if field == "max_steps":
            if code == "Esc":
                self._max_steps_input = str(self.train_max_steps)
                self._max_steps_select_all = False
                self.editing_field = None
                self.status_message = f"Cancelled Max Steps edit (kept {self.train_max_steps})."
                return
            if code == "Enter":
                raw_value = self._max_steps_input
                self._max_steps_select_all = False
                self.editing_field = None
                try:
                    parsed_steps = parse_positive_steps(raw_value)
                except ValueError:
                    self._max_steps_input = str(self.train_max_steps)
                    self.status_message = f"Invalid Max Steps {raw_value!r}: enter a positive integer (>= 1); kept {self.train_max_steps}."
                    return
                self.train_max_steps = parsed_steps
                self.status_message = f"Max steps set to {self.train_max_steps}"
                return
            if code == "Backspace":
                self._max_steps_select_all = False
                self._max_steps_input = self._max_steps_input[:-1]
                return
            if code in (" ", "Space"):
                if self._max_steps_select_all:
                    self._max_steps_input = " "
                    self._max_steps_select_all = False
                else:
                    self._max_steps_input += " "
                return
            if len(code) == 1 and code.isprintable():
                if self._max_steps_select_all:
                    self._max_steps_input = code
                    self._max_steps_select_all = False
                else:
                    self._max_steps_input += code
            return

        if code in ("Enter", "Esc"):
            if field == "slug" and not self.train_slug.strip():
                self._slug_customized = False
                self._sync_default_slug()
            if field == "prompt" and not self.prompt_text.strip():
                self.prompt_text = "During pre-training"
            self.editing_field = None
            self.status_message = f"Saved {field} value."
            return

        if code == "Backspace":
            if field == "slug":
                self.train_slug = self.train_slug[:-1]
                self._slug_customized = True
            else:
                self.prompt_text = self.prompt_text[:-1]
            return

        if code in (" ", "Space"):
            if field == "slug":
                if not self.train_slug.endswith("-"):
                    self.train_slug += "-"
                self._slug_customized = True
            else:
                self.prompt_text += " "
            return

        if len(code) == 1 and code.isprintable():
            if field == "slug":
                self.train_slug += code.lower()
                self._slug_customized = True
            else:
                self.prompt_text += code

    def _handle_backspace(self) -> None:
        if self.active_tab == 0:
            row = self.cursors[0]
            if row == 2:
                self.train_base_run = None
                self.status_message = "Reset Base Snapshot to automatic stage default."
            elif row == 3:
                self.train_dataset = None
                self.status_message = "Reset Dataset to automatic stage default."
            elif row == 4:
                self.train_max_steps_idx = _DEFAULT_STEPS_IDX
                self.train_max_steps = _STEPS_CYCLE[_DEFAULT_STEPS_IDX]
                self.status_message = f"Reset Max Steps to default ({self.train_max_steps})."
            elif row == 9:
                self._slug_customized = False
                self._sync_default_slug()
                self.status_message = f"Reset Run Slug to {self.train_slug!r}."
            else:
                self.status_message = "Tip: Press Space to cycle values, Enter on Max Steps or Run Slug to edit, or q to quit."
        elif self.active_tab == 1:
            row = self.cursors[1]
            if row == 0:
                self.prompt_run_selector = "latest"
                self.status_message = "Reset Prompt snapshot selector to 'latest'."
            else:
                self.active_tab = 0
                self.status_message = "Returned to Train tab."
        else:
            self.active_tab = 0
            self.status_message = "Returned to Train tab."

    def _cycle_run_selector(self, current: str | None, *, allow_none: bool) -> str | None:
        run_ids = [r.run_id for r in self.runs]
        options: list[str | None] = ([None] if allow_none else []) + ["latest", *run_ids]
        if current not in options:
            return options[0]
        next_idx = (options.index(current) + 1) % len(options)
        return options[next_idx]

    def _handle_activate(self, *, is_enter: bool, redraw: Callable[[], None] | None) -> None:
        if self.active_tab == 0:
            self._activate_train_row(self.cursors[0], is_enter=is_enter, redraw=redraw)
        elif self.active_tab == 1:
            self._activate_prompt_row(self.cursors[1], is_enter=is_enter, redraw=redraw)
        elif self.active_tab == 2:
            self._activate_runs_row(is_enter=is_enter)
        else:
            self._activate_datasets_row(is_enter=is_enter)

    def _activate_train_row(self, row: int, *, is_enter: bool, redraw: Callable[[], None] | None) -> None:
        if row == 0:
            self.train_stage = _STAGE_CYCLE[(_STAGE_CYCLE.index(self.train_stage) + 1) % len(_STAGE_CYCLE)]
            self.train_dataset = None
            self._sync_default_slug()
            if not self.is_running_job:
                self.live_step = None
            self.status_message = f"Selected training stage: {self.train_stage.upper()}"
        elif row == 1:
            self.train_preset = _PRESET_CYCLE[(_PRESET_CYCLE.index(self.train_preset) + 1) % len(_PRESET_CYCLE)]
            self._sync_default_slug()
            if not self.is_running_job:
                self.live_step = None
            self.status_message = f"Selected model preset: {self.train_preset}"
        elif row == 2:
            self.refresh_workspace()
            self.train_base_run = self._cycle_run_selector(self.train_base_run, allow_none=True)
            label = "(auto)" if self.train_base_run is None else self.train_base_run
            self.status_message = f"Base snapshot set to {label}"
        elif row == 3:
            self.refresh_workspace()
            matching = [d.path for d in self.datasets if d.stage_hint == self.train_stage]
            options: list[Path | None] = [None, *matching]
            cur_idx = options.index(self.train_dataset) if self.train_dataset in options else 0
            self.train_dataset = options[(cur_idx + 1) % len(options)]
            label = "(default)" if self.train_dataset is None else self.train_dataset.name
            self.status_message = f"Dataset set to {label}"
        elif row == 4:
            if is_enter:
                self.editing_field = "max_steps"
                self._max_steps_input = str(self.train_max_steps)
                self._max_steps_select_all = True
                self.status_message = "Editing Max Steps: type a positive integer, Backspace to delete, Enter to confirm."
            else:
                if self.train_max_steps in _STEPS_CYCLE:
                    next_idx = (_STEPS_CYCLE.index(self.train_max_steps) + 1) % len(_STEPS_CYCLE)
                else:
                    next_idx = next((idx for idx, val in enumerate(_STEPS_CYCLE) if val > self.train_max_steps), 0)
                self.train_max_steps_idx = next_idx
                self.train_max_steps = _STEPS_CYCLE[next_idx]
                self.status_message = f"Max steps set to {self.train_max_steps}"
        elif row == 5:
            self.train_batch_seq_idx = (self.train_batch_seq_idx + 1) % len(_BATCH_SEQ_CYCLE)
            self.status_message = f"Batch x Seq set to {self.train_batch_size} x {self.train_seq_len}"
        elif row == 6:
            self.train_use_qsa = not self.train_use_qsa
            self.status_message = f"Qwen Sparse Attention (QSA): {'ON' if self.train_use_qsa else 'OFF'}"
        elif row == 7:
            self.train_use_ple = not self.train_use_ple
            self.status_message = f"Per-Layer N-gram Embeddings (PLE): {'ON' if self.train_use_ple else 'OFF'}"
        elif row == 8:
            self.train_use_mtp = not self.train_use_mtp
            self.status_message = f"Multi-Token Prediction (MTP): {'ON' if self.train_use_mtp else 'OFF'}"
        elif row == 9:
            self.editing_field = "slug"
            self.status_message = "Editing Run Slug: type characters, Backspace to delete, Enter to confirm."
        elif row == 10 and (is_enter or redraw is not None or not is_enter):
            self.execute_training_run(redraw=redraw)

    def _activate_prompt_row(self, row: int, *, is_enter: bool, redraw: Callable[[], None] | None) -> None:
        if row == 0:
            self.refresh_workspace()
            cycled = self._cycle_run_selector(self.prompt_run_selector, allow_none=False)
            self.prompt_run_selector = "latest" if cycled is None else cycled
            self.status_message = f"Prompt snapshot set to {self.prompt_run_selector}"
        elif row == 1:
            self.prompt_mode = _MODE_CYCLE[(_MODE_CYCLE.index(self.prompt_mode) + 1) % len(_MODE_CYCLE)]
            self.status_message = f"Prompt formatting mode: {self.prompt_mode}"
        elif row == 2:
            self.prompt_temp_idx = (self.prompt_temp_idx + 1) % len(_TEMP_CYCLE)
            self.status_message = f"Sampling temperature: {self.prompt_temperature:.1f}"
        elif row == 3:
            self.prompt_max_tokens_idx = (self.prompt_max_tokens_idx + 1) % len(_MAX_NEW_TOKENS_CYCLE)
            self.status_message = f"Max new tokens: {self.prompt_max_new_tokens}"
        elif row == 4:
            self.prompt_speculative_mtp = not self.prompt_speculative_mtp
            self.status_message = f"Speculative MTP drafting: {'ON' if self.prompt_speculative_mtp else 'OFF'}"
        elif row == 5:
            self.editing_field = "prompt"
            self.status_message = "Editing Prompt: type text, Space for spaces, Backspace to delete, Enter when done."
        elif row == 6 and (is_enter or not is_enter):
            self.execute_prompt_generation(redraw=redraw)

    def _activate_runs_row(self, *, is_enter: bool) -> None:
        if not self.runs:
            self.status_message = "No saved snapshots yet. Launch a run on the Train tab first."
            return
        chosen = self.runs[self.cursors[2]]
        self.prompt_run_selector = chosen.run_id
        self.train_base_run = chosen.run_id
        if is_enter:
            self.active_tab = 1
            self.status_message = f"Selected {chosen.run_id} and switched to Prompt tab."
        else:
            self.status_message = f"Pinned {chosen.run_id} for Prompt and post-training Base Snapshot."

    def _activate_datasets_row(self, *, is_enter: bool) -> None:
        cursor = self.cursors[3]
        if cursor == 0:
            p1 = ensure_default_pretrain_corpus(self.workspace)
            p2 = ensure_default_sft_dataset(self.workspace)
            p3 = ensure_default_dpo_dataset(self.workspace)
            self.refresh_workspace()
            self.status_message = f"Provisioned starter datasets: {p1.name}, {p2.name}, {p3.name}"
            return

        selected = self.datasets[cursor - 1]
        self.train_stage = selected.stage_hint
        self.train_dataset = selected.path
        self._sync_default_slug()
        if not self.is_running_job:
            self.live_step = None
        if is_enter:
            self.active_tab = 0
            self.status_message = f"Pinned {selected.path.name} (stage={self.train_stage}) on Train tab."
        else:
            self.status_message = f"Pinned dataset {selected.path.name} for {self.train_stage.upper()}."

    def execute_training_run(self, *, redraw: Callable[[], None] | None = None) -> RunPaths | None:
        stage_default_lr: dict[TrainStage, float] = {"pretrain": 3e-4, "sft": 2e-4, "dpo": 1e-4}
        try:
            config = TrainConfig(
                stage=self.train_stage,
                preset=self.train_preset,
                slug=self.train_slug,
                dataset_path=self.train_dataset,
                base_run=self.train_base_run,
                batch_size=self.train_batch_size,
                seq_len=self.train_seq_len,
                max_steps=self.train_max_steps,
                learning_rate=stage_default_lr[self.train_stage],
                device=self.device_override,
                use_qsa=self.train_use_qsa,
                use_ngram_ple=self.train_use_ple,
                use_mtp=self.train_use_mtp,
            )
        except ValueError as exc:
            self.status_message = f"Training error: {exc}"
            self.train_log_lines.append(f"ERROR: {exc}")
            return None

        self.is_running_job = True
        self.live_losses = []
        self.live_step = (0, config.max_steps)
        self.last_metric = None
        self.status_message = f"Running {config.stage.upper()} ({config.max_steps} steps on {self.device_label})..."
        if redraw is not None:
            redraw()

        def _on_step(metric: StepMetrics, total_steps: int) -> None:
            self.live_step = (metric.step, total_steps)
            self.live_losses.append(metric.ce_loss)
            self.last_metric = metric
            if metric.dpo_reward_margin is not None and metric.dpo_reward_accuracy is not None:
                self.status_message = (
                    f"[DPO {metric.step}/{total_steps}] loss={metric.ce_loss:.4f} margin={metric.dpo_reward_margin:+.3f} acc={metric.dpo_reward_accuracy * 100.0:.0f}%"
                )
            else:
                self.status_message = (
                    f"[{config.stage.upper()} {metric.step}/{total_steps}] ce={metric.ce_loss:.4f} ppl={metric.perplexity:.2f} ({metric.tokens_per_sec:,.0f} tok/s)"
                )
            if redraw is not None:
                redraw()

        try:
            run_paths = run_training(config, self.workspace, quiet=True, on_step=_on_step)
        except (FileNotFoundError, ValueError, FloatingPointError) as exc:
            self.is_running_job = False
            self.status_message = f"Training error: {exc}"
            self.train_log_lines.append(f"ERROR: {exc}")
            return None

        self.is_running_job = False
        completed_steps = len(self.live_losses)
        self.live_step = (completed_steps, config.max_steps)
        self.refresh_workspace()
        self.prompt_run_selector = run_paths.run_id
        self.train_log_lines.append(f"Saved {run_paths.run_id} ({config.stage}, {completed_steps} steps) -> {run_paths.results_dir.name}/*.png")
        self.status_message = f"Completed {run_paths.run_id} ({completed_steps}/{config.max_steps} steps)! Snapshot & matplotlib PNGs saved."
        return run_paths

    def execute_prompt_generation(self, *, redraw: Callable[[], None] | None = None) -> GenerationResult | None:
        try:
            gen_config = GenerationConfig(
                prompt=self.prompt_text,
                run_selector=self.prompt_run_selector,
                max_new_tokens=self.prompt_max_new_tokens,
                temperature=self.prompt_temperature,
                mode=self.prompt_mode,
                speculative_mtp=self.prompt_speculative_mtp,
                device=self.device_override,
            )
            device = resolve_device(gen_config.device)
            run_paths = self.workspace.resolve_run(gen_config.run_selector)
            loaded = load_run_snapshot(run_paths, device=device)
        except (FileNotFoundError, ValueError) as exc:
            self.status_message = f"Prompt error: {exc}"
            self.prompt_output_text = f"Cannot run prompt:\n{exc}"
            return None

        self.is_running_job = True
        stream_chunks: list[str] = []
        stage = str(loaded.metadata.get("stage", "pretrain"))
        resolved_mode = ("chat" if stage in ("sft", "dpo") else "raw") if gen_config.mode == "auto" else gen_config.mode
        prefix = f"{self.prompt_text}" if resolved_mode == "raw" else ""
        self.prompt_output_text = prefix
        self.status_message = f"Generating from {run_paths.run_id} (mode={resolved_mode})..."
        if redraw is not None:
            redraw()

        def _on_token(piece: str) -> None:
            stream_chunks.append(piece)
            self.prompt_output_text = prefix + "".join(stream_chunks)
            if redraw is not None:
                redraw()

        result = generate_from_loaded(loaded, gen_config, use_cache=True, on_token=_on_token)
        self.is_running_job = False
        self.last_generation = result
        self.prompt_output_text = result.rendered_output
        mtp_note = f" | MTP {result.mtp_accepted_tokens}/{result.mtp_drafted_tokens}" if result.mtp_drafted_tokens > 0 else ""
        self.status_message = f"Generated {len(result.generated_token_ids)} tokens from {result.run_id} ({result.tokens_per_sec:,.1f} tok/s{mtp_note})."
        return result

    def render(self, frame: FrameRenderer) -> None:
        """Render the complete Ratatui workbench into frame.area."""
        area = frame.area
        if area.width < 24 or area.height < 8:
            frame.render_widget(Paragraph.from_string("Resize terminal (>=24x8) or press q to quit."), area)
            return

        rows = Layout().direction(Direction.Vertical).constraints([Constraint.length(3), Constraint.fill(1), Constraint.length(2)]).split(area)
        header_area, body_area, footer_area = rows[0], rows[1], rows[2]

        latest_badge = self.runs[0].run_id if self.runs else "none"
        tabs = (
            Tabs(_TAB_TITLES)
            .select(self.active_tab)
            .divider(" | ")
            .style(Style().fg(Color.gray()))
            .highlight_style(Style().fg(Color.cyan()).bold())
            .block(
                Block()
                .bordered()
                .border_type(BorderType.Rounded)
                .title(f" Qwen4-35B-A3B PyTorch [{self.device_label}] | latest: {latest_badge} ")
                .border_style(Style().fg(Color.dark_gray()))
            )
        )
        frame.render_widget(tabs, header_area)

        cols = Layout().direction(Direction.Horizontal).constraints([Constraint.percentage(46), Constraint.percentage(54)]).split(body_area)
        left_area, right_area = cols[0], cols[1]

        if self.active_tab == 0:
            self._render_train_tab(frame, left_area, right_area)
        elif self.active_tab == 1:
            self._render_prompt_tab(frame, left_area, right_area)
        elif self.active_tab == 2:
            self._render_runs_tab(frame, left_area, right_area)
        else:
            self._render_datasets_tab(frame, left_area, right_area)

        if self.editing_field == "max_steps":
            legend = "[EDITING STEPS] Type positive integer | [Backspace] Delete | [Enter] Confirm | [Esc] Cancel | [Ctrl-C] Interrupt"
            status_style = Style().fg(Color.yellow())
        elif self.editing_field is not None:
            legend = "[EDITING] Type text | [Space] Space | [Backspace] Delete | [Enter] Confirm | [Ctrl-C] Interrupt"
            status_style = Style().fg(Color.yellow())
        else:
            legend = "[Left/Right] Tabs | [Up/Down] Move | [Space] Toggle/Cycle | [Enter] Run/Edit | [Backspace] Back/Reset | [q] Quit"
            status_style = Style().fg(Color.light_cyan())

        footer_text = f"{self.status_message}\n{legend}"
        frame.render_widget(Paragraph.from_string(footer_text).style(status_style), footer_area)

    def _render_train_tab(self, frame: FrameRenderer, left_area: Rect, right_area: Rect) -> None:
        base_label = "(auto: latest)" if self.train_base_run is None else self.train_base_run
        ds_label = f"(default {self.train_stage})" if self.train_dataset is None else self.train_dataset.name
        steps_label = f"{self._max_steps_input}_" if self.editing_field == "max_steps" else str(self.train_max_steps)
        slug_cursor = "_" if self.editing_field == "slug" else ""
        items = [
            ListItem(f"Stage            : {self.train_stage.upper()}"),
            ListItem(f"Model Preset     : {self.train_preset}"),
            ListItem(f"Base Snapshot    : {base_label}"),
            ListItem(f"Dataset          : {ds_label}"),
            ListItem(f"Max Steps        : {steps_label}"),
            ListItem(f"Batch x Seq Len  : {self.train_batch_size} x {self.train_seq_len}"),
            ListItem(f"Qwen Sparse QSA  : [{'x' if self.train_use_qsa else ' '}]"),
            ListItem(f"N-gram PLE Table : [{'x' if self.train_use_ple else ' '}]"),
            ListItem(f"Multi-Token MTP  : [{'x' if self.train_use_mtp else ' '}]"),
            ListItem(f"Run Slug         : {self.train_slug}{slug_cursor}"),
            ListItem(">> Start Training Run <<", Style().fg(Color.light_green()).bold()),
        ]
        state = ListState()
        state.select(self.cursors[0])
        lst = (
            List(items)
            .highlight_symbol("> ")
            .highlight_style(Style().fg(Color.yellow()).bold())
            .block(Block().bordered().border_type(BorderType.Rounded).title(" Train Controls "))
        )
        frame.render_stateful_list(lst, left_area, state)

        right_rows = Layout().direction(Direction.Vertical).constraints([Constraint.length(3), Constraint.length(5), Constraint.fill(1)]).split(right_area)
        step_done, step_total = self.live_step if self.live_step is not None else (0, self.train_max_steps)
        ratio = 0.0 if step_total <= 0 else min(1.0, max(0.0, float(step_done) / float(step_total)))
        gauge = (
            Gauge()
            .ratio(ratio)
            .label(f"Step {step_done}/{step_total} ({ratio * 100.0:.0f}%)")
            .gauge_style(Style().fg(Color.green()))
            .block(Block().bordered().border_type(BorderType.Rounded).title(" Progress "))
        )
        frame.render_widget(gauge, right_rows[0])

        spark_data = _scale_losses_for_sparkline(self.live_losses)
        spark_title = " Loss Curve "
        if self.live_losses:
            spark_title = f" Loss Curve ({self.live_losses[0]:.3f} -> {self.live_losses[-1]:.3f}) "
        spark = Sparkline().data(spark_data).max(100).style(Style().fg(Color.cyan())).block(Block().bordered().border_type(BorderType.Rounded).title(spark_title))
        frame.render_widget(spark, right_rows[1])

        preview_cfg = Qwen4Config.from_preset(
            self.train_preset,
            use_qsa=self.train_use_qsa,
            use_ngram_ple=self.train_use_ple,
            use_mtp=self.train_use_mtp,
        )
        schedule = preview_cfg.layer_types()
        info_lines = [
            f"Topology: {preview_cfg.num_hidden_layers} layers ({schedule.count('linear_attention')} DeltaNet + {schedule.count('full_attention')} GQA)",
            f"Experts : {preview_cfg.num_experts} routed (top-{preview_cfg.num_experts_per_tok}) + 1 shared SwiGLU",
            f"Sidecars: QSA={'on' if self.train_use_qsa else 'off'} | PLE={'on' if self.train_use_ple else 'off'} | MTP={'on' if self.train_use_mtp else 'off'}",
            "Outputs : ./models/<YYYYMMDD_HHMMSS-slug>/ & ./results/<run_id>/*.png",
        ]
        if self.train_log_lines:
            info_lines.append("")
            info_lines.extend(self.train_log_lines[-3:])
        frame.render_widget(
            Paragraph.from_string("\n".join(info_lines)).wrap(True).block(Block().bordered().border_type(BorderType.Rounded).title(" Architecture & Run Log ")),
            right_rows[2],
        )

    def _render_prompt_tab(self, frame: FrameRenderer, left_area: Rect, right_area: Rect) -> None:
        prompt_cursor = "_" if self.editing_field == "prompt" else ""
        short_prompt = self.prompt_text if len(self.prompt_text) <= 28 else f"{self.prompt_text[:25]}..."
        items = [
            ListItem(f"Snapshot        : {self.prompt_run_selector}"),
            ListItem(f"Format Mode     : {self.prompt_mode}"),
            ListItem(f"Temperature     : {self.prompt_temperature:.1f}"),
            ListItem(f"Max New Tokens  : {self.prompt_max_new_tokens}"),
            ListItem(f"Speculative MTP : [{'x' if self.prompt_speculative_mtp else ' '}]"),
            ListItem(f"Prompt Text     : {short_prompt}{prompt_cursor}"),
            ListItem(">> Generate Completion <<", Style().fg(Color.light_green()).bold()),
        ]
        state = ListState()
        state.select(self.cursors[1])
        lst = (
            List(items)
            .highlight_symbol("> ")
            .highlight_style(Style().fg(Color.yellow()).bold())
            .block(Block().bordered().border_type(BorderType.Rounded).title(" Prompt Controls "))
        )
        frame.render_stateful_list(lst, left_area, state)

        meta_title = " Output "
        if self.last_generation is not None:
            g = self.last_generation
            meta_title = f" Output [{g.stage} | mode={g.mode_used} | {g.tokens_per_sec:,.0f} tok/s] "
        body = f"Prompt: {self.prompt_text}{prompt_cursor}\n\n{self.prompt_output_text}"
        frame.render_widget(
            Paragraph.from_string(body).wrap(True).block(Block().bordered().border_type(BorderType.Rounded).title(meta_title)),
            right_area,
        )

    def _load_run_inspection(self, run_paths: RunPaths) -> tuple[list[float], str]:
        losses: list[float] = []
        if run_paths.metrics_path.is_file():
            for line in run_paths.metrics_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if "ce_loss" in rec and isinstance(rec["ce_loss"], (int, float)):
                    losses.append(float(rec["ce_loss"]))

        meta: dict[str, object] = {}
        if run_paths.summary_path.is_file():
            meta = json.loads(run_paths.summary_path.read_text(encoding="utf-8"))
        elif run_paths.metadata_path.is_file():
            meta = json.loads(run_paths.metadata_path.read_text(encoding="utf-8"))

        stage = str(meta.get("stage", "unknown"))
        preset = str(meta.get("preset", "unknown"))
        parent = meta.get("parent_run_id")
        steps = meta.get("completed_steps", len(losses))
        init_loss = meta.get("initial_ce_loss")
        final_loss = meta.get("final_ce_loss")
        dpo_margin = meta.get("final_dpo_margin")
        dpo_acc = meta.get("final_dpo_accuracy")

        lines = [
            f"Run ID   : {run_paths.run_id}",
            f"Stage    : {stage.upper()} (preset={preset}, steps={steps})",
            f"Lineage  : {'(from scratch)' if parent is None else parent}",
        ]
        if isinstance(init_loss, (int, float)) and isinstance(final_loss, (int, float)):
            lines.append(f"Loss     : {float(init_loss):.4f} -> {float(final_loss):.4f}")
        if isinstance(dpo_margin, (int, float)) and isinstance(dpo_acc, (int, float)):
            lines.append(f"DPO      : margin={float(dpo_margin):+.4f} | win-rate={float(dpo_acc) * 100.0:.1f}%")

        charts = [p.name for p in sorted(run_paths.results_dir.glob("*.png"))] if run_paths.results_dir.is_dir() else []
        lines.append(f"Snapshot : models/{run_paths.run_id}/model.pt")
        lines.append(f"Charts   : results/{run_paths.run_id}/ ({', '.join(charts) if charts else 'none'})")
        return losses, "\n".join(lines)

    def _render_runs_tab(self, frame: FrameRenderer, left_area: Rect, right_area: Rect) -> None:
        if not self.runs:
            empty_list = List([ListItem("(no snapshots in ./models/ yet)")]).block(Block().bordered().border_type(BorderType.Rounded).title(" Saved Runs "))
            state = ListState()
            state.select(0)
            frame.render_stateful_list(empty_list, left_area, state)
            frame.render_widget(
                Paragraph.from_string("Run pre-training on Tab 1 (or `uv run train`) to populate snapshots and matplotlib graphs.")
                .wrap(True)
                .block(Block().bordered().border_type(BorderType.Rounded).title(" Run Inspector ")),
                right_area,
            )
            return

        items = [ListItem(run.run_id) for run in self.runs]
        state = ListState()
        state.select(self.cursors[2])
        lst = (
            List(items)
            .highlight_symbol("> ")
            .highlight_style(Style().fg(Color.yellow()).bold())
            .block(Block().bordered().border_type(BorderType.Rounded).title(f" Saved Runs ({len(self.runs)}) "))
        )
        frame.render_stateful_list(lst, left_area, state)

        selected_run = self.runs[self.cursors[2]]
        losses, summary_text = self._load_run_inspection(selected_run)
        right_rows = Layout().direction(Direction.Vertical).constraints([Constraint.length(5), Constraint.fill(1)]).split(right_area)
        spark = (
            Sparkline()
            .data(_scale_losses_for_sparkline(losses))
            .max(100)
            .style(Style().fg(Color.light_green()))
            .block(Block().bordered().border_type(BorderType.Rounded).title(" Recorded Step Loss Sparkline "))
        )
        frame.render_widget(spark, right_rows[0])
        frame.render_widget(
            Paragraph.from_string(summary_text).wrap(True).block(Block().bordered().border_type(BorderType.Rounded).title(" Snapshot & Matplotlib Artifacts ")),
            right_rows[1],
        )

    def _render_datasets_tab(self, frame: FrameRenderer, left_area: Rect, right_area: Rect) -> None:
        items = [ListItem(">> Provision Default Starter Datasets <<", Style().fg(Color.light_green()).bold())]
        for entry in self.datasets:
            rel = entry.path.relative_to(self.workspace.root) if entry.path.is_relative_to(self.workspace.root) else entry.path
            items.append(ListItem(f"{rel} ({entry.line_count}L)"))

        state = ListState()
        state.select(self.cursors[3])
        lst = (
            List(items)
            .highlight_symbol("> ")
            .highlight_style(Style().fg(Color.yellow()).bold())
            .block(Block().bordered().border_type(BorderType.Rounded).title(" ./datasets/ Explorer "))
        )
        frame.render_stateful_list(lst, left_area, state)

        cursor = self.cursors[3]
        if cursor == 0:
            preview = (
                "Press Enter or Space to ensure all three starter datasets exist under ./datasets/:\n\n"
                "1. datasets/pretrain/foundations.txt (causal LM prose chapters)\n"
                "2. datasets/posttrain/sft.jsonl (ChatML instruction dialogues)\n"
                "3. datasets/posttrain/dpo.jsonl (chosen vs rejected preference pairs)\n\n"
                "You can also drop custom .txt/.md files into ./datasets/pretrain/ or .jsonl files into ./datasets/posttrain/."
            )
        else:
            entry = self.datasets[cursor - 1]
            try:
                raw_lines = entry.path.read_text(encoding="utf-8", errors="replace").splitlines()[:10]
            except OSError:
                raw_lines = ["(unable to read file)"]
            excerpt = "\n".join(line[:110] for line in raw_lines)
            preview = f"File  : {entry.path}\nStage : {entry.stage_hint.upper()} | Size: {entry.size_bytes:,} bytes | Lines: {entry.line_count:,}\n\n{excerpt}"

        frame.render_widget(
            Paragraph.from_string(preview).wrap(True).block(Block().bordered().border_type(BorderType.Rounded).title(" Dataset Preview ")),
            right_area,
        )


def run_tui(workspace: WorkspacePaths, *, inline_height: int | None = 22) -> None:
    """Launch the Ratatui workbench inline in the primary buffer without mouse capture or Ctrl-C hijack."""
    if inline_height is not None and inline_height < 10:
        raise ValueError(f"inline_height must be >= 10 when specified, got {inline_height}.")
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise RuntimeError("Interactive terminal (TTY) required for `uv run app`.")

    effective_height: int | None = None
    if inline_height is not None:
        term_lines = shutil.get_terminal_size(fallback=(100, 28)).lines
        effective_height = max(10, min(inline_height, max(10, term_lines - 2)))

    app = TuiApp(workspace)
    with Terminal(effective_height) as term:
        _restore_posix_isig(sys.stdin.fileno())
        while True:
            term.draw(app.render)
            event = term.poll_event(timeout_ms=80)
            if event is None:
                continue
            should_quit = app.handle_key_code(
                event.code,
                ctrl=event.ctrl,
                redraw=lambda: term.draw(app.render),
            )
            if should_quit:
                break
