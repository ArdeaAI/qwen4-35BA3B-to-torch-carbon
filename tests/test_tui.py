"""Phase 5 tests for the keyboard-only Ratatui (`pyratatui`) workbench and POSIX ISIG preservation."""

from __future__ import annotations

import fcntl
import json
import os
import pty
import select
import struct
import subprocess
import sys
import termios
import time
from pathlib import Path

import pytest
from pyratatui import List, ListState, Rect

from qwentorch import WorkspacePaths
from qwentorch.cli import app_main
from qwentorch.tui import TuiApp, _restore_posix_isig, _scale_losses_for_sparkline


class HeadlessFrame:
    """In-memory FrameRenderer spy exercising real pyratatui widget and layout construction."""

    def __init__(self, width: int = 110, height: int = 22) -> None:
        self._area = Rect(0, 0, width, height)
        self.widgets: list[tuple[str, Rect]] = []
        self.lists: list[tuple[Rect, int | None]] = []

    @property
    def area(self) -> Rect:
        return self._area

    def render_widget(self, widget: object, area: Rect) -> None:
        self.widgets.append((type(widget).__name__, area))

    def render_stateful_list(self, widget: List, area: Rect, state: ListState) -> None:
        assert isinstance(widget, List)
        self.lists.append((area, state.selected))


def test_sparkline_scaling_handles_flat_and_varying_curves() -> None:
    assert _scale_losses_for_sparkline([]) == []
    assert _scale_losses_for_sparkline([2.5, 2.5, 2.5]) == [50, 50, 50]
    scaled = _scale_losses_for_sparkline([8.0, 4.5, 1.0])
    assert scaled[0] == 100
    assert scaled[-1] == 1
    assert 40 <= scaled[1] <= 60


def test_tui_tab_navigation_option_toggles_and_widget_rendering(tmp_path: Path) -> None:
    workspace = WorkspacePaths.from_root(tmp_path)
    app = TuiApp(workspace, device_override="cpu")

    # Small terminal guard renders fallback Paragraph cleanly without LayoutError
    tiny_frame = HeadlessFrame(width=18, height=5)
    app.render(tiny_frame)
    assert len(tiny_frame.widgets) == 1

    # Render all 4 tabs on an empty workspace using Right arrow navigation
    for expected_tab in (0, 1, 2, 3):
        assert app.active_tab == expected_tab
        frame = HeadlessFrame()
        app.render(frame)
        assert len(frame.widgets) >= 2
        assert len(frame.lists) == 1
        assert app.handle_key_code("Right") is False
    assert app.active_tab == 0

    # Toggle Stage (row 0), Preset (row 1), and QSA/PLE/MTP checkboxes (rows 6, 7, 8) via Down + Space
    app.handle_key_code(" ")
    assert app.train_stage == "sft"
    app.handle_key_code("Down")
    app.handle_key_code(" ")
    assert app.train_preset == "small"
    assert app.train_slug == "sft-small"

    for _ in range(5):
        app.handle_key_code("Down")
    assert app.cursors[0] == 6
    app.handle_key_code(" ")
    app.handle_key_code("Down")
    app.handle_key_code(" ")
    app.handle_key_code("Down")
    app.handle_key_code(" ")
    assert app.train_use_qsa is True
    assert app.train_use_ple is True
    assert app.train_use_mtp is True

    # Backspace from sub-tabs returns to Train tab
    app.handle_key_code("Left")
    assert app.active_tab == 3
    app.handle_key_code("Backspace")
    assert app.active_tab == 0


def test_tui_text_editing_allows_typing_q_and_preserves_ctrl_c(tmp_path: Path) -> None:
    workspace = WorkspacePaths.from_root(tmp_path)
    app = TuiApp(workspace, device_override="cpu")

    # Navigate to Prompt tab (Tab 1), row 5 (Prompt Text)
    app.handle_key_code("Right")
    for _ in range(5):
        app.handle_key_code("Down")
    assert app.cursors[1] == 5

    # Enter edit mode, clear existing prompt with Backspace, type text containing 'q' and spaces
    app.handle_key_code("Enter")
    assert app.editing_field == "prompt"
    for _ in range(len(app.prompt_text) + 2):
        app.handle_key_code("Backspace")
    assert app.prompt_text == ""

    for key in ("Q", "u", "e", "r", "y", " ", "q", "x", "Backspace"):
        assert app.handle_key_code(key) is False
    assert app.prompt_text == "Query q"

    # Ctrl-C raises KeyboardInterrupt even inside active text edit mode
    with pytest.raises(KeyboardInterrupt):
        app.handle_key_code("c", ctrl=True)

    # Confirm edit with Enter, then verify 'q' quits cleanly in normal navigation mode
    app.handle_key_code("Enter")
    assert app.editing_field is None
    assert app.handle_key_code("q") is True


def test_tui_keyboard_workflow_provisions_trains_inspects_and_prompts(tmp_path: Path) -> None:
    workspace = WorkspacePaths.from_root(tmp_path)
    app = TuiApp(workspace, device_override="cpu")

    # 1. Switch to Datasets tab (Tab 3) and press Enter on row 0 to provision starter files
    app.handle_key_code("Left")
    assert app.active_tab == 3
    app.handle_key_code("Enter")
    assert len(app.datasets) == 3

    # Select foundations.txt (pretrain corpus) with Down + Enter -> jumps to Train tab
    pretrain_idx = next(idx for idx, d in enumerate(app.datasets, start=1) if d.stage_hint == "pretrain")
    while app.cursors[3] != pretrain_idx:
        app.handle_key_code("Down")
    app.handle_key_code("Enter")
    assert app.active_tab == 0
    assert app.train_stage == "pretrain"
    assert app.train_dataset is not None and app.train_dataset.name == "foundations.txt"

    # 2. Cycle Max Steps (row 4) down to 10 steps for a fast deterministic TUI run
    while app.cursors[0] != 4:
        app.handle_key_code("Down")
    while app.train_max_steps != 10:
        app.handle_key_code(" ")

    # Move to row 10 (>> Start Training Run <<) and press Enter with live frame redraws
    while app.cursors[0] != 10:
        app.handle_key_code("Down")

    rendered_frames: list[HeadlessFrame] = []

    def _redraw() -> None:
        frame = HeadlessFrame()
        app.render(frame)
        rendered_frames.append(frame)

    app.handle_key_code("Enter", redraw=_redraw)
    assert len(app.runs) == 1
    assert len(app.live_losses) == 10
    assert len(rendered_frames) >= 11

    # 3. Inspect the saved run on Tab 2 (Runs & Charts), rendering its recorded loss Sparkline
    app.handle_key_code("Right")
    app.handle_key_code("Right")
    assert app.active_tab == 2
    runs_frame = HeadlessFrame()
    app.render(runs_frame)
    assert any(widget_name == "Sparkline" for widget_name, _ in runs_frame.widgets)

    # Pressing Enter on a saved run selects it and jumps to Prompt tab (Tab 1)
    app.handle_key_code("Enter")
    assert app.active_tab == 1
    assert app.prompt_run_selector == app.runs[0].run_id

    # 4. Move to row 6 (>> Generate Completion <<) and run live token-streamed inference
    while app.cursors[1] != 6:
        app.handle_key_code("Down")
    stream_frames: list[HeadlessFrame] = []

    def _stream_redraw() -> None:
        frame = HeadlessFrame()
        app.render(frame)
        stream_frames.append(frame)

    app.handle_key_code("Enter", redraw=_stream_redraw)
    assert app.last_generation is not None
    assert len(app.last_generation.generated_token_ids) > 0
    assert len(stream_frames) >= 2


def test_posix_isig_restoration_and_cli_validation(tmp_path: Path) -> None:
    master_fd, slave_fd = pty.openpty()
    try:
        attrs = termios.tcgetattr(slave_fd)
        # Simulate raw mode clearing ICANON, ECHO, and ISIG
        attrs[3] &= ~(termios.ICANON | termios.ECHO | termios.ISIG)
        termios.tcsetattr(slave_fd, termios.TCSANOW, attrs)
        assert bool(termios.tcgetattr(slave_fd)[3] & termios.ISIG) is False

        assert _restore_posix_isig(slave_fd) is True
        updated = termios.tcgetattr(slave_fd)
        assert bool(updated[3] & termios.ISIG) is True
        assert bool(updated[3] & termios.ICANON) is False
        assert bool(updated[3] & termios.ECHO) is False
    finally:
        os.close(slave_fd)
        os.close(master_fd)

    assert app_main(["--workspace", str(tmp_path), "--inline-height", "4"]) == 1


def test_tui_arbitrary_step_entry_validation_and_all_stages(tmp_path: Path) -> None:
    workspace = WorkspacePaths.from_root(tmp_path)
    app = TuiApp(workspace, device_override="cpu")

    # Default TUI Max Steps is 60
    assert app.train_max_steps == 60
    while app.cursors[0] != 4:
        app.handle_key_code("Down")

    # Enter edit mode and type off-menu positive integer 37 directly (replaces initial selection)
    app.handle_key_code("Enter")
    assert app.editing_field == "max_steps"
    app.handle_key_code("3")
    app.handle_key_code("7")
    app.handle_key_code("Enter")
    assert app.editing_field is None
    assert app.train_max_steps == 37
    assert "37" in app.status_message

    # Esc cancels an in-progress edit without clobbering 37
    app.handle_key_code("Enter")
    app.handle_key_code("9")
    app.handle_key_code("9")
    app.handle_key_code("Esc")
    assert app.editing_field is None
    assert app.train_max_steps == 37

    # Backspace editing inside edit mode also works
    app.handle_key_code("Enter")
    app.handle_key_code("Backspace")
    app.handle_key_code("1")
    app.handle_key_code("Enter")
    assert app.train_max_steps == 31

    # Invalid inputs (0, -5, abc, 3.5, empty) are rejected and preserve 31
    for bad_seq in (
        ("0",),
        ("-", "5"),
        ("a", "b", "c"),
        ("3", ".", "5"),
        ("Backspace", "Backspace"),
    ):
        app.handle_key_code("Enter")
        for key in bad_seq:
            app.handle_key_code(key)
        app.handle_key_code("Enter")
        assert app.editing_field is None
        assert app.train_max_steps == 31
        assert "Invalid Max Steps" in app.status_message

    # Backspace outside edit mode on row 4 resets Max Steps to TUI default 60
    app.handle_key_code("Backspace")
    assert app.train_max_steps == 60

    # Run all three stages (pretrain -> sft -> dpo) through TUI keys with off-menu step count 7
    for stage_idx, expected_stage in enumerate(("pretrain", "sft", "dpo")):
        while app.cursors[0] != 0:
            app.handle_key_code("Up")
        if stage_idx > 0:
            app.handle_key_code(" ")
        assert app.train_stage == expected_stage

        while app.cursors[0] != 4:
            app.handle_key_code("Down")
        app.handle_key_code("Enter")
        app.handle_key_code("7")
        app.handle_key_code("Enter")
        assert app.train_max_steps == 7
        assert app.live_step is None

        observed_steps: list[tuple[int, int] | None] = []

        def _capture_redraw() -> None:
            observed_steps.append(app.live_step)

        while app.cursors[0] != 10:
            app.handle_key_code("Down")
        app.handle_key_code("Enter", redraw=_capture_redraw)

        assert observed_steps[0] == (0, 7)
        assert observed_steps[-1] == (7, 7)
        assert app.live_step == (7, 7)
        assert "7/7 steps" in app.status_message

        latest = workspace.resolve_run("latest")
        meta = json.loads(latest.metadata_path.read_text(encoding="utf-8"))
        assert meta["stage"] == expected_stage
        assert meta["completed_steps"] == 7
        assert meta["train_config"]["max_steps"] == 7


def test_tui_pty_renders_selected_custom_steps_before_start_and_validation_error(tmp_path: Path) -> None:
    master_fd, slave_fd = pty.openpty()
    fcntl.ioctl(slave_fd, termios.TIOCSWINSZ, struct.pack("HHHH", 28, 110, 0, 0))
    app_proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            f"import sys; from qwentorch.cli import app_main; sys.exit(app_main(['--workspace', {str(tmp_path)!r}]))",
        ],
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=subprocess.PIPE,
        close_fds=True,
    )
    os.close(slave_fd)

    captured = bytearray()
    sent = False
    deadline = time.time() + 6.0
    try:
        while time.time() < deadline and app_proc.poll() is None:
            ready, _, _ = select.select([master_fd], [], [], 0.05)
            if ready:
                chunk = os.read(master_fd, 8192)
                captured.extend(chunk)
                if b"\x1b[6n" in chunk:
                    os.write(master_fd, b"\x1b[1;1R")
                    if not sent:
                        time.sleep(0.08)
                        # Move Down x4 to Max Steps, Enter, type 37, Enter; switch Right/Left so Gauge redraws in full
                        os.write(master_fd, b"\x1b[B\x1b[B\x1b[B\x1b[B\r37\r")
                        time.sleep(0.12)
                        os.write(master_fd, b"\x1b[C\x1b[D")
                        time.sleep(0.12)
                        os.write(master_fd, b"\r0\r")
                        time.sleep(0.12)
                        os.write(master_fd, b"q")
                        sent = True
        rc = app_proc.wait(timeout=5)
    finally:
        os.close(master_fd)

    assert rc == 0
    rendered_text = captured.decode("utf-8", errors="replace")
    assert "Step 0/60 (0%)" in rendered_text
    assert "Max steps set to 37" in rendered_text
    assert "Step 0/37 (0%)" in rendered_text
    assert "Invalid Max Steps '0'" in rendered_text
