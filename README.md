# qwen4-35BA3B-to-torch
Going to see if I can get qwen into torch

I want to try to get Qwen4-35B-A3B translated into a pytorch model. The weights don't matter. I am talking about the actual python code for pytorch for it to have the same model topology, activations, etc. This is an educational repo for me to learn this as I walk through it.

The goal is to be able to see how training works by feeding it material to train on, and then having it do predections from a base-level after pre-training. We will then get into what post-training looks like.

We want to have lots of developer niceties such as it saving model snapshots per run in the ignored `./models/` dir and the helpful results to see with matplotlib graphs in the `./results/` dir. Each of these should be automatically named `YYYYMMDD_HHMMSS-slug-for-run`. The data we use should remain organized in `./datasets/`.

We want to use `uv` and `poethepoet` for running scripts so that I can either run something like `uv run train` with a default dataset, `uv run prompt "my text"`, or `uv run app` which will start a nice TUI using `https://ratatui.rs/` that uses arrow keys, enter, space, and backspace for navigation and selection. The TUI can have 'q' for quit, but it should not override any default terminal behaviors like `ctrl-c` or taking over mouse control/scrolling.

## Repo Layout

| Path | Role |
|---|---|
| `qwentorch/config.py` | `Qwen4Config`, `Qwen4VisionConfig` (`qwen4_35b_a3b`, `small`, `nano`), `TrainConfig`, device selection |
| `qwentorch/artifacts.py` | Paired `YYYYMMDD_HHMMSS-<slug>` paths across `./models/` and `./results/` |
| `qwentorch/primitives.py` | `RMSNorm`, `RMSNormGated`, partial `RotaryEmbedding`, `CausalConv1d` |
| `qwentorch/deltanet.py` | `GatedDeltaNet` recurrent linear attention (3 of every 4 layers) |
| `qwentorch/attention.py` | `GatedFullAttention` GQA with QK-norm, partial RoPE, sigmoid gate, and optional QSA indexer |
| `qwentorch/moe.py` | `Qwen4SparseMoEBlock` (routed SwiGLU experts + shared expert + router telemetry) |
| `qwentorch/extensions.py` | Optional Qwen4 Per-Layer N-gram Embeddings (PLE) and Multi-Token Prediction (MTP) |
| `qwentorch/vision.py` | Optional Qwen4 27-layer 3D-tubelet Vision Transformer and 2x2 spatial PatchMerger |
| `qwentorch/model.py` | `Qwen4DecoderLayer` (3:1 hybrid schedule), `Qwen4HybridCache`, and `Qwen4ForCausalLM` |
| `qwentorch/tokenizer.py` | Standalone BPE tokenizer wrapper |
| `qwentorch/data.py` | `./datasets/pretrain/` and `./datasets/posttrain/` loaders |
| `qwentorch/train.py` | Pre-training, SFT, and DPO training loops |
| `qwentorch/generate.py` | Stateful autoregressive generation (DeltaNet state + KV cache) |
| `qwentorch/tui.py` | Keyboard-only Ratatui (`pyratatui`) interface |
| `qwentorch/cli.py` | Entrypoints for `train`, `prompt`, and `app` |
| `tests/` | Unit tests across topology, training, inference, and CLI |

## Commands

| Command | Action |
|---|---|
| `uv run train` | Pre-train a base checkpoint (`nano` preset, starter corpus, saves snapshot + PNG charts) |
| `uv run prompt "my text"` | Generate text from `latest` (or `--run <id>`) in `raw` or `chat` mode |
| `uv run train --stage sft` | Run ChatML supervised fine-tuning on top of `latest` (or `--base-run <id>`) |
| `uv run train --stage dpo` | Run Direct Preference Optimization on top of `latest` (saves `dpo_alignment.png`) |
| `uv run app` | Launch the inline Ratatui TUI (scrollback, mouse, and `ctrl-c` preserved) |
| `uv run poe devops` | Run `ruff check`, `ty check`, and `pytest` |
