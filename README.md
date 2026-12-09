# qwen4-35BA3B-to-torch (`qwentorch`)

Educational, from-scratch PyTorch implementation of the **Qwen4-35B-A3B** architecture, covering pre-training, stateful base-model completion, ChatML post-training (SFT and DPO), `matplotlib` run diagnostics, and an inline Ratatui terminal workbench.

> **Benchmark Provenance**: Built with **Gemini 4 Carbon** in **Antigravity CLI** as part of a cross-model/agent comparison evaluating architectural choices, topology fidelity, and code style from an identical specification.

## Highlights

- **Pure PyTorch Topology**: Zero `transformers` modeling dependencies; every norm, partial rotary embedding, recurrent delta rule, sparse attention indexer, MoE router, and multimodal patch merger is readable first-principles PyTorch.
- **Exact `35B-A3B` Fidelity + Runnable Scaled Presets**: Canonical `qwen4_35b_a3b` (`34.66B` hybrid trunk, `3.46B` active per token; `56.45B` with all optional sidecars) verifies on PyTorch `meta` device in milliseconds, while `nano` and `small` run the identical module classes locally on Apple Silicon (`mps`), CUDA, or CPU.
- **Full Training Lifecycle**: Raw causal pre-training -> base continuation inference -> assistant-masked ChatML SFT -> frozen-reference DPO preference alignment.
- **Reproducible Run Artifacts**: Paired `YYYYMMDD_HHMMSS-<slug>` folders under `./models/` (weights-only `model.pt`, `config.json`, `tokenizer.json`, `run_meta.json`) and `./results/` (`metrics.jsonl`, `summary.json`, `training_curves.png`, `expert_routing.png`, `dpo_alignment.png`).
- **Non-Intrusive Ratatui TUI**: Powered by `https://ratatui.rs/` (`pyratatui`) in an inline primary-buffer viewport so terminal scrollback, mouse selection/scrolling, and native POSIX `Ctrl-C` (`SIGINT`) remain untouched.

## Architecture & Scale Presets

`Qwen4ForCausalLM` repeats a **3:1 hybrid 4-layer macro-block**: three `GatedDeltaNet` recurrent linear-attention layers (`in_proj_qkvz`, `in_proj_ba`, causal `k=4` depthwise `Conv1d`, `A_log`/`dt_bias` decay, sigmoid $\beta$ delta-error state update, `RMSNormGated`) followed by one `GatedFullAttention` layer (GQA, QK-RMSNorm, `25%` partial RoPE, double-width `q_proj` sigmoid output gate, optional `QwenSparseIndexer`). Every decoder layer feeds a `Qwen4SparseMoEBlock` pairing top-$k$ routed SwiGLU experts with a sigmoid-gated shared expert.

| Parameter | `nano` (Default Local) | `small` (MPS / GPU) | `qwen4_35b_a3b` (Canonical Reference) |
|---|---|---|---|
| `num_hidden_layers` (`3:1` DeltaNet : Full) | `4` (`3 + 1`) | `12` (`9 + 3`) | `40` (`30 + 10`) |
| `hidden_size` | `192` | `512` | `2048` |
| `num_attention_heads` / `kv_heads` (`head_dim`) | `6` / `2` (`32`) | `8` / `2` (`64`) | `16` / `2` (`256`) |
| `partial_rotary_factor` | `0.25` | `0.25` | `0.25` |
| `linear_num_key_heads` / `value_heads` (`dim`) | `4` / `8` (`24`) | `8` / `16` (`32`) | `16` / `32` (`128`) |
| `num_experts` / `num_experts_per_tok` (`moe_dim`) | `8` / `2` (`128`) | `16` / `2` (`256`) | `256` / `8` (`512`) |
| `shared_expert_intermediate_size` | `128` | `256` | `512` |
| `vocab_size` | `2048` | `8192` | `248320` |
| Trunk Total / Active Params | `4.04M` / `2.27M` | `101.11M` / `35.05M` | `34.66B` / `3.46B` |

Optional Qwen4 modules toggleable on any preset:
- **Qwen Sparse Attention (`--use-qsa`)**: Causal block-mean key compressor and top-$k$ chunk indexer on full-attention layers.
- **Per-Layer N-gram Embeddings (`--use-ngram-ple`)**: Stateful causal rolling polynomial n-gram lookup + short conv + gated residual injection (`20.49B` sidecar on `35B-A3B`).
- **Multi-Token Prediction (`--use-mtp`)**: Lookahead `eh_proj` fusion + hybrid MoE stage for multi-token loss and greedy speculative drafting (`--speculative-mtp`).
- **Vision Tower (`--use-vision`)**: 3D-tubelet image/video ViT (`27` layers on `35B-A3B`), bilinearly interpolated 2D pos embeddings, 2D spatial RoPE, `2x2` `Qwen4VisionPatchMerger`, and optional `deepstack_visual_indexes`.

## Quickstart & Usage

Requires Python `>= 3.14` and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
```

### 1. Pre-Training & Base Completion

Running `uv run train` auto-seeds `./datasets/pretrain/foundations.txt` if `./datasets/pretrain/` has no `.txt` or `.md` files, trains a Byte-Level BPE tokenizer, runs pre-training, and writes a timestamped snapshot + `matplotlib` PNG charts:

```bash
# Default nano pre-training (200 steps on mps/cuda/cpu)
uv run train

# Train with custom corpus and optional Qwen4 extensions
uv run train --preset small --dataset ./datasets/pretrain/custom.txt --use-qsa --use-ngram-ple --use-mtp --slug custom-base

# Prompt the raw base model (raw document continuation mode)
uv run prompt "Gated DeltaNet" --temperature 0.0 --max-new-tokens 64
```

### 2. Post-Training (ChatML SFT -> DPO)

Post-training defaults `--base-run` to `latest` and auto-seeds `./datasets/posttrain/sft.jsonl` and `./datasets/posttrain/dpo.jsonl` if absent:

```bash
# Stage 1: Supervised Fine-Tuning (masks prompts/headers to -100; supervises assistant turns + <|im_end|>)
uv run train --stage sft --max-steps 200 --slug sft-assistant

# Stage 2: Direct Preference Optimization against a frozen copy of the base snapshot
uv run train --stage dpo --max-steps 100 --dpo-beta 0.1 --slug dpo-aligned

# Prompt the aligned model ('auto' mode detects sft/dpo metadata and formats ChatML)
uv run prompt "What is Gated DeltaNet?" --temperature 0.0
```

### 3. Interactive Ratatui Workbench (`uv run app`)

```bash
uv run app
```

| Key | Action |
|---|---|
| `Left` / `Right` | Switch tabs (`1. Train`, `2. Prompt`, `3. Runs & Charts`, `4. Datasets`) |
| `Up` / `Down` | Move selection cursor within active tab |
| `Space` | Toggle checkboxes (`QSA`, `PLE`, `MTP`) or cycle options (`stage`, `preset`, `run`, `dataset`) |
| `Enter` | Start live training/generation, edit `Run Slug` / `Prompt Text`, or jump to selected snapshot |
| `Backspace` | Delete char while editing text, reset field overrides, or return to `Train` tab |
| `q` | Quit cleanly (outside active text editing) |
| `Ctrl-C` | Native POSIX `SIGINT` interrupt (restores terminal state immediately) |

### 4. Python API

```python
import torch
from qwentorch import Qwen4Config, Qwen4ForCausalLM

# Inspect canonical 40-layer Qwen4-35B-A3B topology with zero RAM on meta device
cfg_35b = Qwen4Config.qwen4_35b_a3b(use_vision=True, use_qsa=True, use_ngram_ple=True, use_mtp=True)
with torch.device("meta"):
    ref_model = Qwen4ForCausalLM(cfg_35b)
print(ref_model.parameter_summary())

# Run a real forward/backward pass on nano
model = Qwen4ForCausalLM(Qwen4Config.nano(use_mtp=True))
tokens = torch.randint(0, 2048, (2, 64))
out = model(tokens, labels=tokens)
assert out.loss is not None
out.loss.backward()
```

## CLI Reference

All entrypoints work via `uv run <cmd>` or `uv run poe <cmd>`:

| Command | Key Flags | Description |
|---|---|---|
| `uv run train` | `--stage {pretrain,sft,dpo}`, `--preset {nano,small,qwen4_35b_a3b}`, `--slug`, `--dataset`, `--base-run`, `--batch-size`, `--seq-len`, `--max-steps`, `--lr`, `--dpo-beta`, `--use-vision`, `--use-qsa`, `--use-ngram-ple`, `--use-mtp`, `--device` | Train or post-train a checkpoint and render PNG diagnostics |
| `uv run prompt "<text>"` | `--run` (`latest` or `<run_id>`), `--mode {auto,raw,chat}`, `--max-new-tokens`, `--temperature`, `--top-k`, `--top-p`, `--seed`, `--speculative-mtp`, `--device` | Generate text to `stdout` (1-line run telemetry on `stderr`) |
| `uv run app` | `--inline-height` (default `22`), `--fullscreen`, `--workspace` | Launch the keyboard-only Ratatui interface |
| `uv run poe devops` | `lint`, `format`, `types`, `test` | Run `ruff check .`, `ty check`, and `pytest tests/ -v` |

## Repository Layout

```text
.
├── pyproject.toml              # Package metadata, scripts, Poe tasks, Ruff & ty settings
├── datasets/                   # Gitignored training data (auto-seeded on first run)
│   ├── pretrain/               # Raw .txt / .md corpora (foundations.txt default)
│   └── posttrain/              # sft.jsonl (ChatML turns) and dpo.jsonl (chosen/rejected pairs)
├── models/                     # Gitignored snapshots: YYYYMMDD_HHMMSS-<slug>/
│   └── <run_id>/               # config.json, tokenizer.json, model.pt, run_meta.json
├── results/                    # Gitignored diagnostics: YYYYMMDD_HHMMSS-<slug>/
│   └── <run_id>/               # metrics.jsonl, summary.json, training_curves.png, expert_routing.png, dpo_alignment.png
├── qwentorch/
│   ├── config.py               # Qwen4Config, Qwen4VisionConfig, TrainConfig, GenerationConfig
│   ├── artifacts.py            # WorkspacePaths, RunPaths, snapshot IO, headless matplotlib plots
│   ├── primitives.py           # RMSNorm, RMSNormGated, partial RotaryEmbedding, CausalConv1d
│   ├── deltanet.py             # GatedDeltaNet recurrent linear attention & DeltaNetCache
│   ├── attention.py            # GatedFullAttention (GQA, QK-norm, sigmoid gate), KVCache & QwenSparseIndexer
│   ├── moe.py                  # Packed 3D Qwen4RoutedExperts, SwiGLU shared expert & load-balance loss
│   ├── extensions.py           # PerLayerNgramEmbedding (PLE) & MultiTokenPredictionHead (MTP)
│   ├── vision.py               # 3D-tubelet Qwen4VisionTransformer & 2x2 Qwen4VisionPatchMerger
│   ├── model.py                # Qwen4DecoderLayer (3:1 hybrid), Qwen4HybridCache & Qwen4ForCausalLM
│   ├── tokenizer.py            # Standalone Byte-Level BPE Qwen4Tokenizer & ChatML formatter
│   ├── data.py                 # Pre-train, SFT, and DPO Dataset/DataLoader pipelines
│   ├── train.py                # Pre-training, SFT, and DPO optimization loops
│   ├── generate.py             # Stateful hybrid cache decoding & rollback-safe MTP verification
│   ├── tui.py                  # Inline 4-tab pyratatui workbench & POSIX ISIG driver
│   └── cli.py                  # CLI parsers and entrypoints
└── tests/                      # 37 unit tests covering topology, caches, MPS, 35B meta, training, DPO, and TUI
```

## Development & Verification

```bash
uv run poe format
uv run poe devops
```

## License

See [LICENSE](LICENSE) (Ardea AI Corp Internal Use License).
