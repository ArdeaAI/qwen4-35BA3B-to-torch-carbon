"""Dataset organization under ./datasets/ for pre-training (Phase 2) and post-training (Phase 4)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from qwentorch.artifacts import WorkspacePaths
from qwentorch.tokenizer import Qwen4Tokenizer

_CORPUS_SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Foundations of Causal Language Modeling",
        (
            "A causal language model estimates the probability of each next token conditioned only on earlier tokens in a sequence. "
            "During pre-training, raw documents are converted into integer token identifiers by a byte-level subword tokenizer. "
            "Every token position predicts its immediate successor, turning unlabeled text into a dense self-supervised signal.",
            "Because predictions depend strictly on the past, a trained base model acts as a general continuation engine. "
            "Given a partial sentence, a technical note, or a fragment of code, a base checkpoint extends the pattern it expects to follow. "
            "It does not yet know that a user wants a polite assistant answer rather than another paragraph of textbook prose; "
            "that behavioral shift happens later during supervised post-training and preference alignment.",
            "Cross-entropy loss measures surprise across the vocabulary distribution. When logits assign uniform probability across two thousand tokens, "
            "initial loss hovers near the natural logarithm of the vocabulary size. As gradient descent shapes embeddings, attention heads, and expert weights, "
            "perplexity falls smoothly and local syntax emerges before long-range topic coherence.",
        ),
    ),
    (
        "Hybrid Sequence Mixing and Gated DeltaNet",
        (
            "Standard softmax self-attention compares every query against every past key, giving exact associative recall at quadratic compute cost "
            "and a linearly growing key-value cache. Linear attention replaces growing history buffers with a fixed-size recurrent matrix state, "
            "trading unbounded lookup capacity for constant memory per layer.",
            "Gated DeltaNet upgrades classical Hebbian linear attention with the delta update rule and data-dependent exponential decay. "
            "Before writing a new key-value pair into recurrent memory, the layer reads what its current state already predicts along that key direction, "
            "computes the residual error, scales the correction by a learned sigmoid beta gate, and decays stale context through a log-parameterized alpha factor.",
            "In the Qwen4 hybrid schedule, three consecutive layers run Gated DeltaNet with a short causal depthwise convolution of width four, "
            "followed by one Grouped-Query full or block-sparse attention layer. Repeating this four-layer macro-block balances compact recurrent state "
            "with periodic exact token retrieval across long documents.",
            "Partial Rotary Position Embeddings rotate only the leading quarter of each attention head dimension while leaving the remaining channels unrotated. "
            "Combined with per-head root-mean-square query-key normalization and a sigmoid attention output gate, hybrid layers remain numerically stable across deep stacks.",
        ),
    ),
    (
        "Sparse Mixture-of-Experts Routing",
        (
            "A dense feed-forward network activates every parameter on every token. A Sparse Mixture-of-Experts block decouples parameter storage from per-token compute "
            "by maintaining a large bank of specialized SwiGLU experts and activating only the top-k highest-scoring experts per token.",
            "Alongside the routed pool, an always-on shared expert modulated by a scalar sigmoid gate captures common syntactic and structural transformations. "
            "Freeing routed experts from redundant baseline work lets individual experts specialize on narrower lexical, mathematical, or structural patterns.",
            "Without regularization, softmax routers can suffer from routing collapse where a handful of early-winning experts claim almost every token. "
            "An auxiliary load-balancing penalty multiplies each expert's actual dispatch fraction by its average router probability, "
            "encouraging uniform capacity utilization across the entire expert bank.",
        ),
    ),
    (
        "Optimization, Gradients, and Diagnostics",
        (
            "Modern transformer pre-training pairs the AdamW optimizer with decoupled weight decay on two-dimensional projection matrices while excluding "
            "one-dimensional normalization scales and biases from shrinkage. A brief linear learning-rate warmup prevents large early gradient steps "
            "before second-moment running averages stabilize, after which a cosine decay schedule anneals updates toward a small floor.",
            "Gradient norm clipping bounds sudden loss spikes caused by unusual token sequences or sharp router transitions. "
            "Tracking step loss, perplexity, gradient norm, learning rate, and per-layer expert hit histograms reveals immediately whether a run is converging cleanly "
            "or starving subsets of experts.",
            "Saving self-contained run snapshots that bundle model configuration, tokenizer vocabulary, weights, and diagnostic plots ensures every experiment "
            "remains reproducible and directly comparable against subsequent post-training runs.",
        ),
    ),
    (
        "Observations on Systems, Computation, and Nature",
        (
            "Across engineering and natural science, complex global behavior frequently arises from simple local update rules applied repeatedly. "
            "Planetary orbits follow local gravitational acceleration at each instant, fluid vortices emerge from neighbor-to-neighbor momentum exchange, "
            "and autoregressive models assemble paragraphs one discrete token sample at a time.",
            "Clear software architecture obeys a similar economy of structure. Flat modules with explicit data boundaries are easier to reason about, test, and debug "
            "than deeply nested hierarchies built for hypothetical future requirements. When every tensor transformation can be traced from input tokens to output logits "
            "in a few hundred lines of readable code, the mechanics of large-scale machine learning stop feeling opaque.",
            "Experimentation works best as a tight feedback loop: inspect the data, verify invariants with fast deterministic tests, "
            "train a small scaled preset on local hardware, examine the loss curves and routing heatmaps, "
            "and prompt the resulting checkpoint to observe what the network actually absorbed.",
        ),
    ),
)


def _render_default_corpus_text() -> str:
    blocks: list[str] = []
    # Compose structured chapters plus cross-topic study notes so nano/small runs have rich token transitions
    for pass_idx in range(4):
        for chapter_idx, (title, paragraphs) in enumerate(_CORPUS_SECTIONS, start=1):
            header = f"Chapter {chapter_idx} (Pass {pass_idx + 1}): {title}"
            body = "\n\n".join(paragraphs)
            summary = (
                f"Summary of {title}: During training pass {pass_idx + 1}, we observe how {title.lower()} "
                f"connects causal token prediction, hybrid Gated DeltaNet state updates, Grouped-Query Attention, "
                f"and balanced Sparse Mixture-of-Experts routing."
            )
            blocks.append(f"{header}\n\n{body}\n\n{summary}")
    return "\n\n\n".join(blocks) + "\n"


def ensure_default_pretrain_corpus(workspace: WorkspacePaths) -> Path:
    """Create ./datasets/pretrain/foundations.txt if not already present and return its path."""
    workspace.ensure_base_dirs()
    default_path = workspace.pretrain_datasets_dir / "foundations.txt"
    if not default_path.is_file():
        default_path.write_text(_render_default_corpus_text(), encoding="utf-8")
    return default_path


def resolve_pretrain_corpus_files(workspace: WorkspacePaths, explicit_path: Path | None = None) -> list[Path]:
    """Resolve explicit file/directory or discover ./datasets/pretrain/*.{txt,md} (seeding default if empty)."""
    workspace.ensure_base_dirs()
    if explicit_path is not None:
        resolved = explicit_path.expanduser().resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Pre-training dataset path does not exist: {resolved}")
        if resolved.is_file():
            if resolved.stat().st_size == 0:
                raise ValueError(f"Pre-training dataset file is empty: {resolved}")
            return [resolved]
        files = sorted(path for path in resolved.iterdir() if path.is_file() and path.suffix.lower() in (".txt", ".md") and path.stat().st_size > 0)
        if not files:
            raise FileNotFoundError(f"No non-empty .txt or .md corpus files found in {resolved}")
        return files

    discovered = sorted(path for path in workspace.pretrain_datasets_dir.iterdir() if path.is_file() and path.suffix.lower() in (".txt", ".md") and path.stat().st_size > 0)
    if discovered:
        return discovered
    return [ensure_default_pretrain_corpus(workspace)]


def tokenize_corpus_files(files: Sequence[Path], tokenizer: Qwen4Tokenizer) -> torch.Tensor:
    """Read UTF-8 corpus files and encode them into a flat 1D token stream separated by <|endoftext|>."""
    if not files:
        raise ValueError("Cannot tokenize an empty corpus file list.")
    all_ids: list[int] = []
    for path in files:
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        all_ids.extend(tokenizer.encode(text, add_eos=True))
    if not all_ids:
        raise ValueError("Tokenized pre-training corpus produced zero tokens.")
    return torch.tensor(all_ids, dtype=torch.long)


class CausalPretrainDataset(Dataset[torch.Tensor]):
    """Fixed-length strided token windows for causal next-token pre-training."""

    def __init__(self, token_ids: torch.Tensor, seq_len: int, stride: int | None = None) -> None:
        if token_ids.ndim != 1:
            raise ValueError(f"token_ids must be a 1D tensor, got shape {tuple(token_ids.shape)}.")
        if seq_len < 2:
            raise ValueError(f"Causal pre-training requires seq_len >= 2, got {seq_len}.")
        total_tokens = int(token_ids.numel())
        if total_tokens < seq_len:
            raise ValueError(f"Corpus contains {total_tokens} tokens, which is shorter than seq_len={seq_len}. Provide more text or reduce --seq-len.")

        if stride is None:
            stride = seq_len if total_tokens >= seq_len * 32 else max(1, seq_len // 4)
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}.")

        self.token_ids = token_ids.to(torch.long)
        self.seq_len = seq_len
        self.stride = stride

        last_start = total_tokens - seq_len
        starts = list(range(0, last_start + 1, stride))
        if starts[-1] != last_start:
            starts.append(last_start)
        self._starts = starts

    def __len__(self) -> int:
        return len(self._starts)

    def __getitem__(self, index: int) -> torch.Tensor:
        start = self._starts[index]
        return self.token_ids[start : start + self.seq_len]


def build_pretrain_dataloader(
    dataset: CausalPretrainDataset,
    *,
    batch_size: int,
    seed: int,
    shuffle: bool = True,
) -> DataLoader[torch.Tensor]:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        generator=generator,
    )


def cycle_batches(dataloader: DataLoader[torch.Tensor]) -> Iterator[torch.Tensor]:
    """Yield batches indefinitely across epochs for step-counted training loops."""
    while True:
        for batch in dataloader:
            yield batch
