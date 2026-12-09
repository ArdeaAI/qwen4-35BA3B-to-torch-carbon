"""Dataset organization under ./datasets/ for pre-training (Phase 2) and post-training SFT/DPO (Phase 4)."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar

import torch
from torch.utils.data import DataLoader, Dataset

from qwentorch.artifacts import WorkspacePaths
from qwentorch.tokenizer import Qwen4Tokenizer

_BatchT = TypeVar("_BatchT")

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

_DEFAULT_SFT_DIALOGUES: tuple[tuple[tuple[str, str], ...], ...] = (
    (
        ("user", "What is Gated DeltaNet?"),
        (
            "assistant",
            "Gated DeltaNet is a linear attention layer that maintains a fixed-size recurrent key-value memory matrix "
            "using exponential alpha decay and a sigmoid beta delta-error update.",
        ),
    ),
    (
        ("user", "How are layers arranged in the Qwen4 hybrid schedule?"),
        (
            "assistant",
            "Every four-layer macro-block runs three Gated DeltaNet linear attention layers followed by one Grouped-Query full or block-sparse attention layer.",
        ),
    ),
    (
        ("user", "What is the difference between pre-training and post-training?"),
        (
            "assistant",
            "Pre-training teaches a base model general next-token continuation over raw documents, "
            "while post-training uses SFT and DPO to align it into a direct instruction-following assistant.",
        ),
    ),
    (
        ("user", "How does Sparse Mixture-of-Experts route tokens?"),
        (
            "assistant",
            "A softmax router selects the top-k specialized SwiGLU experts per token and adds their weighted outputs to an always-on sigmoid-gated shared expert.",
        ),
    ),
    (
        ("user", "How do we prevent routing collapse in Sparse MoE layers?"),
        (
            "assistant",
            "An auxiliary load-balancing loss multiplies each expert's dispatch fraction by its mean router probability so capacity spreads evenly across experts.",
        ),
    ),
    (
        ("user", "Explain partial Rotary Position Embeddings in Qwen4."),
        (
            "assistant",
            "Partial RoPE applies rotary position angles only to the leading 25 percent of each head dimension and passes the remaining 75 percent through unrotated.",
        ),
    ),
    (
        ("user", "Why exclude normalization weights from AdamW weight decay?"),
        (
            "assistant",
            "One-dimensional RMSNorm scales and biases control signal gain rather than projection capacity, so decaying them toward zero degrades activation stability.",
        ),
    ),
    (
        ("user", "What role does the shared expert play in an MoE block?"),
        (
            "assistant",
            "The shared expert handles common syntactic and baseline transformations on every token, letting routed experts specialize on narrower patterns.",
        ),
    ),
    (
        ("user", "Why does a base model continue a question instead of answering it?"),
        (
            "assistant",
            "A raw base checkpoint only models probable document continuations; supervised fine-tuning on masked assistant turns teaches it to stop and answer directly.",
        ),
    ),
    (
        ("user", "What is Direct Preference Optimization?"),
        (
            "assistant",
            "DPO aligns a policy directly on chosen versus rejected response pairs relative to a frozen reference checkpoint without training a separate reward model.",
        ),
    ),
    (
        ("user", "What does Multi-Token Prediction do?"),
        (
            "assistant",
            "Multi-Token Prediction fuses the final hidden state with shifted future token embeddings to predict lookahead tokens and draft speculative continuations.",
        ),
    ),
    (
        ("user", "How does Per-Layer N-gram Embedding augment the decoder?"),
        (
            "assistant",
            "PLE hashes causal token n-grams into a dedicated lookup table, applies a causal short convolution, and gates the result into early decoder layers.",
        ),
    ),
)

_DEFAULT_DPO_PAIRS: tuple[tuple[str, str, str], ...] = (
    (
        "What is Gated DeltaNet?",
        "Gated DeltaNet is a recurrent linear attention block that decays stale memory by alpha and writes scaled prediction residuals via a sigmoid beta gate.",
        "Gated DeltaNet state updates, Grouped-Query Attention. Chapter 2 (Pass 1): Hybrid Sequence Mixing and long textbook notes without answering.",
    ),
    (
        "How are layers arranged in the Qwen4 hybrid schedule?",
        "Qwen4 repeats a 3:1 hybrid block of three Gated DeltaNet linear attention layers followed by one Grouped-Query full or sparse attention layer.",
        "Every layer in Qwen4 uses identical dense quadratic self-attention with no recurrent state or linear attention blocks.",
    ),
    (
        "How does Sparse Mixture-of-Experts route tokens?",
        "Each token activates the top-k highest-scoring routed SwiGLU experts plus a sigmoid-gated shared expert, regularized by a load-balancing auxiliary loss.",
        "Sparse Mixture-of-Experts runs all 256 experts densely on every token and averages them with uniform static weights.",
    ),
    (
        "What is the difference between pre-training and post-training?",
        "Pre-training learns next-token continuation from unlabeled corpora, whereas post-training applies SFT and DPO to produce concise, aligned assistant answers.",
        "Chapter 1 (Pass 3): Foundations of Causal Language Modeling. During training pass 3 we observe general prose continuations.",
    ),
    (
        "Explain partial Rotary Position Embeddings in Qwen4.",
        "Partial RoPE rotates only the first quarter of each head's channels with position-dependent cosine and sine frequencies while leaving the rest unchanged.",
        "Partial RoPE adds fixed absolute learned position vectors to every token embedding at the bottom of the network only.",
    ),
    (
        "What is Direct Preference Optimization?",
        "DPO maximizes the log-likelihood margin between chosen and rejected responses normalized against a frozen reference policy scaled by beta.",
        "DPO trains a separate critic network with Monte Carlo rollouts and unclipped policy gradients over unlabeled documents.",
    ),
    (
        "How do we prevent routing collapse in Sparse MoE layers?",
        "We penalize the dot product between per-expert token dispatch fractions and mean router probabilities so no small subset monopolizes routing.",
        "Routing collapse is prevented by freezing the router linear layer at initialization and never updating routing logits.",
    ),
    (
        "Why exclude normalization weights from AdamW weight decay?",
        "Decoupled weight decay targets 2D projection matrices; shrinking 1D RMSNorm scales or embeddings distorts feature magnitudes and rare tokens.",
        "Weight decay should be set to a large value on all RMSNorm weights and biases so activations shrink to zero.",
    ),
)


def _render_default_corpus_text() -> str:
    blocks: list[str] = []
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


def ensure_default_sft_dataset(workspace: WorkspacePaths) -> Path:
    """Create ./datasets/posttrain/sft.jsonl with starter ChatML dialogues if absent."""
    workspace.ensure_base_dirs()
    sft_path = workspace.posttrain_datasets_dir / "sft.jsonl"
    if not sft_path.is_file():
        lines = [json.dumps({"messages": [{"role": role, "content": content} for role, content in turns]}) for turns in _DEFAULT_SFT_DIALOGUES]
        sft_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sft_path


def ensure_default_dpo_dataset(workspace: WorkspacePaths) -> Path:
    """Create ./datasets/posttrain/dpo.jsonl with starter preference pairs if absent."""
    workspace.ensure_base_dirs()
    dpo_path = workspace.posttrain_datasets_dir / "dpo.jsonl"
    if not dpo_path.is_file():
        lines = [json.dumps({"prompt": prompt, "chosen": chosen, "rejected": rejected}) for prompt, chosen, rejected in _DEFAULT_DPO_PAIRS]
        dpo_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dpo_path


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


def resolve_posttrain_dataset_file(
    workspace: WorkspacePaths,
    stage: Literal["sft", "dpo"],
    explicit_path: Path | None = None,
) -> Path:
    """Resolve an explicit JSONL dataset path or provision the default ./datasets/posttrain/<stage>.jsonl."""
    workspace.ensure_base_dirs()
    if explicit_path is not None:
        resolved = explicit_path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Post-training {stage.upper()} dataset file does not exist: {resolved}")
        if resolved.stat().st_size == 0:
            raise ValueError(f"Post-training {stage.upper()} dataset file is empty: {resolved}")
        return resolved
    if stage == "sft":
        return ensure_default_sft_dataset(workspace)
    return ensure_default_dpo_dataset(workspace)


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


def encode_chat_supervised(
    messages: Sequence[tuple[str, str]],
    tokenizer: Qwen4Tokenizer,
    max_seq_len: int,
) -> tuple[list[int], list[int]]:
    """Encode ChatML turns while masking all non-assistant tokens (and headers) to -100."""
    if max_seq_len < 4:
        raise ValueError(f"Post-training requires max_seq_len >= 4, got {max_seq_len}.")
    if not messages:
        raise ValueError("Chat example must contain at least one turn.")
    if not any(role == "assistant" and content.strip() for role, content in messages):
        raise ValueError("Chat example must include at least one non-empty assistant turn.")

    input_ids: list[int] = []
    labels: list[int] = []
    newline_ids = tokenizer.encode("\n", add_eos=False)

    for role, content in messages:
        header_ids = [tokenizer.im_start_token_id] + tokenizer.encode(f"{role}\n", add_eos=False)
        body_ids = tokenizer.encode(content, add_eos=False) + [tokenizer.im_end_token_id]

        input_ids.extend(header_ids)
        labels.extend([-100] * len(header_ids))

        input_ids.extend(body_ids)
        if role == "assistant":
            labels.extend(body_ids)
        else:
            labels.extend([-100] * len(body_ids))

        input_ids.extend(newline_ids)
        labels.extend([-100] * len(newline_ids))

    if len(input_ids) > max_seq_len:
        lead_ids = input_ids[:max_seq_len]
        lead_labels = labels[:max_seq_len]
        if any(target != -100 for target in lead_labels[1:]):
            input_ids, labels = lead_ids, lead_labels
        else:
            input_ids = input_ids[-max_seq_len:]
            labels = labels[-max_seq_len:]

    if len(input_ids) < 2 or not any(target != -100 for target in labels[1:]):
        raise ValueError("Encoded chat example contains zero supervised target tokens within max_seq_len.")
    return input_ids, labels


def _parse_sft_record(record: dict[str, Any], line_no: int) -> list[tuple[str, str]]:
    if "messages" in record and isinstance(record["messages"], list):
        turns: list[tuple[str, str]] = []
        for item in record["messages"]:
            if not isinstance(item, dict) or "role" not in item or "content" not in item:
                raise ValueError(f"Invalid SFT message entry on line {line_no}.")
            turns.append((str(item["role"]).strip(), str(item["content"])))
        return turns
    if "prompt" in record and "response" in record:
        return [("user", str(record["prompt"])), ("assistant", str(record["response"]))]
    raise ValueError(f"SFT JSONL line {line_no} must define 'messages' or ('prompt', 'response').")


def _parse_dpo_record(record: dict[str, Any], line_no: int) -> tuple[list[tuple[str, str]], str, str]:
    if "chosen" not in record or "rejected" not in record:
        raise ValueError(f"DPO JSONL line {line_no} must define 'chosen' and 'rejected'.")
    chosen = str(record["chosen"])
    rejected = str(record["rejected"])
    if not chosen.strip() or not rejected.strip():
        raise ValueError(f"DPO JSONL line {line_no} has empty 'chosen' or 'rejected' text.")

    if "messages" in record and isinstance(record["messages"], list):
        context = [(str(item["role"]).strip(), str(item["content"])) for item in record["messages"]]
    elif "prompt" in record:
        context = [("user", str(record["prompt"]))]
    else:
        raise ValueError(f"DPO JSONL line {line_no} must define 'prompt' or 'messages'.")
    return context, chosen, rejected


@dataclass(frozen=True, slots=True)
class SFTBatch:
    """Right-padded ChatML batch with -100 labels on prompts, headers, and padding."""

    input_ids: torch.Tensor
    labels: torch.Tensor
    supervised_tokens: int


class SFTChatDataset(Dataset[tuple[list[int], list[int]]]):
    """Supervised fine-tuning dataset loaded from a JSONL dialogue file."""

    def __init__(self, jsonl_path: Path, tokenizer: Qwen4Tokenizer, seq_len: int) -> None:
        self.pad_token_id = tokenizer.pad_token_id
        examples: list[tuple[list[int], list[int]]] = []
        for line_no, raw_line in enumerate(jsonl_path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            if not isinstance(record, dict):
                raise ValueError(f"Expected JSON object on line {line_no} of {jsonl_path}.")
            turns = _parse_sft_record(record, line_no)
            examples.append(encode_chat_supervised(turns, tokenizer, max_seq_len=seq_len))

        if not examples:
            raise ValueError(f"SFT dataset {jsonl_path} contains zero valid examples.")
        self._examples = examples
        self.total_tokens = sum(len(ids) for ids, _ in examples)

    def __len__(self) -> int:
        return len(self._examples)

    def __getitem__(self, index: int) -> tuple[list[int], list[int]]:
        return self._examples[index]


def _pad_id_label_pairs(
    pairs: Sequence[tuple[list[int], list[int]]],
    *,
    pad_token_id: int,
    target_len: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(ids) for ids, _ in pairs) if target_len is None else target_len
    batch_ids = torch.full((len(pairs), width), pad_token_id, dtype=torch.long)
    batch_labels = torch.full((len(pairs), width), -100, dtype=torch.long)
    for row_idx, (ids, lbls) in enumerate(pairs):
        batch_ids[row_idx, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        batch_labels[row_idx, : len(lbls)] = torch.tensor(lbls, dtype=torch.long)
    return batch_ids, batch_labels


def collate_sft_batch(items: Sequence[tuple[list[int], list[int]]], *, pad_token_id: int) -> SFTBatch:
    input_ids, labels = _pad_id_label_pairs(items, pad_token_id=pad_token_id)
    supervised = int((labels[:, 1:] != -100).sum().item())
    return SFTBatch(input_ids=input_ids, labels=labels, supervised_tokens=supervised)


@dataclass(frozen=True, slots=True)
class DPOBatch:
    """Preference batch with chosen and rejected sequences aligned to a shared width for fused forward passes."""

    chosen_input_ids: torch.Tensor
    chosen_labels: torch.Tensor
    rejected_input_ids: torch.Tensor
    rejected_labels: torch.Tensor


class DPOPreferenceDataset(Dataset[tuple[tuple[list[int], list[int]], tuple[list[int], list[int]]]]):
    """Direct Preference Optimization dataset loaded from a JSONL (prompt, chosen, rejected) file."""

    def __init__(self, jsonl_path: Path, tokenizer: Qwen4Tokenizer, seq_len: int) -> None:
        self.pad_token_id = tokenizer.pad_token_id
        pairs: list[tuple[tuple[list[int], list[int]], tuple[list[int], list[int]]]] = []
        for line_no, raw_line in enumerate(jsonl_path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            if not isinstance(record, dict):
                raise ValueError(f"Expected JSON object on line {line_no} of {jsonl_path}.")
            context_turns, chosen_text, rejected_text = _parse_dpo_record(record, line_no)
            chosen_enc = encode_chat_supervised([*context_turns, ("assistant", chosen_text)], tokenizer, max_seq_len=seq_len)
            rejected_enc = encode_chat_supervised([*context_turns, ("assistant", rejected_text)], tokenizer, max_seq_len=seq_len)
            pairs.append((chosen_enc, rejected_enc))

        if not pairs:
            raise ValueError(f"DPO dataset {jsonl_path} contains zero valid preference pairs.")
        self._pairs = pairs
        self.total_tokens = sum(len(c[0]) + len(r[0]) for c, r in pairs)

    def __len__(self) -> int:
        return len(self._pairs)

    def __getitem__(self, index: int) -> tuple[tuple[list[int], list[int]], tuple[list[int], list[int]]]:
        return self._pairs[index]


def collate_dpo_batch(
    items: Sequence[tuple[tuple[list[int], list[int]], tuple[list[int], list[int]]]],
    *,
    pad_token_id: int,
) -> DPOBatch:
    chosen_list = [pair[0] for pair in items]
    rejected_list = [pair[1] for pair in items]
    shared_width = max(max(len(ids) for ids, _ in chosen_list), max(len(ids) for ids, _ in rejected_list))
    c_ids, c_labels = _pad_id_label_pairs(chosen_list, pad_token_id=pad_token_id, target_len=shared_width)
    r_ids, r_labels = _pad_id_label_pairs(rejected_list, pad_token_id=pad_token_id, target_len=shared_width)
    return DPOBatch(
        chosen_input_ids=c_ids,
        chosen_labels=c_labels,
        rejected_input_ids=r_ids,
        rejected_labels=r_labels,
    )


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


def build_sft_dataloader(
    dataset: SFTChatDataset,
    *,
    batch_size: int,
    seed: int,
    shuffle: bool = True,
) -> DataLoader[tuple[list[int], list[int]]]:
    generator = torch.Generator()
    generator.manual_seed(seed)
    pad_id = dataset.pad_token_id
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        generator=generator,
        collate_fn=lambda batch: collate_sft_batch(batch, pad_token_id=pad_id),
    )


def build_dpo_dataloader(
    dataset: DPOPreferenceDataset,
    *,
    batch_size: int,
    seed: int,
    shuffle: bool = True,
) -> DataLoader[tuple[tuple[list[int], list[int]], tuple[list[int], list[int]]]]:
    generator = torch.Generator()
    generator.manual_seed(seed)
    pad_id = dataset.pad_token_id
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        generator=generator,
        collate_fn=lambda batch: collate_dpo_batch(batch, pad_token_id=pad_id),
    )


def cycle_batches(dataloader: DataLoader[_BatchT]) -> Iterator[_BatchT]:
    """Yield batches indefinitely across epochs for step-counted training loops."""
    while True:
        for batch in dataloader:
            yield batch


def cycle_sft_batches(dataloader: DataLoader[tuple[list[int], list[int]]]) -> Iterator[SFTBatch]:
    while True:
        for batch in dataloader:
            assert isinstance(batch, SFTBatch)
            yield batch


def cycle_dpo_batches(
    dataloader: DataLoader[tuple[tuple[list[int], list[int]], tuple[list[int], list[int]]]],
) -> Iterator[DPOBatch]:
    while True:
        for batch in dataloader:
            assert isinstance(batch, DPOBatch)
            yield batch
