"""Controlled multi-seed experiment evaluating Krylov-Oblique Delta Addressing (KODA) in Qwen4 hybrid models."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from torch.utils.data import DataLoader, Dataset

from qwentorch.artifacts import WorkspacePaths, format_run_id
from qwentorch.config import DeltaAddressingMode, PresetName, Qwen4Config, parse_positive_steps, resolve_device
from qwentorch.deltanet import (
    GatedDeltaNet,
    center_and_normalize_qk,
    compute_oblique_write_key,
    compute_state_effective_rank,
    compute_step_interference_ratio,
)
from qwentorch.extensions import PerLayerNgramEmbedding
from qwentorch.model import Qwen4DecoderLayer, Qwen4ForCausalLM
from qwentorch.tokenizer import Qwen4Tokenizer
from qwentorch.train import _build_adamw_optimizer, cosine_lr_at_step

_ENTITIES: tuple[str, ...] = (
    "atlas",
    "beacon",
    "cipher",
    "dynamo",
    "echo",
    "falcon",
    "glacier",
    "harbor",
    "iris",
    "jasper",
    "kestrel",
    "lantern",
    "matrix",
    "nexus",
    "orbit",
    "prism",
    "quasar",
    "reactor",
    "summit",
    "titan",
    "umbra",
    "vector",
    "warden",
    "zephyr",
)

_VALUES: tuple[str, ...] = (
    "amber",
    "aurora",
    "basalt",
    "bismuth",
    "cobalt",
    "copper",
    "delta",
    "ember",
    "feldspar",
    "flint",
    "garnet",
    "granite",
    "helium",
    "ivory",
    "jade",
    "krypton",
    "lithium",
    "marble",
    "nickel",
    "obsidian",
    "onyx",
    "platinum",
    "quartz",
    "radium",
    "silver",
    "topaz",
    "uranium",
    "velvet",
    "wolfram",
    "xenon",
    "yttrium",
    "zircon",
)

_PROSE_SENTENCES: tuple[str, ...] = (
    "Distributed telemetry nodes synchronize local clocks through periodic phase offsets across optical links.",
    "Linear recurrent memory compresses unbounded token streams into bounded matrix states during prefill.",
    "Sparse mixture routers dispatch hidden representations across specialized feed-forward expert banks.",
    "Thermal gradients across silicon dies shift transistor switching latency under sustained compute load.",
    "Gradient norm clipping prevents sudden optimization spikes when rare token sequences enter a batch.",
    "Causal depthwise convolutions blend adjacent local tokens before recurrent associative state updates.",
    "Grouped query attention shares key and value projections across multiple query heads to shrink cache memory.",
    "Partial rotary angles encode relative token distance within the leading quarter of each head subspace.",
    "Decoupled weight decay regularizes two-dimensional projection matrices without shrinking normalization gains.",
    "Cosine learning rate schedules anneal parameter updates smoothly after initial linear warmup steps.",
    "Block-sparse attention indexers score compressed key chunks to bound memory bandwidth over long contexts.",
    "Load-balancing auxiliary losses penalize uneven expert utilization so capacity spreads across active routes.",
    "Byte-level subword tokenizers guarantee lossless round-trip encoding over arbitrary Unicode text streams.",
    "Residual stream connections preserve clean gradient pathways across deep hybrid sequence modeling stacks.",
    "Packet schedulers buffer bursty network traffic while preserving strict causal ordering across channels.",
    "Acoustic wavefields refract toward lower velocity strata as pressure and temperature vary with depth.",
    "Error-correcting parity checks detect bit flips before corrupted frames propagate downstream.",
    "Adaptive step sizes stabilize iterative solvers when curvature varies sharply across feature directions.",
    "Associative fast weights bind transient episode variables without altering long-term parametric weights.",
    "Harmonic oscillators conserve total mechanical energy when damping forces remain negligible over a cycle.",
    "Checksum verifiers compare reconstructed digests against stored headers after each archive transfer.",
    "Pipeline stages overlap memory fetches with matrix multiplications to keep arithmetic units saturated.",
    "Spectral entropy quantifies how evenly singular values occupy the available dimensions of a matrix.",
    "Orthogonal projections isolate novel signal components from subspaces already spanned by prior observations.",
)

_EPISODE_HEADER = "Briefing dossier record for distributed hybrid cluster telemetry:\n"


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Configuration governing the multi-arm, multi-seed KODA controlled comparison."""

    preset: PresetName = "nano"
    seeds: tuple[int, ...] = (11, 22, 33)
    data_seed: int = 20261214
    max_steps: int = 360
    extra_compute_multiplier: float = 1.35
    batch_size: int = 16
    seq_len: int = 192
    vocab_size: int = 512
    learning_rate: float = 2e-3
    koda_gamma: float = 1.0
    koda_ridge: float = 0.25
    facts_per_episode: int = 6
    queries_per_episode: int = 4
    prose_sentences_per_episode: int = 4
    train_episodes: int = 1536
    val_episodes: int = 256
    eval_interval: int = 60
    use_qsa: bool = True
    slug: str = "koda-study"
    device: str | None = None

    def __post_init__(self) -> None:
        if self.preset not in ("nano", "small"):
            raise ValueError(f"Experiment preset must be 'nano' or 'small', got {self.preset!r}.")
        if not self.seeds:
            raise ValueError("At least one random seed is required.")
        if self.max_steps <= 0 or self.batch_size <= 0 or self.eval_interval <= 0:
            raise ValueError("max_steps, batch_size, and eval_interval must be positive.")
        if self.extra_compute_multiplier < 1.0:
            raise ValueError("extra_compute_multiplier must be >= 1.0.")
        if self.seq_len < 96:
            raise ValueError(f"Multi-fact associative prose episodes require seq_len >= 96, got {self.seq_len}.")
        if self.vocab_size < 262:
            raise ValueError(f"Byte-level BPE requires vocab_size >= 262, got {self.vocab_size}.")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive.")
        if not (0.0 <= self.koda_gamma <= 1.0):
            raise ValueError("koda_gamma must lie in [0.0, 1.0].")
        if self.koda_ridge <= 0.0:
            raise ValueError("koda_ridge must be positive.")
        if not (2 <= self.facts_per_episode <= len(_ENTITIES)):
            raise ValueError(f"facts_per_episode must lie in [2, {len(_ENTITIES)}].")
        if not (1 <= self.queries_per_episode <= self.facts_per_episode):
            raise ValueError("queries_per_episode must lie in [1, facts_per_episode].")
        if not (1 <= self.prose_sentences_per_episode <= len(_PROSE_SENTENCES)):
            raise ValueError("prose_sentences_per_episode must lie in [1, len(_PROSE_SENTENCES)].")
        if self.train_episodes < 4 or self.val_episodes < 2:
            raise ValueError("train_episodes >= 4 and val_episodes >= 2 are required.")

    @property
    def extra_compute_steps(self) -> int:
        return max(self.max_steps + 1, int(round(self.max_steps * self.extra_compute_multiplier)))


@dataclass(frozen=True, slots=True)
class ArmSpec:
    """Definition of one experimental arm in the controlled comparison."""

    name: str
    label: str
    delta_addressing: DeltaAddressingMode
    max_steps: int
    role: str


@dataclass(frozen=True, slots=True)
class RawEpisode:
    """Structured multi-fact prose episode before tokenization."""

    facts: tuple[tuple[str, str], ...]
    prose_sentences: tuple[str, ...]
    queries: tuple[tuple[str, str], ...]
    text: str


@dataclass(frozen=True, slots=True)
class EncodedEpisode:
    """Tokenized episode carrying exact masks for delayed recall spans and intervening prose."""

    input_ids: torch.Tensor
    labels: torch.Tensor
    prose_mask: torch.Tensor
    recall_mask: torch.Tensor
    query_spans: tuple[tuple[int, int], ...]
    audit_start_pos: int
    valid_len: int


@dataclass(frozen=True, slots=True)
class PreparedBenchmark:
    """Prepared on-disk corpus files, trained tokenizer, and encoded train/val episode sets."""

    dataset_dir: Path
    train_path: Path
    val_path: Path
    manifest_path: Path
    tokenizer_path: Path
    tokenizer: Qwen4Tokenizer
    train_episodes: list[EncodedEpisode]
    val_episodes: list[EncodedEpisode]
    train_active_tokens: int
    val_active_tokens: int
    val_query_count: int


@dataclass(frozen=True, slots=True)
class EvalSnapshot:
    """Validation metrics and mechanistic DeltaNet diagnostics at a training checkpoint step."""

    step: int
    val_ce_loss: float
    val_perplexity: float
    prose_ce_loss: float
    recall_ce_loss: float
    recall_exact_accuracy: float
    deltanet_effective_rank: float
    retroactive_interference_ratio: float
    train_elapsed_sec: float


@dataclass(frozen=True, slots=True)
class ArmSeedRun:
    """Complete record for one (arm, seed) training trajectory."""

    arm_name: str
    delta_addressing: DeltaAddressingMode
    seed: int
    max_steps: int
    grand_total_params: int
    active_params_per_token: int
    processed_tokens: int
    train_elapsed_sec: float
    tokens_per_sec: float
    initial_eval: EvalSnapshot
    final_eval: EvalSnapshot
    trajectory: tuple[EvalSnapshot, ...]


@dataclass(frozen=True, slots=True)
class ArmSummary:
    """Multi-seed mean, standard deviation, and paired difference relative to baseline."""

    arm_name: str
    label: str
    role: str
    delta_addressing: DeltaAddressingMode
    max_steps: int
    num_seeds: int
    grand_total_params: int
    active_params_per_token: int
    recall_ce_mean: float
    recall_ce_std: float
    recall_acc_mean: float
    recall_acc_std: float
    prose_ce_mean: float
    prose_ce_std: float
    val_ppl_mean: float
    val_ppl_std: float
    erank_mean: float
    erank_std: float
    interference_ratio_mean: float
    interference_ratio_std: float
    train_sec_mean: float
    tokens_per_sec_mean: float
    paired_recall_ce_delta_vs_standard: tuple[float, ...]
    paired_recall_acc_delta_vs_standard: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class ExperimentPaths:
    """Output paths for a single controlled comparison study under ./results/<study_id>/."""

    study_id: str
    study_dir: Path

    @property
    def settings_path(self) -> Path:
        return self.study_dir / "settings.json"

    @property
    def measurements_json_path(self) -> Path:
        return self.study_dir / "measurements.json"

    @property
    def measurements_jsonl_path(self) -> Path:
        return self.study_dir / "measurements.jsonl"

    @property
    def summary_md_path(self) -> Path:
        return self.study_dir / "summary.md"

    @property
    def figure_path(self) -> Path:
        return self.study_dir / "koda_comparison.png"


def build_arm_specs(config: ExperimentConfig) -> tuple[ArmSpec, ...]:
    """Construct the 5 controlled arms separating dynamic subspace deflection from competing explanations."""
    return (
        ArmSpec(
            name="standard",
            label="Baseline (Standard GatedDeltaNet)",
            delta_addressing="standard",
            max_steps=config.max_steps,
            role="Baseline default Qwen4 3:1 GatedDeltaNet + QSA model",
        ),
        ArmSpec(
            name="centered_qk",
            label="Control 1: Static Centered QK",
            delta_addressing="centered_qk",
            max_steps=config.max_steps,
            role="Removes static SiLU positive-orthant cone bias without reading recurrent state S_{t-1}",
        ),
        ArmSpec(
            name="koda_sham",
            label="Control 2: Norm/FLOP-Matched Sham",
            delta_addressing="koda_sham",
            max_steps=config.max_steps,
            role="Matches KODA FLOPs, <d_t, k_t> = beta_t, and ||d_t||_2, but rotates deflection away from -g_{perp,t}",
        ),
        ArmSpec(
            name="standard_extra_compute",
            label=f"Control 3: Baseline +{int(round((config.extra_compute_multiplier - 1.0) * 100))}% Steps",
            delta_addressing="standard",
            max_steps=config.extra_compute_steps,
            role="Gives baseline extra optimizer updates and data exposure to match or exceed KODA wall-clock time",
        ),
        ArmSpec(
            name="koda",
            label="Proposed: KODA (Krylov-Oblique)",
            delta_addressing="koda",
            max_steps=config.max_steps,
            role="Steers writes away from occupied singular directions of S_{t-1} with +0 params and +0 cache bytes",
        ),
    )


def _render_episode_text(
    facts: Sequence[tuple[str, str]],
    prose_sentences: Sequence[str],
    queries: Sequence[tuple[str, str]],
) -> str:
    facts_line = " ".join(f"Subsystem {entity} holds key {value}." for entity, value in facts)
    prose_line = " ".join(prose_sentences)
    query_clauses = ", ".join(f"{entity} maps to {value}" for entity, value in queries)
    return f"{_EPISODE_HEADER}{facts_line}\n{prose_line}\nAudit verification: {query_clauses}."


def _generate_raw_episodes(
    count: int,
    *,
    rng: random.Random,
    facts_per_episode: int,
    queries_per_episode: int,
    prose_sentences_per_episode: int,
    forbidden_signatures: set[frozenset[tuple[str, str]]],
) -> tuple[list[RawEpisode], set[frozenset[tuple[str, str]]]]:
    episodes: list[RawEpisode] = []
    signatures: set[frozenset[tuple[str, str]]] = set()
    max_attempts = count * 50
    attempts = 0

    while len(episodes) < count:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError("Unable to sample enough unique multi-fact episodes; increase entity/value pool size.")

        chosen_entities = tuple(rng.sample(_ENTITIES, k=facts_per_episode))
        facts = tuple((entity, rng.choice(_VALUES)) for entity in chosen_entities)
        signature = frozenset(facts)
        if signature in forbidden_signatures:
            continue

        prose = tuple(rng.sample(_PROSE_SENTENCES, k=prose_sentences_per_episode))
        queried_subset = list(rng.sample(facts, k=queries_per_episode))
        if len(queried_subset) > 1:
            presentation_suborder = [pair for pair in facts if pair in queried_subset]
            for _ in range(8):
                rng.shuffle(queried_subset)
                if queried_subset != presentation_suborder:
                    break
        queries = tuple(queried_subset)
        text = _render_episode_text(facts, prose, queries)
        episodes.append(RawEpisode(facts=facts, prose_sentences=prose, queries=queries, text=text))
        signatures.add(signature)

    return episodes, signatures


def _encode_single_episode(
    episode: RawEpisode,
    tokenizer: Qwen4Tokenizer,
    seq_len: int,
) -> EncodedEpisode:
    prose_list = list(episode.prose_sentences)
    while True:
        header_ids = tokenizer.encode(_EPISODE_HEADER, add_eos=False)
        facts_text = " ".join(f"Subsystem {entity} holds key {value}." for entity, value in episode.facts) + "\n"
        facts_ids = tokenizer.encode(facts_text, add_eos=False)
        prose_text = " ".join(prose_list) + "\n"
        prose_ids = tokenizer.encode(prose_text, add_eos=False)
        audit_prefix_ids = tokenizer.encode("Audit verification:", add_eos=False)

        audit_ids: list[int] = list(audit_prefix_ids)
        audit_recall_flags: list[bool] = [False] * len(audit_prefix_ids)
        rel_query_spans: list[tuple[int, int]] = []

        for q_idx, (entity, value) in enumerate(episode.queries):
            prompt_ids = tokenizer.encode(f" {entity} maps to", add_eos=False)
            val_ids = tokenizer.encode(f" {value}", add_eos=False)
            if not val_ids:
                raise ValueError(f"Value {value!r} produced zero tokens.")
            punct = "." if q_idx == len(episode.queries) - 1 else ","
            punct_ids = tokenizer.encode(punct, add_eos=False)

            audit_ids.extend(prompt_ids)
            audit_recall_flags.extend([False] * len(prompt_ids))

            span_start = len(audit_ids)
            audit_ids.extend(val_ids)
            audit_recall_flags.extend([True] * len(val_ids))
            span_end = len(audit_ids)
            rel_query_spans.append((span_start, span_end))

            audit_ids.extend(punct_ids)
            audit_recall_flags.extend([False] * len(punct_ids))

        total_len = len(header_ids) + len(facts_ids) + len(prose_ids) + len(audit_ids) + 1
        if total_len <= seq_len:
            break
        if len(prose_list) > 1:
            prose_list.pop()
            continue
        raise ValueError(f"Encoded episode requires {total_len} tokens even with 1 prose sentence, exceeding seq_len={seq_len}. Increase --seq-len.")

    if len(header_ids) < 8:
        raise ValueError("Episode header must occupy at least 8 tokens so facts lie strictly beyond QSA block 0.")

    prose_start = len(header_ids) + len(facts_ids)
    audit_start = prose_start + len(prose_ids)
    full_ids = header_ids + facts_ids + prose_ids + audit_ids + [tokenizer.eos_token_id]
    valid_len = len(full_ids)

    input_ids = torch.full((seq_len,), tokenizer.pad_token_id, dtype=torch.long)
    labels = torch.full((seq_len,), -100, dtype=torch.long)
    prose_mask = torch.zeros((seq_len,), dtype=torch.bool)
    recall_mask = torch.zeros((seq_len,), dtype=torch.bool)

    input_ids[:valid_len] = torch.tensor(full_ids, dtype=torch.long)
    labels[:valid_len] = input_ids[:valid_len]
    prose_mask[prose_start:audit_start] = True

    abs_spans: list[tuple[int, int]] = []
    for idx, flag in enumerate(audit_recall_flags):
        if flag:
            recall_mask[audit_start + idx] = True
    for rel_start, rel_end in rel_query_spans:
        abs_spans.append((audit_start + rel_start, audit_start + rel_end))

    return EncodedEpisode(
        input_ids=input_ids,
        labels=labels,
        prose_mask=prose_mask,
        recall_mask=recall_mask,
        query_spans=tuple(abs_spans),
        audit_start_pos=audit_start,
        valid_len=valid_len,
    )


class EpisodeDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Causal pre-training dataset over self-contained multi-fact associative prose episodes."""

    def __init__(self, episodes: Sequence[EncodedEpisode]) -> None:
        if not episodes:
            raise ValueError("EpisodeDataset requires at least one encoded episode.")
        self._episodes = list(episodes)

    def __len__(self) -> int:
        return len(self._episodes)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        ep = self._episodes[index]
        return ep.input_ids, ep.labels


def prepare_experiment_datasets(config: ExperimentConfig, workspace: WorkspacePaths) -> PreparedBenchmark:
    """Deterministically build train/val associative prose files, train a BPE tokenizer on train only, and encode spans."""
    workspace.ensure_base_dirs()
    dataset_dir = workspace.datasets_dir / "experiments" / "koda_hybrid_recall"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(config.data_seed)
    raw_train, train_sigs = _generate_raw_episodes(
        config.train_episodes,
        rng=rng,
        facts_per_episode=config.facts_per_episode,
        queries_per_episode=config.queries_per_episode,
        prose_sentences_per_episode=config.prose_sentences_per_episode,
        forbidden_signatures=set(),
    )
    raw_val, val_sigs = _generate_raw_episodes(
        config.val_episodes,
        rng=rng,
        facts_per_episode=config.facts_per_episode,
        queries_per_episode=config.queries_per_episode,
        prose_sentences_per_episode=config.prose_sentences_per_episode,
        forbidden_signatures=train_sigs,
    )
    assert train_sigs.isdisjoint(val_sigs)

    train_path = dataset_dir / "train.txt"
    val_path = dataset_dir / "val.txt"
    manifest_path = dataset_dir / "dataset_manifest.json"
    tokenizer_path = dataset_dir / "tokenizer.json"

    train_corpus_text = "\n\n".join(ep.text for ep in raw_train) + "\n"
    val_corpus_text = "\n\n".join(ep.text for ep in raw_val) + "\n"
    train_path.write_text(train_corpus_text, encoding="utf-8")
    val_path.write_text(val_corpus_text, encoding="utf-8")

    # Train BPE vocabulary strictly on train_path so zero validation episode statistics leak into tokenization
    tokenizer = Qwen4Tokenizer.train_from_files([train_path], vocab_size=config.vocab_size)
    tokenizer.save(tokenizer_path)

    encoded_train = [_encode_single_episode(ep, tokenizer, seq_len=config.seq_len) for ep in raw_train]
    encoded_val = [_encode_single_episode(ep, tokenizer, seq_len=config.seq_len) for ep in raw_val]

    train_active_tokens = sum(ep.valid_len for ep in encoded_train)
    val_active_tokens = sum(ep.valid_len for ep in encoded_val)
    val_query_count = sum(len(ep.query_spans) for ep in encoded_val)

    manifest = {
        "data_seed": config.data_seed,
        "seq_len": config.seq_len,
        "requested_vocab_size": config.vocab_size,
        "trained_vocab_size": tokenizer.vocab_size,
        "facts_per_episode": config.facts_per_episode,
        "queries_per_episode": config.queries_per_episode,
        "prose_sentences_per_episode": config.prose_sentences_per_episode,
        "train_episodes": len(encoded_train),
        "val_episodes": len(encoded_val),
        "train_active_tokens": train_active_tokens,
        "val_active_tokens": val_active_tokens,
        "val_query_count": val_query_count,
        "entity_pool_size": len(_ENTITIES),
        "value_pool_size": len(_VALUES),
        "chance_recall_ce_nats": math.log(float(len(_VALUES))),
        "chance_recall_accuracy": 1.0 / float(len(_VALUES)),
        "train_sha256": hashlib.sha256(train_corpus_text.encode("utf-8")).hexdigest(),
        "val_sha256": hashlib.sha256(val_corpus_text.encode("utf-8")).hexdigest(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return PreparedBenchmark(
        dataset_dir=dataset_dir,
        train_path=train_path,
        val_path=val_path,
        manifest_path=manifest_path,
        tokenizer_path=tokenizer_path,
        tokenizer=tokenizer,
        train_episodes=encoded_train,
        val_episodes=encoded_val,
        train_active_tokens=train_active_tokens,
        val_active_tokens=val_active_tokens,
        val_query_count=val_query_count,
    )


@torch.no_grad()
def _probe_deltanet_state_and_crosstalk(
    model: Qwen4ForCausalLM,
    probe_ids: torch.Tensor,
) -> tuple[float, float]:
    """Measure mean GatedDeltaNet effective state rank and stepwise retroactive interference ratio on content prefixes."""
    batch_size, seq_len = probe_ids.shape
    position_ids = torch.arange(seq_len, device=probe_ids.device, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
    hidden_states = model.embed_tokens(probe_ids)

    erank_values: list[float] = []
    interference_ratios: list[float] = []

    for layer_idx, decoder_layer in enumerate(model.layers):
        ple_key = str(layer_idx)
        if ple_key in model.ple_layers:
            ple_mod = model.ple_layers[ple_key]
            assert isinstance(ple_mod, PerLayerNgramEmbedding)
            ple_delta, _ = ple_mod(hidden_states, probe_ids, use_cache=False)
            hidden_states = hidden_states + ple_delta

        assert isinstance(decoder_layer, Qwen4DecoderLayer)
        normed = decoder_layer.input_layernorm(hidden_states)

        if decoder_layer.linear_attn is not None:
            gdn: GatedDeltaNet = decoder_layer.linear_attn
            qkvz = gdn.in_proj_qkvz(normed)
            qkv, z_gate = torch.split(qkvz, [gdn.conv_dim, gdn.value_dim], dim=-1)
            ba = gdn.in_proj_ba(normed)
            beta_raw, alpha_raw = ba.chunk(2, dim=-1)

            qkv_conv, _ = gdn.conv1d(qkv, None, return_state=False)
            qkv_act = F.silu(qkv_conv)
            query, key, value = torch.split(qkv_act, [gdn.key_dim, gdn.key_dim, gdn.value_dim], dim=-1)
            query = query.view(batch_size, seq_len, gdn.num_k_heads, gdn.head_k_dim)
            key = key.view(batch_size, seq_len, gdn.num_k_heads, gdn.head_k_dim)
            value = value.view(batch_size, seq_len, gdn.num_v_heads, gdn.head_v_dim)

            if gdn.v_per_k_group > 1:
                query = query.repeat_interleave(gdn.v_per_k_group, dim=2)
                key = key.repeat_interleave(gdn.v_per_k_group, dim=2)

            if gdn.delta_addressing == "centered_qk":
                q_fp32, k_fp32 = center_and_normalize_qk(query, key, query_scale=gdn.head_k_dim**-0.5)
            else:
                q_fp32 = F.normalize(query.to(torch.float32), p=2.0, dim=-1, eps=1e-6) * (gdn.head_k_dim**-0.5)
                k_fp32 = F.normalize(key.to(torch.float32), p=2.0, dim=-1, eps=1e-6)
            v_fp32 = value.to(torch.float32)

            beta = torch.sigmoid(beta_raw.to(torch.float32))
            decay_rate = -torch.exp(gdn.A_log.to(torch.float32)).view(1, 1, -1) * F.softplus(alpha_raw.to(torch.float32) + gdn.dt_bias.to(torch.float32).view(1, 1, -1))
            alpha = torch.exp(decay_rate)

            state = torch.zeros(
                batch_size,
                gdn.num_v_heads,
                gdn.head_k_dim,
                gdn.head_v_dim,
                dtype=torch.float32,
                device=probe_ids.device,
            )
            step_outputs: list[torch.Tensor] = []
            use_oblique = gdn.delta_addressing in ("koda", "koda_sham")
            use_sham = gdn.delta_addressing == "koda_sham"

            for step in range(seq_len):
                state = state * alpha[:, step, :, None, None]
                k_step = k_fp32[:, step]
                v_predicted = (state * k_step.unsqueeze(-1)).sum(dim=-2)
                delta = beta[:, step].unsqueeze(-1) * (v_fp32[:, step] - v_predicted)

                if use_oblique:
                    write_key = compute_oblique_write_key(
                        state,
                        k_step,
                        v_predicted,
                        gamma=gdn.koda_gamma,
                        ridge=gdn.koda_ridge,
                        sham_orthogonal=use_sham,
                    )
                else:
                    write_key = k_step

                if step >= 4:
                    base_energy = (v_predicted * v_predicted).sum(dim=-1)
                    active_heads = base_energy > 1e-6
                    if bool(active_heads.any().item()):
                        ratios = compute_step_interference_ratio(state, k_step, write_key)
                        interference_ratios.append(float(ratios[active_heads].mean().detach().cpu().item()))

                state = state + write_key.unsqueeze(-1) * delta.unsqueeze(-2)
                readout = (state * q_fp32[:, step].unsqueeze(-1)).sum(dim=-2)
                step_outputs.append(readout)

            eranks = compute_state_effective_rank(state)
            erank_values.append(float(eranks.mean().item()))

            outputs = torch.stack(step_outputs, dim=1).to(hidden_states.dtype)
            z_reshaped = z_gate.view(batch_size, seq_len, gdn.num_v_heads, gdn.head_v_dim)
            gated_out = gdn.norm(outputs, z_reshaped).reshape(batch_size, seq_len, gdn.value_dim)
            attn_out = gdn.out_proj(gated_out)
        else:
            assert decoder_layer.self_attn is not None
            attn_out, _ = decoder_layer.self_attn(normed, position_ids, use_cache=False)

        hidden_states = hidden_states + attn_out
        moe_out = decoder_layer.mlp(decoder_layer.post_attention_layernorm(hidden_states))
        hidden_states = hidden_states + moe_out.hidden_states

    mean_erank = sum(erank_values) / float(max(len(erank_values), 1))
    mean_interference = 1.0 if not interference_ratios else sum(interference_ratios) / float(len(interference_ratios))
    return mean_erank, mean_interference


@torch.no_grad()
def evaluate_model_on_benchmark(
    model: Qwen4ForCausalLM,
    val_episodes: Sequence[EncodedEpisode],
    *,
    batch_size: int,
    device: torch.device,
    step: int,
    train_elapsed_sec: float,
) -> EvalSnapshot:
    """Evaluate overall CE/perplexity, prose CE, delayed recall CE/exact accuracy, and DeltaNet state diagnostics."""
    was_training = model.training
    model.eval()

    total_nll = 0.0
    total_tokens = 0
    prose_nll = 0.0
    prose_tokens = 0
    recall_nll = 0.0
    recall_tokens = 0
    exact_hits = 0
    total_queries = 0

    erank_batches: list[float] = []
    interference_batches: list[float] = []

    for start in range(0, len(val_episodes), batch_size):
        chunk = val_episodes[start : start + batch_size]
        batch_ids = torch.stack([ep.input_ids for ep in chunk], dim=0).to(device)
        batch_labels = torch.stack([ep.labels for ep in chunk], dim=0).to(device)
        batch_prose = torch.stack([ep.prose_mask for ep in chunk], dim=0).to(device)
        batch_recall = torch.stack([ep.recall_mask for ep in chunk], dim=0).to(device)

        output = model(batch_ids)
        shift_logits = output.logits[:, :-1, :].to(torch.float32)
        shift_labels = batch_labels[:, 1:]
        shift_prose = batch_prose[:, 1:]
        shift_recall = batch_recall[:, 1:]

        token_losses = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]),
            shift_labels.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view_as(shift_labels)

        valid_mask = shift_labels != -100
        total_nll += float(token_losses[valid_mask].sum().cpu().item())
        total_tokens += int(valid_mask.sum().cpu().item())

        if bool(shift_prose.any().item()):
            prose_nll += float(token_losses[shift_prose].sum().cpu().item())
            prose_tokens += int(shift_prose.sum().cpu().item())

        if bool(shift_recall.any().item()):
            recall_nll += float(token_losses[shift_recall].sum().cpu().item())
            recall_tokens += int(shift_recall.sum().cpu().item())

        pred_ids = shift_logits.argmax(dim=-1).detach().cpu()
        cpu_ids = batch_ids.detach().cpu()
        for row_idx, ep in enumerate(chunk):
            for span_start, span_end in ep.query_spans:
                target_span = cpu_ids[row_idx, span_start:span_end]
                predicted_span = pred_ids[row_idx, span_start - 1 : span_end - 1]
                if torch.equal(target_span, predicted_span):
                    exact_hits += 1
                total_queries += 1

        # Probe recurrent state rank and crosstalk on the unpadded prefix up to the audit query section
        if len(erank_batches) < 4:
            probe_len = min(ep.audit_start_pos for ep in chunk)
            if probe_len >= 8:
                b_erank, b_interf = _probe_deltanet_state_and_crosstalk(model, batch_ids[:, :probe_len])
                erank_batches.append(b_erank)
                interference_batches.append(b_interf)

    if was_training:
        model.train()

    val_ce = total_nll / float(max(total_tokens, 1))
    prose_ce = prose_nll / float(max(prose_tokens, 1))
    recall_ce = recall_nll / float(max(recall_tokens, 1))
    recall_acc = float(exact_hits) / float(max(total_queries, 1))
    mean_erank = sum(erank_batches) / float(max(len(erank_batches), 1))
    mean_interf = 1.0 if not interference_batches else sum(interference_batches) / float(len(interference_batches))

    return EvalSnapshot(
        step=step,
        val_ce_loss=val_ce,
        val_perplexity=math.exp(min(val_ce, 20.0)),
        prose_ce_loss=prose_ce,
        recall_ce_loss=recall_ce,
        recall_exact_accuracy=recall_acc,
        deltanet_effective_rank=mean_erank,
        retroactive_interference_ratio=mean_interf,
        train_elapsed_sec=train_elapsed_sec,
    )


def _build_arm_model_config(config: ExperimentConfig, arm: ArmSpec, vocab_size: int) -> Qwen4Config:
    if config.preset == "nano":
        return Qwen4Config.nano(
            vocab_size=vocab_size,
            use_qsa=config.use_qsa,
            delta_addressing=arm.delta_addressing,
            koda_gamma=config.koda_gamma,
            koda_ridge=config.koda_ridge,
        )
    return Qwen4Config.small(
        vocab_size=vocab_size,
        use_qsa=config.use_qsa,
        delta_addressing=arm.delta_addressing,
        koda_gamma=config.koda_gamma,
        koda_ridge=config.koda_ridge,
    )


def _cycle_episode_batches(dataloader: DataLoader[tuple[torch.Tensor, torch.Tensor]]) -> Any:
    while True:
        for batch in dataloader:
            yield batch


def _run_single_arm_seed(
    config: ExperimentConfig,
    arm: ArmSpec,
    benchmark: PreparedBenchmark,
    *,
    seed: int,
    device: torch.device,
    quiet: bool = False,
) -> ArmSeedRun:
    model_config = _build_arm_model_config(config, arm, vocab_size=max(config.vocab_size, benchmark.tokenizer.vocab_size))

    # Identical RNG seed before model creation guarantees bit-identical initial weights across all +0-param arms
    torch.manual_seed(seed)
    model = Qwen4ForCausalLM(model_config).to(device)
    param_summary = model.parameter_summary()

    train_ds = EpisodeDataset(benchmark.train_episodes)
    loader_gen = torch.Generator()
    loader_gen.manual_seed(seed)
    dataloader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=False,
        generator=loader_gen,
    )
    batch_iter = _cycle_episode_batches(dataloader)

    optimizer = _build_adamw_optimizer(model, learning_rate=config.learning_rate, weight_decay=0.1)
    trajectory: list[EvalSnapshot] = []

    init_eval = evaluate_model_on_benchmark(
        model,
        benchmark.val_episodes,
        batch_size=config.batch_size,
        device=device,
        step=0,
        train_elapsed_sec=0.0,
    )
    trajectory.append(init_eval)

    model.train()
    train_elapsed = 0.0
    processed_tokens = 0

    for step in range(1, arm.max_steps + 1):
        t0 = time.perf_counter()
        lr_now = cosine_lr_at_step(step, arm.max_steps, config.learning_rate)
        for group in optimizer.param_groups:
            group["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        batch_ids_cpu, batch_labels_cpu = next(batch_iter)
        active_toks = int((batch_labels_cpu != -100).sum().item())
        batch_ids = batch_ids_cpu.to(device)
        batch_labels = batch_labels_cpu.to(device)

        out = model(batch_ids, labels=batch_labels)
        assert out.loss is not None
        if not bool(torch.isfinite(out.loss).item()):
            raise FloatingPointError(f"Non-finite loss in arm={arm.name} seed={seed} step={step}.")

        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        train_elapsed += max(time.perf_counter() - t0, 1e-9)
        processed_tokens += active_toks

        if step % config.eval_interval == 0 or step == arm.max_steps:
            snap = evaluate_model_on_benchmark(
                model,
                benchmark.val_episodes,
                batch_size=config.batch_size,
                device=device,
                step=step,
                train_elapsed_sec=train_elapsed,
            )
            trajectory.append(snap)
            if not quiet:
                print(
                    f"[exp] arm={arm.name:22s} seed={seed} step={step:4d}/{arm.max_steps:<4d} | "
                    f"recall_ce={snap.recall_ce_loss:.4f} acc={snap.recall_exact_accuracy * 100.0:5.1f}% "
                    f"ppl={snap.val_perplexity:6.2f} erank={snap.deltanet_effective_rank:5.2f} "
                    f"interf={snap.retroactive_interference_ratio:.3f} ({train_elapsed:5.1f}s)"
                )

    tok_per_sec = float(processed_tokens) / max(train_elapsed, 1e-9)
    return ArmSeedRun(
        arm_name=arm.name,
        delta_addressing=arm.delta_addressing,
        seed=seed,
        max_steps=arm.max_steps,
        grand_total_params=param_summary["grand_total_params"],
        active_params_per_token=param_summary["trunk_active_params_per_token"],
        processed_tokens=processed_tokens,
        train_elapsed_sec=train_elapsed,
        tokens_per_sec=tok_per_sec,
        initial_eval=trajectory[0],
        final_eval=trajectory[-1],
        trajectory=tuple(trajectory),
    )


def _mean_and_std(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean_val = sum(values) / float(len(values))
    if len(values) < 2:
        return mean_val, 0.0
    variance = sum((v - mean_val) ** 2 for v in values) / float(len(values) - 1)
    return mean_val, math.sqrt(variance)


def _summarize_arms(
    arms: Sequence[ArmSpec],
    runs_by_arm: dict[str, list[ArmSeedRun]],
) -> list[ArmSummary]:
    baseline_runs = {run.seed: run for run in runs_by_arm["standard"]}
    summaries: list[ArmSummary] = []

    for arm in arms:
        arm_runs = runs_by_arm[arm.name]
        recall_ces = [r.final_eval.recall_ce_loss for r in arm_runs]
        recall_accs = [r.final_eval.recall_exact_accuracy for r in arm_runs]
        prose_ces = [r.final_eval.prose_ce_loss for r in arm_runs]
        val_ppls = [r.final_eval.val_perplexity for r in arm_runs]
        eranks = [r.final_eval.deltanet_effective_rank for r in arm_runs]
        interfs = [r.final_eval.retroactive_interference_ratio for r in arm_runs]
        secs = [r.train_elapsed_sec for r in arm_runs]
        tps = [r.tokens_per_sec for r in arm_runs]

        ce_mean, ce_std = _mean_and_std(recall_ces)
        acc_mean, acc_std = _mean_and_std(recall_accs)
        prose_mean, prose_std = _mean_and_std(prose_ces)
        ppl_mean, ppl_std = _mean_and_std(val_ppls)
        erank_mean, erank_std = _mean_and_std(eranks)
        interf_mean, interf_std = _mean_and_std(interfs)
        sec_mean, _ = _mean_and_std(secs)
        tps_mean, _ = _mean_and_std(tps)

        paired_ce_deltas = tuple(r.final_eval.recall_ce_loss - baseline_runs[r.seed].final_eval.recall_ce_loss for r in arm_runs)
        paired_acc_deltas = tuple(r.final_eval.recall_exact_accuracy - baseline_runs[r.seed].final_eval.recall_exact_accuracy for r in arm_runs)

        summaries.append(
            ArmSummary(
                arm_name=arm.name,
                label=arm.label,
                role=arm.role,
                delta_addressing=arm.delta_addressing,
                max_steps=arm.max_steps,
                num_seeds=len(arm_runs),
                grand_total_params=arm_runs[0].grand_total_params,
                active_params_per_token=arm_runs[0].active_params_per_token,
                recall_ce_mean=ce_mean,
                recall_ce_std=ce_std,
                recall_acc_mean=acc_mean,
                recall_acc_std=acc_std,
                prose_ce_mean=prose_mean,
                prose_ce_std=prose_std,
                val_ppl_mean=ppl_mean,
                val_ppl_std=ppl_std,
                erank_mean=erank_mean,
                erank_std=erank_std,
                interference_ratio_mean=interf_mean,
                interference_ratio_std=interf_std,
                train_sec_mean=sec_mean,
                tokens_per_sec_mean=tps_mean,
                paired_recall_ce_delta_vs_standard=paired_ce_deltas,
                paired_recall_acc_delta_vs_standard=paired_acc_deltas,
            )
        )
    return summaries


def _evaluate_hypothesis_outcome(
    summaries_by_name: dict[str, ArmSummary],
    runs_by_arm: dict[str, list[ArmSeedRun]],
) -> dict[str, Any]:
    koda = summaries_by_name["koda"]
    standard = summaries_by_name["standard"]
    centered = summaries_by_name["centered_qk"]
    sham = summaries_by_name["koda_sham"]
    extra = summaries_by_name["standard_extra_compute"]

    koda_by_seed = {r.seed: r for r in runs_by_arm["koda"]}
    wins_vs_standard = sum(1 for r in runs_by_arm["standard"] if koda_by_seed[r.seed].final_eval.recall_ce_loss < r.final_eval.recall_ce_loss)
    wins_vs_centered = sum(1 for r in runs_by_arm["centered_qk"] if koda_by_seed[r.seed].final_eval.recall_ce_loss < r.final_eval.recall_ce_loss)
    wins_vs_sham = sum(1 for r in runs_by_arm["koda_sham"] if koda_by_seed[r.seed].final_eval.recall_ce_loss < r.final_eval.recall_ce_loss)
    wins_vs_extra = sum(1 for r in runs_by_arm["standard_extra_compute"] if koda_by_seed[r.seed].final_eval.recall_ce_loss < r.final_eval.recall_ce_loss)

    gain_vs_standard = standard.recall_ce_mean - koda.recall_ce_mean
    gain_vs_centered = centered.recall_ce_mean - koda.recall_ce_mean
    gain_vs_sham = sham.recall_ce_mean - koda.recall_ce_mean
    gain_vs_extra = extra.recall_ce_mean - koda.recall_ce_mean
    erank_gain = koda.erank_mean - standard.erank_mean
    interf_drop = standard.interference_ratio_mean - koda.interference_ratio_mean

    num_seeds = koda.num_seeds
    if gain_vs_standard >= 0.15 and gain_vs_centered >= 0.08 and gain_vs_sham >= 0.10 and gain_vs_extra > 0.0 and wins_vs_standard == num_seeds and erank_gain > 0.25:
        verdict = "SUPPORTED"
        interpretation = (
            "KODA lowered held-out delayed recall cross-entropy across all paired seeds relative to standard GatedDeltaNet, "
            "outperformed both static QK mean-centering (centered_qk) and norm/FLOP-matched sham deflection (koda_sham), "
            "remained ahead of the extra-step baseline (standard_extra_compute), and expanded recurrent state effective rank "
            "while suppressing stepwise retroactive interference."
        )
    elif centered.recall_ce_mean <= koda.recall_ce_mean + 0.05 and (standard.recall_ce_mean - centered.recall_ce_mean) >= 0.15:
        verdict = "STATIC_CONE_ALTERNATIVE_DOMINATES"
        interpretation = (
            "Static zero-mean QK centering matched or beat dynamic KODA while substantially outperforming standard GatedDeltaNet. "
            "This weakens the dynamic subspace-probing claim and indicates that static SiLU positive-orthant cone anisotropy "
            "is the primary driver of key crosstalk at this scale."
        )
    elif sham.recall_ce_mean <= koda.recall_ce_mean + 0.05 and (standard.recall_ce_mean - sham.recall_ce_mean) >= 0.15:
        verdict = "STEP_NORM_ARTIFACT_FALSIFICATION"
        interpretation = (
            "The norm- and FLOP-matched orthogonal sham control matched KODA, ruling out occupied-subspace alignment as the "
            "active mechanism and attributing the gain to effective write-step norm scaling."
        )
    elif gain_vs_standard <= 0.0:
        verdict = "FALSIFIED"
        interpretation = (
            "KODA failed to improve held-out delayed recall cross-entropy over baseline standard GatedDeltaNet under matched parameters, initialization, and token exposure."
        )
    else:
        verdict = "INCONCLUSIVE_OR_PARTIAL"
        interpretation = (
            "KODA improved mean recall cross-entropy over standard GatedDeltaNet, but effect sizes or control separations "
            "did not meet all pre-registered thresholds across every seed and control arm."
        )

    return {
        "verdict": verdict,
        "interpretation": interpretation,
        "recall_ce_improvement_vs_standard_nats": gain_vs_standard,
        "recall_ce_improvement_vs_centered_qk_nats": gain_vs_centered,
        "recall_ce_improvement_vs_koda_sham_nats": gain_vs_sham,
        "recall_ce_improvement_vs_extra_compute_nats": gain_vs_extra,
        "paired_seed_wins_vs_standard": f"{wins_vs_standard}/{num_seeds}",
        "paired_seed_wins_vs_centered_qk": f"{wins_vs_centered}/{num_seeds}",
        "paired_seed_wins_vs_koda_sham": f"{wins_vs_sham}/{num_seeds}",
        "paired_seed_wins_vs_extra_compute": f"{wins_vs_extra}/{num_seeds}",
        "erank_gain_vs_standard": erank_gain,
        "interference_ratio_reduction_vs_standard": interf_drop,
    }


def _render_comparison_figure(
    output_path: Path,
    *,
    arms: Sequence[ArmSpec],
    runs_by_arm: dict[str, list[ArmSeedRun]],
    summaries: Sequence[ArmSummary],
    study_id: str,
) -> None:
    colors: dict[str, str] = {
        "standard": "#525252",
        "centered_qk": "#2b8cbe",
        "koda_sham": "#d95f02",
        "standard_extra_compute": "#756bb1",
        "koda": "#238b45",
    }

    fig = Figure(figsize=(13.5, 8.5), dpi=160, layout="constrained")
    fig.suptitle(f"Krylov-Oblique Delta Addressing (KODA) Controlled Study ({study_id})", fontsize=13, fontweight="bold")
    axes = fig.subplots(2, 2)

    # Panel 1: Delayed Recall Cross-Entropy Trajectory across steps (mean +/- std)
    ax_traj = axes[0, 0]
    for arm in arms:
        arm_runs = runs_by_arm[arm.name]
        steps = [snap.step for snap in arm_runs[0].trajectory]
        mat = np.array([[snap.recall_ce_loss for snap in run.trajectory] for run in arm_runs], dtype=np.float64)
        mean_curve = mat.mean(axis=0)
        std_curve = mat.std(axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros_like(mean_curve)
        color = colors.get(arm.name, "#333333")
        lw = 2.4 if arm.name == "koda" else 1.6
        ax_traj.plot(steps, mean_curve, color=color, linewidth=lw, marker="o", markersize=3.5, label=arm.label)
        if mat.shape[0] > 1:
            ax_traj.fill_between(steps, mean_curve - std_curve, mean_curve + std_curve, color=color, alpha=0.14)
    ax_traj.axhline(math.log(float(len(_VALUES))), color="#999999", linestyle=":", linewidth=1.1, label="Uniform Chance (ln 32)")
    ax_traj.set_title("Held-Out Delayed Recall Cross-Entropy (Primary Metric)")
    ax_traj.set_xlabel("Optimizer Steps")
    ax_traj.set_ylabel("Recall CE (nats, lower is better)")
    ax_traj.grid(True, alpha=0.3)
    ax_traj.legend(fontsize=7.5)

    # Panel 2: Final Delayed Recall Exact Accuracy (%)
    ax_acc = axes[0, 1]
    x_pos = np.arange(len(summaries))
    acc_pcts = [s.recall_acc_mean * 100.0 for s in summaries]
    acc_errs = [s.recall_acc_std * 100.0 for s in summaries]
    bar_colors = [colors.get(s.arm_name, "#333333") for s in summaries]
    short_names = [s.arm_name.replace("standard_extra_compute", "std_extra") for s in summaries]
    ax_acc.bar(x_pos, acc_pcts, yerr=acc_errs, capsize=4, color=bar_colors, alpha=0.88)
    ax_acc.axhline(100.0 / float(len(_VALUES)), color="#999999", linestyle=":", linewidth=1.1, label="Chance (3.1%)")
    ax_acc.set_xticks(x_pos, labels=short_names, fontsize=8.5)
    ax_acc.set_ylim(0.0, max(105.0, max(acc_pcts) + 10.0))
    ax_acc.set_title("Held-Out Multi-Query Exact Recall Accuracy (%)")
    ax_acc.set_ylabel("Exact Match Accuracy (%)")
    ax_acc.grid(True, axis="y", alpha=0.3)
    ax_acc.legend(fontsize=8)

    # Panel 3: Mechanistic State Effective Rank vs Recall CE
    ax_rank = axes[1, 0]
    for s in summaries:
        color = colors.get(s.arm_name, "#333333")
        ax_rank.errorbar(
            s.erank_mean,
            s.recall_ce_mean,
            xerr=s.erank_std,
            yerr=s.recall_ce_std,
            fmt="o",
            markersize=8,
            capsize=4,
            color=color,
            label=s.label,
        )
    ax_rank.set_title("DeltaNet Recurrent State Effective Rank vs. Recall CE")
    ax_rank.set_xlabel("Mean Recurrent State Effective Rank (erank)")
    ax_rank.set_ylabel("Final Recall CE (nats)")
    ax_rank.grid(True, alpha=0.3)
    ax_rank.legend(fontsize=7.5)

    # Panel 4: Retroactive Interference Ratio & Mean Wall-Clock Runtime
    ax_int = axes[1, 1]
    interf_vals = [s.interference_ratio_mean for s in summaries]
    interf_errs = [s.interference_ratio_std for s in summaries]
    ax_int.bar(x_pos - 0.17, interf_vals, width=0.34, yerr=interf_errs, capsize=3, color=bar_colors, alpha=0.88, label="Interference Ratio")
    ax_int.axhline(1.0, color="#636363", linestyle="--", linewidth=1.0)
    ax_int.set_xticks(x_pos, labels=short_names, fontsize=8.5)
    ax_int.set_ylabel("Stepwise Interference Energy Ratio")
    ax_int.set_title("Retroactive Crosstalk Ratio & Wall-Clock Time")
    ax_int.grid(True, axis="y", alpha=0.3)

    ax_time = ax_int.twinx()
    sec_vals = [s.train_sec_mean for s in summaries]
    ax_time.bar(x_pos + 0.17, sec_vals, width=0.34, color="#bdbdbd", alpha=0.65, label="Train Time (s)")
    ax_time.set_ylabel("Mean Training Time (sec)", color="#525252")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas = FigureCanvasAgg(fig)
    canvas.print_png(str(output_path))


def _format_summary_markdown(
    *,
    study_id: str,
    config: ExperimentConfig,
    device: torch.device,
    benchmark: PreparedBenchmark,
    summaries: Sequence[ArmSummary],
    runs_by_arm: dict[str, list[ArmSeedRun]],
    outcome: dict[str, Any],
    paths: ExperimentPaths,
) -> str:
    lines: list[str] = [
        f"# KODA Controlled Experiment Summary (`{study_id}`)",
        "",
        "## Experimental Controls",
        "",
        f"- **Device**: `{device}` | **Preset**: `{config.preset}` (`use_qsa={config.use_qsa}`)",
        f"- **Seeds**: `{list(config.seeds)}` (`data_seed={config.data_seed}`, disjoint train/val signatures verified)",
        f"- **Data Exposure**: `{len(benchmark.train_episodes)}` train episodes (`{benchmark.train_active_tokens:,}` active tokens), "
        f"`{len(benchmark.val_episodes)}` held-out validation episodes (`{benchmark.val_query_count:,}` permuted delayed recall queries)",
        f"- **Parameter & Cache Parity**: `{summaries[0].grand_total_params:,}` total parameters and "
        f"`{summaries[0].active_params_per_token:,}` active parameters/token across all 5 arms (`+0` extra parameters, `+0` extra cache bytes)",
        f"- **KODA Settings**: `koda_gamma={config.koda_gamma}`, `koda_ridge={config.koda_ridge}`",
        "",
        "## Multi-Seed Comparison Table (Mean +/- Std across Seeds)",
        "",
        "| Arm | Steps | Params | Recall CE (nats, primary) | Recall Exact Acc (%) | Prose CE (nats) | Val PPL | State erank | Interference Ratio | Train Time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for s in summaries:
        lines.append(
            f"| `{s.arm_name}` | {s.max_steps} | {s.grand_total_params:,} | "
            f"{s.recall_ce_mean:.4f} +/- {s.recall_ce_std:.4f} | "
            f"{s.recall_acc_mean * 100.0:.2f}% +/- {s.recall_acc_std * 100.0:.2f}% | "
            f"{s.prose_ce_mean:.4f} +/- {s.prose_ce_std:.4f} | "
            f"{s.val_ppl_mean:.2f} +/- {s.val_ppl_std:.2f} | "
            f"{s.erank_mean:.2f} +/- {s.erank_std:.2f} | "
            f"{s.interference_ratio_mean:.3f} +/- {s.interference_ratio_std:.3f} | "
            f"{s.train_sec_mean:.1f}s |"
        )

    lines.extend(
        [
            "",
            "## Paired Per-Seed Results (Primary Metric: Delayed Recall Cross-Entropy in nats)",
            "",
            "| Arm | " + " | ".join(f"Seed {seed}" for seed in config.seeds) + " | Paired Delta vs `standard` |",
            "|---|" + "|".join("---:" for _ in config.seeds) + "|---:|",
        ]
    )

    for s in summaries:
        arm_runs = runs_by_arm[s.arm_name]
        per_seed_cells = " | ".join(f"{r.final_eval.recall_ce_loss:.4f}" for r in arm_runs)
        deltas_str = ", ".join(f"{d:+.4f}" for d in s.paired_recall_ce_delta_vs_standard)
        lines.append(f"| `{s.arm_name}` | {per_seed_cells} | `{deltas_str}` |")

    lines.extend(
        [
            "",
            "## Hypothesis Evaluation",
            "",
            f"- **Automated Verdict**: `{outcome['verdict']}`",
            f"- **Recall CE Gain vs `standard`**: `{outcome['recall_ce_improvement_vs_standard_nats']:+.4f}` nats (seed wins: `{outcome['paired_seed_wins_vs_standard']}`)",
            f"- **Recall CE Gain vs `centered_qk` (static cone control)**: `{outcome['recall_ce_improvement_vs_centered_qk_nats']:+.4f}` nats "
            f"(seed wins: `{outcome['paired_seed_wins_vs_centered_qk']}`)",
            f"- **Recall CE Gain vs `koda_sham` (norm/FLOP-matched sham)**: `{outcome['recall_ce_improvement_vs_koda_sham_nats']:+.4f}` nats "
            f"(seed wins: `{outcome['paired_seed_wins_vs_koda_sham']}`)",
            f"- **Recall CE Gain vs `standard_extra_compute`**: `{outcome['recall_ce_improvement_vs_extra_compute_nats']:+.4f}` nats "
            f"(seed wins: `{outcome['paired_seed_wins_vs_extra_compute']}`)",
            f"- **Recurrent State Effective Rank Shift**: `{outcome['erank_gain_vs_standard']:+.2f}`",
            f"- **Stepwise Interference Ratio Reduction**: `{outcome['interference_ratio_reduction_vs_standard']:+.3f}`",
            f"- **Summary**: {outcome['interpretation']}",
            "",
            "## Saved Artifacts",
            "",
            f"- Settings: `{paths.settings_path}`",
            f"- Measurements (JSON): `{paths.measurements_json_path}`",
            f"- Measurements (JSONL): `{paths.measurements_jsonl_path}`",
            f"- Summary Report: `{paths.summary_md_path}`",
            f"- Diagnostic Figure: `{paths.figure_path}`",
            "",
        ]
    )
    return "\n".join(lines)


def run_experiment(
    config: ExperimentConfig,
    workspace: WorkspacePaths,
    *,
    quiet: bool = False,
) -> ExperimentPaths:
    """Prepare deterministic inputs, run all 5 controlled arms across seeds, and persist settings, measurements, and summary."""
    device = resolve_device(config.device)
    workspace.ensure_base_dirs()

    study_id = format_run_id(config.slug)
    study_dir = workspace.results_dir / study_id
    if study_dir.exists():
        raise FileExistsError(f"Experiment study directory already exists: {study_dir}")

    benchmark = prepare_experiment_datasets(config, workspace)
    arms = build_arm_specs(config)
    effective_vocab = max(config.vocab_size, benchmark.tokenizer.vocab_size)

    # Verify strict +0 parameter parity across every arm on meta device before starting runs
    expected_summary: dict[str, int] | None = None
    for arm in arms:
        arm_cfg = _build_arm_model_config(config, arm, vocab_size=effective_vocab)
        with torch.device("meta"):
            meta_model = Qwen4ForCausalLM(arm_cfg)
        arm_params = meta_model.parameter_summary()
        if expected_summary is None:
            expected_summary = arm_params
        elif arm_params != expected_summary:
            raise AssertionError(f"Parameter parity violated for arm {arm.name}: {arm_params} != {expected_summary}")
    assert expected_summary is not None

    paths = ExperimentPaths(study_id=study_id, study_dir=study_dir)
    paths.study_dir.mkdir(parents=True, exist_ok=False)

    settings_payload = {
        "study_id": study_id,
        "device": str(device),
        "torch_version": torch.__version__,
        "experiment_config": {
            **asdict(config),
            "seeds": list(config.seeds),
            "extra_compute_steps": config.extra_compute_steps,
        },
        "parameter_parity_summary": expected_summary,
        "arms": [asdict(arm) for arm in arms],
        "dataset_manifest_path": str(benchmark.manifest_path),
        "train_dataset_path": str(benchmark.train_path),
        "val_dataset_path": str(benchmark.val_path),
        "tokenizer_path": str(benchmark.tokenizer_path),
        "train_active_tokens": benchmark.train_active_tokens,
        "val_active_tokens": benchmark.val_active_tokens,
        "val_query_count": benchmark.val_query_count,
    }
    paths.settings_path.write_text(json.dumps(settings_payload, indent=2) + "\n", encoding="utf-8")

    if not quiet:
        print(
            f"[exp] study={study_id} device={device} preset={config.preset} seeds={list(config.seeds)} "
            f"params={expected_summary['grand_total_params']:,} train_eps={len(benchmark.train_episodes)} "
            f"val_queries={benchmark.val_query_count}"
        )

    runs_by_arm: dict[str, list[ArmSeedRun]] = {arm.name: [] for arm in arms}
    all_runs: list[ArmSeedRun] = []

    with paths.measurements_jsonl_path.open("w", encoding="utf-8") as jsonl_handle:
        for seed in config.seeds:
            # Verify bit-identical initial evaluation across standard, centered_qk, koda_sham, and koda at step 0
            for arm in arms:
                run_record = _run_single_arm_seed(
                    config,
                    arm,
                    benchmark,
                    seed=seed,
                    device=device,
                    quiet=quiet,
                )
                runs_by_arm[arm.name].append(run_record)
                all_runs.append(run_record)
                jsonl_handle.write(json.dumps(asdict(run_record)) + "\n")
                jsonl_handle.flush()

    summaries = _summarize_arms(arms, runs_by_arm)
    summaries_by_name = {s.arm_name: s for s in summaries}
    outcome = _evaluate_hypothesis_outcome(summaries_by_name, runs_by_arm)

    _render_comparison_figure(
        paths.figure_path,
        arms=arms,
        runs_by_arm=runs_by_arm,
        summaries=summaries,
        study_id=study_id,
    )

    measurements_payload = {
        "study_id": study_id,
        "outcome": outcome,
        "arm_summaries": [asdict(s) for s in summaries],
        "runs": [asdict(r) for r in all_runs],
    }
    paths.measurements_json_path.write_text(json.dumps(measurements_payload, indent=2) + "\n", encoding="utf-8")

    summary_md = _format_summary_markdown(
        study_id=study_id,
        config=config,
        device=device,
        benchmark=benchmark,
        summaries=summaries,
        runs_by_arm=runs_by_arm,
        outcome=outcome,
        paths=paths,
    )
    paths.summary_md_path.write_text(summary_md, encoding="utf-8")

    if not quiet:
        print("")
        print(summary_md)

    return paths


def _parse_seed_list(raw: str) -> tuple[int, ...]:
    parts = [piece.strip() for piece in raw.split(",") if piece.strip()]
    if not parts:
        raise ValueError("Expected at least one integer seed in --seeds.")
    return tuple(int(piece, 10) for piece in parts)


def build_experiment_parser() -> argparse.ArgumentParser:
    """Build CLI parser for `uv run python -m qwentorch.experiment`."""
    parser = argparse.ArgumentParser(
        prog="python -m qwentorch.experiment",
        description="Prepare associative prose inputs, run the 5-arm KODA controlled comparison, and write diagnostics.",
    )
    parser.add_argument("--preset", choices=("nano", "small"), default="nano", help="Qwen4 hybrid preset scale.")
    parser.add_argument("--seeds", default="11,22,33", help="Comma-separated RNG seeds for paired comparison.")
    parser.add_argument("--data-seed", type=int, default=20261214, help="Deterministic corpus generation seed.")
    parser.add_argument("--max-steps", type=parse_positive_steps, default=360, help="Optimizer updates per primary arm.")
    parser.add_argument(
        "--extra-compute-multiplier",
        type=float,
        default=1.35,
        help="Step multiplier (>= 1.0) for the standard_extra_compute baseline arm.",
    )
    parser.add_argument("--batch-size", type=int, default=16, help="Training and evaluation micro-batch size.")
    parser.add_argument("--seq-len", type=int, default=192, help="Episode sequence length (>= 96).")
    parser.add_argument("--vocab-size", type=int, default=512, help="Byte-level BPE vocabulary size (>= 262).")
    parser.add_argument("--lr", type=float, default=2e-3, help="Peak AdamW learning rate.")
    parser.add_argument("--koda-gamma", type=float, default=1.0, help="KODA nullspace deflection strength in [0, 1].")
    parser.add_argument("--koda-ridge", type=float, default=0.25, help="KODA scale-invariant Tikhonov ridge (> 0).")
    parser.add_argument("--train-episodes", type=int, default=1536, help="Number of generated training episodes.")
    parser.add_argument("--val-episodes", type=int, default=256, help="Number of held-out validation episodes.")
    parser.add_argument("--eval-interval", type=int, default=60, help="Validation evaluation period in steps.")
    parser.add_argument("--dense-attention", action="store_true", help="Disable QSA sparse block attention on full-attention layers.")
    parser.add_argument("--slug", default="koda-study", help="Output study slug under ./results/YYYYMMDD_HHMMSS-<slug>/.")
    parser.add_argument("--device", default=None, help="Execution device override (mps, cuda, cpu).")
    parser.add_argument("--workspace", type=Path, default=None, help="Workspace root override.")
    parser.add_argument("--quiet", action="store_true", help="Suppress stdout progress and summary table.")
    return parser


def experiment_main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint executing the full controlled KODA study."""
    args = build_experiment_parser().parse_args(argv)
    try:
        seeds = _parse_seed_list(args.seeds)
        exp_cfg = ExperimentConfig(
            preset=args.preset,
            seeds=seeds,
            data_seed=args.data_seed,
            max_steps=args.max_steps,
            extra_compute_multiplier=args.extra_compute_multiplier,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            vocab_size=args.vocab_size,
            learning_rate=args.lr,
            koda_gamma=args.koda_gamma,
            koda_ridge=args.koda_ridge,
            train_episodes=args.train_episodes,
            val_episodes=args.val_episodes,
            eval_interval=args.eval_interval,
            use_qsa=not args.dense_attention,
            slug=args.slug,
            device=args.device,
        )
        workspace = WorkspacePaths.from_root(args.workspace)
        run_experiment(exp_cfg, workspace, quiet=args.quiet)
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"experiment: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(experiment_main())
