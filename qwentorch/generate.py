"""Stateful autoregressive decoding across GatedDeltaNet, KV/QSA, PLE caches, and optional MTP drafting."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F

from qwentorch.artifacts import LoadedSnapshot, WorkspacePaths, load_run_snapshot
from qwentorch.attention import KVCache
from qwentorch.config import GenerationConfig, resolve_device
from qwentorch.deltanet import DeltaNetCache
from qwentorch.extensions import PLELayerCache
from qwentorch.model import LayerCache, Qwen4HybridCache

ResolvedPromptMode = Literal["raw", "chat"]


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """Detailed generation output and throughput telemetry for CLI and TUI consumers."""

    run_id: str
    stage: str
    mode_used: ResolvedPromptMode
    device: str
    prompt_text: str
    formatted_prompt: str
    generated_text: str
    rendered_output: str
    prompt_token_ids: tuple[int, ...]
    generated_token_ids: tuple[int, ...]
    elapsed_sec: float
    tokens_per_sec: float
    mtp_drafted_tokens: int = 0
    mtp_accepted_tokens: int = 0


def clone_hybrid_cache(cache: Qwen4HybridCache) -> Qwen4HybridCache:
    """Deep-copy all recurrent DeltaNet, full-attention KV, and PLE cache tensors."""
    cloned_layers: list[LayerCache | None] = []
    for entry in cache.layer_caches:
        if entry is None:
            cloned_layers.append(None)
        elif isinstance(entry, DeltaNetCache):
            cloned_layers.append(
                DeltaNetCache(
                    conv_state=entry.conv_state.clone(),
                    recurrent_state=entry.recurrent_state.clone(),
                    seq_len=entry.seq_len,
                )
            )
        else:
            assert isinstance(entry, KVCache)
            cloned_layers.append(
                KVCache(
                    keys=entry.keys.clone(),
                    values=entry.values.clone(),
                    indexer_keys=None if entry.indexer_keys is None else entry.indexer_keys.clone(),
                )
            )

    cloned_ple = {
        layer_idx: PLELayerCache(
            prev_tokens=ple.prev_tokens.clone(),
            conv_state=None if ple.conv_state is None else ple.conv_state.clone(),
        )
        for layer_idx, ple in cache.ple_caches.items()
    }
    return Qwen4HybridCache(layer_caches=cloned_layers, ple_caches=cloned_ple, past_seq_len=cache.past_seq_len)


def sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.95,
    vocab_limit: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Select next token IDs (batch, 1) via greedy argmax or temperature + top-k + nucleus top-p sampling."""
    working = logits.to(torch.float32)
    if vocab_limit is not None and 0 < vocab_limit < working.shape[-1]:
        working = working.clone()
        working[..., vocab_limit:] = float("-inf")

    if temperature == 0.0:
        return working.argmax(dim=-1, keepdim=True)

    scaled = working / temperature
    effective_vocab = scaled.shape[-1] if vocab_limit is None else min(vocab_limit, scaled.shape[-1])

    if 0 < top_k < effective_vocab:
        topk_threshold = torch.topk(scaled, k=top_k, dim=-1).values[..., -1:]
        scaled = scaled.masked_fill(scaled < topk_threshold, float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        # Shift right by one probability mass so at least the highest-probability token is always retained
        cutoff_mask = (cumulative_probs - sorted_probs) >= top_p
        sorted_logits = sorted_logits.masked_fill(cutoff_mask, float("-inf"))
        scaled = torch.empty_like(scaled).scatter(-1, sorted_indices, sorted_logits)

    probs = F.softmax(scaled, dim=-1)
    if generator is not None:
        sampled_cpu = torch.multinomial(probs.cpu(), num_samples=1, generator=generator)
        return sampled_cpu.to(logits.device)
    return torch.multinomial(probs, num_samples=1)


def _resolve_prompt_mode(config: GenerationConfig, stage: str) -> ResolvedPromptMode:
    if config.mode == "auto":
        return "chat" if stage in ("sft", "dpo") else "raw"
    return config.mode


@torch.no_grad()
def generate_from_loaded(
    loaded: LoadedSnapshot,
    config: GenerationConfig,
    *,
    use_cache: bool = True,
    on_token: Callable[[str], None] | None = None,
) -> GenerationResult:
    """Run autoregressive generation against an in-memory LoadedSnapshot."""
    model = loaded.model
    model.eval()
    tokenizer = loaded.tokenizer
    model_config = loaded.model_config
    device = next(model.parameters()).device
    vocab_limit = min(tokenizer.vocab_size, model_config.vocab_size)

    stage = str(loaded.metadata.get("stage", "pretrain"))
    mode_used = _resolve_prompt_mode(config, stage)
    if mode_used == "chat":
        formatted_prompt = tokenizer.format_chat([("user", config.prompt)], add_generation_prompt=True)
        stop_ids = frozenset({tokenizer.eos_token_id, tokenizer.im_end_token_id})
    else:
        formatted_prompt = config.prompt
        stop_ids = frozenset({tokenizer.eos_token_id})

    prompt_ids = tokenizer.encode(formatted_prompt, add_eos=False)
    if not prompt_ids:
        prompt_ids = [tokenizer.eos_token_id]

    max_ctx = model_config.max_position_embeddings
    if len(prompt_ids) >= max_ctx:
        keep_prompt = max(1, max_ctx - config.max_new_tokens)
        prompt_ids = prompt_ids[-keep_prompt:]
    effective_max_new = max(0, min(config.max_new_tokens, max_ctx - len(prompt_ids)))

    cpu_generator: torch.Generator | None = None
    if config.seed is not None:
        cpu_generator = torch.Generator(device="cpu")
        cpu_generator.manual_seed(config.seed)

    generated_ids: list[int] = []
    mtp_drafted = 0
    mtp_accepted = 0
    start_time = time.perf_counter()

    def _emit_token(token_id: int) -> None:
        generated_ids.append(token_id)
        if on_token is not None:
            on_token(tokenizer.decode([token_id], skip_special_tokens=True))

    if effective_max_new > 0 and not use_cache:
        running = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        for _ in range(effective_max_new):
            out = model(running, use_cache=False)
            next_tok = sample_next_token(
                out.logits[:, -1, :],
                temperature=config.temperature,
                top_k=config.top_k,
                top_p=config.top_p,
                vocab_limit=vocab_limit,
                generator=cpu_generator,
            )
            tok_id = int(next_tok.item())
            if tok_id in stop_ids:
                break
            _emit_token(tok_id)
            running = torch.cat((running, next_tok), dim=1)

    elif effective_max_new > 0:
        prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        prefill = model(prompt_tensor, use_cache=True)
        cache = prefill.cache
        assert cache is not None
        pending_logits = prefill.logits[:, -1, :]
        pending_hidden = prefill.last_hidden_state[:, -1:, :]

        can_speculate = bool(config.speculative_mtp and model.mtp_head is not None and config.temperature == 0.0)

        if not can_speculate:
            while len(generated_ids) < effective_max_new:
                next_tok = sample_next_token(
                    pending_logits,
                    temperature=config.temperature,
                    top_k=config.top_k,
                    top_p=config.top_p,
                    vocab_limit=vocab_limit,
                    generator=cpu_generator,
                )
                tok_id = int(next_tok.item())
                if tok_id in stop_ids:
                    break
                _emit_token(tok_id)
                if len(generated_ids) >= effective_max_new:
                    break
                step_out = model(next_tok, cache=cache, use_cache=True)
                assert step_out.cache is not None
                cache = step_out.cache
                pending_logits = step_out.logits[:, -1, :]
        else:
            assert model.mtp_head is not None
            while len(generated_ids) < effective_max_new:
                first_tok = sample_next_token(pending_logits, temperature=0.0, vocab_limit=vocab_limit)
                first_id = int(first_tok.item())
                if first_id in stop_ids:
                    break

                remaining_after_first = effective_max_new - (len(generated_ids) + 1)
                if remaining_after_first <= 0:
                    _emit_token(first_id)
                    break

                base_pos = torch.full((1, 1), cache.past_seq_len - 1, dtype=torch.long, device=device)
                drafted_all = model.mtp_head.draft_tokens(
                    pending_hidden,
                    first_tok,
                    base_pos,
                    model.embed_tokens,
                    model.lm_head,
                    vocab_limit=vocab_limit,
                )
                draft_k = min(int(drafted_all.shape[1]), remaining_after_first)
                drafts = drafted_all[:, :draft_k]
                mtp_drafted += draft_k

                candidate = torch.cat((first_tok, drafts), dim=1)
                trial_cache = clone_hybrid_cache(cache)
                verify_out = model(candidate, cache=trial_cache, use_cache=True)
                assert verify_out.cache is not None

                accepted_k = 0
                hit_stop = False
                mismatch_id: int | None = None
                for idx in range(draft_k):
                    verified_id = int(sample_next_token(verify_out.logits[:, idx, :], temperature=0.0, vocab_limit=vocab_limit).item())
                    draft_id = int(drafts[0, idx].item())
                    if draft_id == verified_id:
                        if draft_id in stop_ids:
                            hit_stop = True
                            break
                        accepted_k += 1
                    else:
                        mismatch_id = verified_id
                        break

                mtp_accepted += accepted_k
                accepted_prefix = candidate[:, : 1 + accepted_k]
                for accepted_id in accepted_prefix[0].tolist():
                    _emit_token(int(accepted_id))

                if hit_stop or len(generated_ids) >= effective_max_new:
                    break

                if accepted_k == draft_k:
                    cache = verify_out.cache
                    pending_logits = verify_out.logits[:, -1, :]
                    pending_hidden = verify_out.last_hidden_state[:, -1:, :]
                else:
                    assert mismatch_id is not None
                    if mismatch_id in stop_ids:
                        break
                    _emit_token(mismatch_id)
                    if len(generated_ids) >= effective_max_new:
                        break
                    bonus_tok = torch.tensor([[mismatch_id]], dtype=torch.long, device=device)
                    advance_chunk = torch.cat((accepted_prefix, bonus_tok), dim=1)
                    advance_out = model(advance_chunk, cache=cache, use_cache=True)
                    assert advance_out.cache is not None
                    cache = advance_out.cache
                    pending_logits = advance_out.logits[:, -1, :]
                    pending_hidden = advance_out.last_hidden_state[:, -1:, :]

    elapsed = max(time.perf_counter() - start_time, 1e-9)
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    rendered = f"{config.prompt}{generated_text}" if mode_used == "raw" else generated_text
    tok_per_sec = float(len(generated_ids)) / elapsed

    return GenerationResult(
        run_id=loaded.run_paths.run_id,
        stage=stage,
        mode_used=mode_used,
        device=str(device),
        prompt_text=config.prompt,
        formatted_prompt=formatted_prompt,
        generated_text=generated_text,
        rendered_output=rendered,
        prompt_token_ids=tuple(prompt_ids),
        generated_token_ids=tuple(generated_ids),
        elapsed_sec=elapsed,
        tokens_per_sec=tok_per_sec,
        mtp_drafted_tokens=mtp_drafted,
        mtp_accepted_tokens=mtp_accepted,
    )


def run_prompt_detailed(config: GenerationConfig, workspace: WorkspacePaths) -> GenerationResult:
    """Resolve snapshot ('latest' or run_id), load onto device, and run stateful completion."""
    device = resolve_device(config.device)
    run_paths = workspace.resolve_run(config.run_selector)
    loaded = load_run_snapshot(run_paths, device=device)
    return generate_from_loaded(loaded, config, use_cache=True)


def run_prompt(config: GenerationConfig, workspace: WorkspacePaths) -> str:
    """Load a saved snapshot from ./models/ and return the rendered completion text."""
    return run_prompt_detailed(config, workspace).rendered_output
