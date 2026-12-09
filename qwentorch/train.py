"""Pre-training (Phase 2) and post-training (Phase 4) execution pipelines."""

from __future__ import annotations

import math
import time

import torch
import torch.nn as nn

from qwentorch.artifacts import (
    RunPaths,
    StepMetrics,
    WorkspacePaths,
    append_step_metric,
    load_run_snapshot,
    render_training_charts,
    save_run_snapshot,
    write_run_summary,
)
from qwentorch.config import Qwen4Config, TrainConfig, resolve_device
from qwentorch.data import (
    CausalPretrainDataset,
    build_pretrain_dataloader,
    cycle_batches,
    resolve_pretrain_corpus_files,
    tokenize_corpus_files,
)
from qwentorch.model import Qwen4ForCausalLM
from qwentorch.tokenizer import Qwen4Tokenizer


def cosine_lr_at_step(step: int, max_steps: int, peak_lr: float, min_lr_ratio: float = 0.1) -> float:
    """Linear warmup followed by cosine decay down to min_lr_ratio * peak_lr (1-indexed step)."""
    if max_steps <= 1:
        return peak_lr
    warmup_steps = min(20, max(1, max_steps // 10))
    if step <= warmup_steps:
        return peak_lr * (float(step) / float(warmup_steps))
    if step >= max_steps:
        return peak_lr * min_lr_ratio

    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay)


def _build_adamw_optimizer(model: Qwen4ForCausalLM, learning_rate: float, weight_decay: float = 0.1) -> torch.optim.AdamW:
    embedding_param_ids = {id(module.weight) for module in model.modules() if isinstance(module, nn.Embedding)}
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    seen: set[int] = set()

    for param in model.parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if param.ndim >= 2 and id(param) not in embedding_param_ids:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8)


def run_training(config: TrainConfig, workspace: WorkspacePaths, *, quiet: bool = False) -> RunPaths:
    """Execute a pre-training run and persist ./models/<run_id>/ snapshot + ./results/<run_id>/ plots."""
    if config.stage != "pretrain":
        raise NotImplementedError(f"Post-training stage {config.stage!r} is scheduled for Phase 4.")

    device = resolve_device(config.device)
    if config.preset == "qwen4_35b_a3b" and device.type != "meta":
        raise ValueError("Preset 'qwen4_35b_a3b' (~34.7B trunk parameters) exceeds single-workstation training memory. Use '--preset nano' or '--preset small' for local training.")

    torch.manual_seed(config.seed)
    workspace.ensure_base_dirs()
    corpus_files = resolve_pretrain_corpus_files(workspace, config.dataset_path)

    if config.base_run is not None:
        base_paths = workspace.resolve_run(config.base_run)
        loaded = load_run_snapshot(base_paths, device=device)
        model_config = loaded.model_config
        tokenizer = loaded.tokenizer
        model = loaded.model
    else:
        model_config = Qwen4Config.from_preset(
            config.preset,
            use_vision=config.use_vision,
            use_qsa=config.use_qsa,
            use_ngram_ple=config.use_ngram_ple,
            use_mtp=config.use_mtp,
        )
        tokenizer = Qwen4Tokenizer.train_from_files(corpus_files, vocab_size=model_config.vocab_size)
        model = Qwen4ForCausalLM(model_config).to(device)

    token_stream = tokenize_corpus_files(corpus_files, tokenizer)
    dataset = CausalPretrainDataset(token_stream, seq_len=config.seq_len)
    dataloader = build_pretrain_dataloader(dataset, batch_size=config.batch_size, seed=config.seed, shuffle=True)
    batch_iterator = cycle_batches(dataloader)

    # Create run directories only after dataset and model initialization succeed
    run_paths = workspace.create_run(config.slug)
    optimizer = _build_adamw_optimizer(model, learning_rate=config.learning_rate)
    model.train()

    param_summary = model.parameter_summary()
    if not quiet:
        print(
            f"[train] run={run_paths.run_id} stage={config.stage} preset={config.preset} device={device} "
            f"params={param_summary['grand_total_params']:,} active={param_summary['trunk_active_params_per_token']:,} "
            f"tokens={int(token_stream.numel()):,} windows={len(dataset)}"
        )

    cumulative_expert_counts = torch.zeros(
        model_config.num_hidden_layers,
        model_config.num_experts,
        dtype=torch.long,
    )
    metrics_history: list[StepMetrics] = []
    log_interval = max(1, config.max_steps // 10)
    run_start = time.perf_counter()

    for step in range(1, config.max_steps + 1):
        step_start = time.perf_counter()
        lr_now = cosine_lr_at_step(step, config.max_steps, config.learning_rate)
        for group in optimizer.param_groups:
            group["lr"] = lr_now

        batch_ids = next(batch_iterator).to(device)
        optimizer.zero_grad(set_to_none=True)
        output = model(batch_ids, labels=batch_ids)

        assert output.loss is not None and output.ce_loss is not None
        if not bool(torch.isfinite(output.loss).item()):
            raise FloatingPointError(f"Non-finite loss encountered at step {step}: {output.loss.detach().cpu().item()}")

        output.loss.backward()
        grad_norm_tensor = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        step_elapsed = max(time.perf_counter() - step_start, 1e-9)
        total_elapsed = time.perf_counter() - run_start
        ce_val = float(output.ce_loss.detach().cpu().item())
        total_val = float(output.loss.detach().cpu().item())
        aux_val = float(output.router_aux_loss.detach().cpu().item())
        mtp_val = None if output.mtp_loss is None else float(output.mtp_loss.detach().cpu().item())
        ppl_val = math.exp(min(ce_val, 20.0))
        grad_norm_val = float(grad_norm_tensor.detach().cpu().item())
        tok_per_sec = float(batch_ids.numel()) / step_elapsed

        cumulative_expert_counts += output.expert_counts.detach().cpu().to(torch.long)

        metric = StepMetrics(
            step=step,
            total_loss=total_val,
            ce_loss=ce_val,
            perplexity=ppl_val,
            router_aux_loss=aux_val,
            mtp_loss=mtp_val,
            learning_rate=lr_now,
            grad_norm=grad_norm_val,
            tokens_per_sec=tok_per_sec,
            elapsed_sec=total_elapsed,
        )
        metrics_history.append(metric)
        append_step_metric(run_paths.metrics_path, metric)

        if not quiet and (step == 1 or step % log_interval == 0 or step == config.max_steps):
            print(
                f"[train] step {step:4d}/{config.max_steps} | ce={ce_val:.4f} ppl={ppl_val:7.2f} "
                f"aux={aux_val:.4f} lr={lr_now:.2e} grad={grad_norm_val:.3f} ({tok_per_sec:,.0f} tok/s)"
            )

    model.eval()
    metadata = save_run_snapshot(
        run_paths,
        model=model,
        model_config=model_config,
        tokenizer=tokenizer,
        train_config=config,
        device=device,
        corpus_files=corpus_files,
        total_corpus_tokens=int(token_stream.numel()),
        metrics=metrics_history,
    )
    chart_paths = render_training_charts(
        run_paths,
        metrics=metrics_history,
        cumulative_expert_counts=cumulative_expert_counts,
        model_config=model_config,
    )
    write_run_summary(
        run_paths,
        metadata=metadata,
        metrics=metrics_history,
        cumulative_expert_counts=cumulative_expert_counts,
        chart_paths=chart_paths,
    )

    if not quiet:
        print(f"[train] snapshot saved -> {run_paths.model_dir}")
        print(f"[train] diagnostics saved -> {run_paths.results_dir}")
    return run_paths
