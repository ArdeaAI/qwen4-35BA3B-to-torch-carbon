"""Pre-training (Phase 2) and post-training SFT / DPO (Phase 4) execution pipelines."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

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
    DPOBatch,
    DPOPreferenceDataset,
    SFTBatch,
    SFTChatDataset,
    build_dpo_dataloader,
    build_pretrain_dataloader,
    build_sft_dataloader,
    cycle_batches,
    cycle_dpo_batches,
    cycle_sft_batches,
    resolve_posttrain_dataset_file,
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


def compute_masked_response_logprobs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Sum token log-probabilities over supervised assistant positions (where shifted labels != -100)."""
    shift_logits = logits[:, :-1, :].to(torch.float32)
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100
    safe_targets = shift_labels.clamp_min(0)
    token_log_probs = F.log_softmax(shift_logits, dim=-1).gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
    masked = torch.where(valid_mask, token_log_probs, torch.zeros_like(token_log_probs))
    return masked.sum(dim=-1)


def compute_dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    *,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute DPO objective -log(sigmoid(beta * ((log pi_w - log ref_w) - (log pi_l - log ref_l))))."""
    chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
    rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)
    margins = chosen_rewards - rejected_rewards
    loss = -F.logsigmoid(margins).mean()
    accuracy = (chosen_rewards > rejected_rewards).to(torch.float32).mean()
    return loss, chosen_rewards.detach().mean(), rejected_rewards.detach().mean(), margins.detach().mean(), accuracy.detach()


def run_training(
    config: TrainConfig,
    workspace: WorkspacePaths,
    *,
    quiet: bool = False,
    on_step: Callable[[StepMetrics, int], None] | None = None,
) -> RunPaths:
    """Execute pre-training, SFT, or DPO and persist ./models/<run_id>/ snapshot + ./results/<run_id>/ plots."""
    device = resolve_device(config.device)
    if config.preset == "qwen4_35b_a3b" and device.type != "meta" and config.base_run is None and config.stage == "pretrain":
        raise ValueError("Preset 'qwen4_35b_a3b' (~34.7B trunk parameters) exceeds single-workstation training memory. Use '--preset nano' or '--preset small' for local training.")

    torch.manual_seed(config.seed)
    workspace.ensure_base_dirs()

    parent_run_id: str | None = None
    ref_model: Qwen4ForCausalLM | None = None
    source_files: list[Path]
    total_dataset_tokens: int
    num_examples: int

    if config.stage == "pretrain":
        source_files = resolve_pretrain_corpus_files(workspace, config.dataset_path)
        if config.base_run is not None:
            base_paths = workspace.resolve_run(config.base_run)
            loaded = load_run_snapshot(base_paths, device=device)
            parent_run_id = loaded.run_paths.run_id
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
                delta_addressing=config.delta_addressing,
                koda_gamma=config.koda_gamma,
                koda_ridge=config.koda_ridge,
            )
            tokenizer = Qwen4Tokenizer.train_from_files(source_files, vocab_size=model_config.vocab_size)
            model = Qwen4ForCausalLM(model_config).to(device)

        token_stream = tokenize_corpus_files(source_files, tokenizer)
        pretrain_ds = CausalPretrainDataset(token_stream, seq_len=config.seq_len)
        pretrain_iter = cycle_batches(build_pretrain_dataloader(pretrain_ds, batch_size=config.batch_size, seed=config.seed))
        sft_iter = None
        dpo_iter = None
        total_dataset_tokens = int(token_stream.numel())
        num_examples = len(pretrain_ds)

    elif config.stage == "sft":
        base_selector = "latest" if config.base_run is None else config.base_run
        base_paths = workspace.resolve_run(base_selector)
        loaded = load_run_snapshot(base_paths, device=device)
        parent_run_id = loaded.run_paths.run_id
        model_config = loaded.model_config
        tokenizer = loaded.tokenizer
        model = loaded.model

        sft_file = resolve_posttrain_dataset_file(workspace, "sft", config.dataset_path)
        source_files = [sft_file]
        sft_ds = SFTChatDataset(sft_file, tokenizer, seq_len=config.seq_len)
        sft_iter = cycle_sft_batches(build_sft_dataloader(sft_ds, batch_size=config.batch_size, seed=config.seed))
        pretrain_iter = None
        dpo_iter = None
        total_dataset_tokens = sft_ds.total_tokens
        num_examples = len(sft_ds)

    else:
        base_selector = "latest" if config.base_run is None else config.base_run
        base_paths = workspace.resolve_run(base_selector)
        loaded = load_run_snapshot(base_paths, device=device)
        ref_loaded = load_run_snapshot(base_paths, device=device)
        parent_run_id = loaded.run_paths.run_id
        model_config = loaded.model_config
        tokenizer = loaded.tokenizer
        model = loaded.model
        ref_model = ref_loaded.model
        ref_model.eval()
        ref_model.requires_grad_(False)

        dpo_file = resolve_posttrain_dataset_file(workspace, "dpo", config.dataset_path)
        source_files = [dpo_file]
        dpo_ds = DPOPreferenceDataset(dpo_file, tokenizer, seq_len=config.seq_len)
        dpo_iter = cycle_dpo_batches(build_dpo_dataloader(dpo_ds, batch_size=config.batch_size, seed=config.seed))
        pretrain_iter = None
        sft_iter = None
        total_dataset_tokens = dpo_ds.total_tokens
        num_examples = len(dpo_ds)

    # Create run directories only after base snapshot and dataset validation succeed
    run_paths = workspace.create_run(config.slug)
    weight_decay = 0.01 if config.stage in ("sft", "dpo") else 0.1
    optimizer = _build_adamw_optimizer(model, learning_rate=config.learning_rate, weight_decay=weight_decay)
    model.train()

    param_summary = model.parameter_summary()
    if not quiet:
        parent_note = "" if parent_run_id is None else f" base={parent_run_id}"
        print(
            f"[train] run={run_paths.run_id} stage={config.stage}{parent_note} device={device} "
            f"steps={config.max_steps} params={param_summary['grand_total_params']:,} "
            f"tokens={total_dataset_tokens:,} items={num_examples}"
        )

    cumulative_expert_counts = torch.zeros(
        model_config.num_hidden_layers,
        model_config.num_experts,
        dtype=torch.long,
    )
    metrics_history: list[StepMetrics] = []
    completed_steps = 0
    log_interval = max(1, config.max_steps // 10)
    run_start = time.perf_counter()

    for step in range(1, config.max_steps + 1):
        step_start = time.perf_counter()
        lr_now = cosine_lr_at_step(step, config.max_steps, config.learning_rate)
        for group in optimizer.param_groups:
            group["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        dpo_chosen_val: float | None = None
        dpo_rejected_val: float | None = None
        dpo_margin_val: float | None = None
        dpo_acc_val: float | None = None

        if config.stage == "pretrain":
            assert pretrain_iter is not None
            batch_ids = next(pretrain_iter).to(device)
            output = model(batch_ids, labels=batch_ids)
            assert output.loss is not None and output.ce_loss is not None
            step_loss = output.loss
            primary_loss_val = float(output.ce_loss.detach().cpu().item())
            mtp_val = None if output.mtp_loss is None else float(output.mtp_loss.detach().cpu().item())
            processed_tokens = int(batch_ids.numel())

        elif config.stage == "sft":
            assert sft_iter is not None
            sft_batch: SFTBatch = next(sft_iter)
            sft_ids = sft_batch.input_ids.to(device)
            sft_labels = sft_batch.labels.to(device)
            output = model(sft_ids, labels=sft_labels)
            assert output.loss is not None and output.ce_loss is not None
            step_loss = output.loss
            primary_loss_val = float(output.ce_loss.detach().cpu().item())
            mtp_val = None if output.mtp_loss is None else float(output.mtp_loss.detach().cpu().item())
            processed_tokens = int(sft_ids.numel())

        else:
            assert dpo_iter is not None and ref_model is not None
            dpo_batch: DPOBatch = next(dpo_iter)
            pair_count = dpo_batch.chosen_input_ids.shape[0]
            concat_ids = torch.cat((dpo_batch.chosen_input_ids, dpo_batch.rejected_input_ids), dim=0).to(device)
            concat_labels = torch.cat((dpo_batch.chosen_labels, dpo_batch.rejected_labels), dim=0).to(device)

            output = model(concat_ids)
            with torch.no_grad():
                ref_out = ref_model(concat_ids)

            policy_logps = compute_masked_response_logprobs(output.logits, concat_labels)
            ref_logps = compute_masked_response_logprobs(ref_out.logits, concat_labels)

            pi_chosen, pi_rejected = policy_logps[:pair_count], policy_logps[pair_count:]
            ref_chosen, ref_rejected = ref_logps[:pair_count], ref_logps[pair_count:]

            dpo_loss, c_rew, r_rew, margin, acc = compute_dpo_loss(
                pi_chosen,
                pi_rejected,
                ref_chosen,
                ref_rejected,
                beta=config.dpo_beta,
            )
            step_loss = dpo_loss + model_config.router_aux_loss_coef * output.router_aux_loss
            primary_loss_val = float(dpo_loss.detach().cpu().item())
            mtp_val = None
            dpo_chosen_val = float(c_rew.cpu().item())
            dpo_rejected_val = float(r_rew.cpu().item())
            dpo_margin_val = float(margin.cpu().item())
            dpo_acc_val = float(acc.cpu().item())
            processed_tokens = int(concat_ids.numel())

        if not bool(torch.isfinite(step_loss).item()):
            raise FloatingPointError(f"Non-finite loss encountered at step {step}: {step_loss.detach().cpu().item()}")

        step_loss.backward()
        grad_norm_tensor = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        completed_steps += 1

        step_elapsed = max(time.perf_counter() - step_start, 1e-9)
        total_elapsed = time.perf_counter() - run_start
        total_val = float(step_loss.detach().cpu().item())
        aux_val = float(output.router_aux_loss.detach().cpu().item())
        ppl_val = math.exp(min(primary_loss_val, 20.0))
        grad_norm_val = float(grad_norm_tensor.detach().cpu().item())
        tok_per_sec = float(processed_tokens) / step_elapsed

        cumulative_expert_counts += output.expert_counts.detach().cpu().to(torch.long)

        metric = StepMetrics(
            step=step,
            total_loss=total_val,
            ce_loss=primary_loss_val,
            perplexity=ppl_val,
            router_aux_loss=aux_val,
            mtp_loss=mtp_val,
            learning_rate=lr_now,
            grad_norm=grad_norm_val,
            tokens_per_sec=tok_per_sec,
            elapsed_sec=total_elapsed,
            dpo_chosen_reward=dpo_chosen_val,
            dpo_rejected_reward=dpo_rejected_val,
            dpo_reward_margin=dpo_margin_val,
            dpo_reward_accuracy=dpo_acc_val,
        )
        metrics_history.append(metric)
        append_step_metric(run_paths.metrics_path, metric)
        if on_step is not None:
            on_step(metric, config.max_steps)

        if not quiet and (step == 1 or step % log_interval == 0 or step == config.max_steps):
            if config.stage == "dpo" and dpo_margin_val is not None and dpo_acc_val is not None:
                print(
                    f"[train] step {step:4d}/{config.max_steps} | dpo={primary_loss_val:.4f} "
                    f"margin={dpo_margin_val:+.4f} acc={dpo_acc_val * 100.0:5.1f}% "
                    f"lr={lr_now:.2e} grad={grad_norm_val:.3f} ({tok_per_sec:,.0f} tok/s)"
                )
            else:
                print(
                    f"[train] step {step:4d}/{config.max_steps} | ce={primary_loss_val:.4f} ppl={ppl_val:7.2f} "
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
        corpus_files=source_files,
        total_corpus_tokens=total_dataset_tokens,
        metrics=metrics_history,
        parent_run_id=parent_run_id,
    )
    chart_paths = render_training_charts(
        run_paths,
        metrics=metrics_history,
        cumulative_expert_counts=cumulative_expert_counts,
        model_config=model_config,
        stage=config.stage,
    )
    write_run_summary(
        run_paths,
        metadata=metadata,
        metrics=metrics_history,
        cumulative_expert_counts=cumulative_expert_counts,
        chart_paths=chart_paths,
    )

    if not quiet:
        print(f"[train] snapshot saved ({completed_steps}/{config.max_steps} steps) -> {run_paths.model_dir}")
        print(f"[train] diagnostics saved -> {run_paths.results_dir}")
    return run_paths
