"""Routed + Shared SwiGLU Mixture-of-Experts block and router load-balance telemetry."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from qwentorch.config import Qwen4Config


@dataclass(slots=True)
class MoEOutput:
    """Output hidden states paired with differentiable router aux loss and token hit counts."""

    hidden_states: torch.Tensor
    router_aux_loss: torch.Tensor
    expert_counts: torch.Tensor


class SwiGLUExpert(nn.Module):
    """Single SwiGLU feed-forward network used for the always-on shared expert path."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class Qwen4RoutedExperts(nn.Module):
    """Packed 3D parameter bank of num_experts SwiGLU MLPs with active-only dispatch."""

    def __init__(self, num_experts: int, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        # Packed layout matches Qwen4MoeExperts: (num_experts, out_features, in_features)
        self.gate_up_proj = nn.Parameter(torch.empty(num_experts, 2 * intermediate_size, hidden_size))
        self.down_proj = nn.Parameter(torch.empty(num_experts, hidden_size, intermediate_size))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.gate_up_proj.is_meta:
            return
        nn.init.normal_(self.gate_up_proj, mean=0.0, std=0.02)
        nn.init.normal_(self.down_proj, mean=0.0, std=0.02)

    def forward(
        self,
        flat_hidden: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if flat_hidden.is_meta:
            meta_counts = torch.empty(self.num_experts, dtype=torch.long, device=flat_hidden.device)
            return torch.empty_like(flat_hidden), meta_counts

        num_tokens = flat_hidden.shape[0]
        if num_tokens == 0:
            zero_counts = torch.zeros(self.num_experts, dtype=torch.long, device=flat_hidden.device)
            return torch.zeros_like(flat_hidden), zero_counts

        top_k = topk_ids.shape[1]
        flat_ids = topk_ids.reshape(-1)
        flat_weights = topk_weights.reshape(-1)
        expert_counts = torch.bincount(flat_ids, minlength=self.num_experts)

        perm = torch.argsort(flat_ids)
        token_indices = perm // top_k
        sorted_inputs = flat_hidden.index_select(0, token_indices)
        sorted_weights = flat_weights.index_select(0, perm).to(flat_hidden.dtype).unsqueeze(-1)

        output_chunks: list[torch.Tensor] = []
        offset = 0
        for expert_idx, count in enumerate(expert_counts.cpu().tolist()):
            if count == 0:
                continue
            chunk_in = sorted_inputs[offset : offset + count]
            gate_up = F.linear(chunk_in, self.gate_up_proj[expert_idx])
            gate_act, up_act = gate_up.chunk(2, dim=-1)
            chunk_out = F.linear(F.silu(gate_act) * up_act, self.down_proj[expert_idx])
            output_chunks.append(chunk_out * sorted_weights[offset : offset + count])
            offset += count

        combined_sorted = torch.cat(output_chunks, dim=0)
        routed_out = torch.zeros_like(flat_hidden).index_add(0, token_indices, combined_sorted)
        return routed_out, expert_counts


class Qwen4SparseMoEBlock(nn.Module):
    """Top-k softmax router across 256 routed experts plus a sigmoid-gated shared expert."""

    def __init__(self, config: Qwen4Config, layer_index: int) -> None:
        super().__init__()
        self.layer_index = layer_index
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob

        self.gate = nn.Linear(self.hidden_size, self.num_experts, bias=False)
        self.experts = Qwen4RoutedExperts(
            num_experts=self.num_experts,
            hidden_size=self.hidden_size,
            intermediate_size=config.moe_intermediate_size,
        )
        self.shared_expert = SwiGLUExpert(
            hidden_size=self.hidden_size,
            intermediate_size=config.shared_expert_intermediate_size,
        )
        self.shared_expert_gate = nn.Linear(self.hidden_size, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> MoEOutput:
        batch_size, seq_len, hidden_dim = hidden_states.shape
        flat_x = hidden_states.reshape(-1, hidden_dim)

        router_logits = self.gate(flat_x)
        router_probs = F.softmax(router_logits.to(torch.float32), dim=-1)
        topk_weights, topk_ids = torch.topk(router_probs, k=self.num_experts_per_tok, dim=-1)
        if self.norm_topk_prob:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        routed_out, expert_counts = self.experts(flat_x, topk_ids, topk_weights)

        if flat_x.is_meta:
            aux_loss = router_probs.sum() * 0.0
        else:
            total_dispatches = float(max(flat_x.shape[0] * self.num_experts_per_tok, 1))
            dispatch_fraction = expert_counts.to(torch.float32) / total_dispatches
            mean_router_prob = router_probs.mean(dim=0)
            aux_loss = float(self.num_experts) * (dispatch_fraction * mean_router_prob).sum()

        shared_gate = torch.sigmoid(self.shared_expert_gate(flat_x))
        shared_out = shared_gate * self.shared_expert(flat_x)

        combined = (routed_out + shared_out).view(batch_size, seq_len, hidden_dim)
        return MoEOutput(
            hidden_states=combined,
            router_aux_loss=aux_loss,
            expert_counts=expert_counts.detach(),
        )
