"""Optional Qwen4 multimodal Vision Transformer (27-layer ViT) and 2x2 spatial PatchMerger."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from qwentorch.config import Qwen4VisionConfig
from qwentorch.primitives import rotate_half


@dataclass(slots=True)
class VisionEncoderOutput:
    """Merged visual token embeddings projected into text hidden_size plus optional deepstack features."""

    visual_embeds: torch.Tensor
    deepstack_embeds: dict[int, torch.Tensor]
    grid_thw: tuple[int, int, int]


class VisionRotaryEmbedding2D(nn.Module):
    """2D (row, col) spatial Rotary Position Embedding for dynamic-resolution ViT blocks."""

    inv_freq: torch.Tensor

    def __init__(self, head_dim: int, base: float = 10_000.0) -> None:
        super().__init__()
        axis_dim = head_dim // 2
        exponents = torch.arange(0, axis_dim, 2, dtype=torch.float32) / float(axis_dim)
        inv_freq = 1.0 / (base**exponents)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, row_ids: torch.Tensor, col_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        inv = self.inv_freq.to(torch.float32).unsqueeze(0)
        row_freqs = row_ids.to(torch.float32).unsqueeze(-1) * inv
        col_freqs = col_ids.to(torch.float32).unsqueeze(-1) * inv
        row_angles = torch.cat((row_freqs, row_freqs), dim=-1)
        col_angles = torch.cat((col_freqs, col_freqs), dim=-1)
        angles = torch.cat((row_angles, col_angles), dim=-1)
        return angles.cos().to(dtype), angles.sin().to(dtype)


def _apply_vision_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos_view = cos.unsqueeze(0).unsqueeze(0)
    sin_view = sin.unsqueeze(0).unsqueeze(0)
    q_out = (query * cos_view) + (rotate_half(query) * sin_view)
    k_out = (key * cos_view) + (rotate_half(key) * sin_view)
    return q_out, k_out


class Qwen4VisionAttention(nn.Module):
    """Bidirectional multi-head self-attention with 2D spatial RoPE across visual patches."""

    def __init__(self, config: Qwen4VisionConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size

        self.qkv = nn.Linear(self.hidden_size, 3 * self.hidden_size, bias=True)
        self.proj = nn.Linear(self.hidden_size, self.hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        batch_media, num_patches, _ = hidden_states.shape
        qkv = self.qkv(hidden_states).view(batch_media, num_patches, 3, self.num_heads, self.head_dim)
        query, key, value = qkv.unbind(dim=2)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        query, key = _apply_vision_rope(query, key, cos, sin)
        attn_out = F.scaled_dot_product_attention(query, key, value, is_causal=False)
        merged = attn_out.transpose(1, 2).reshape(batch_media, num_patches, self.hidden_size)
        return self.proj(merged)


class Qwen4VisionMLP(nn.Module):
    """GELU(tanh) feed-forward network matching Qwen4 vision_config hidden_act."""

    def __init__(self, config: Qwen4VisionConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=True)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(hidden_states)))


class Qwen4VisionBlock(nn.Module):
    """Pre-LayerNorm Vision Transformer block."""

    def __init__(self, config: Qwen4VisionConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attn = Qwen4VisionAttention(config)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = Qwen4VisionMLP(config)

    def forward(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states), cos, sin)
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class Qwen4VisionPatchMerger(nn.Module):
    """2x2 spatial patch compressor projecting ViT hidden states into text decoder hidden_size."""

    def __init__(self, config: Qwen4VisionConfig) -> None:
        super().__init__()
        self.merge_factor = config.spatial_merge_size**2
        self.merged_dim = config.merged_hidden_size
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.fc1 = nn.Linear(self.merged_dim, self.merged_dim, bias=True)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(self.merged_dim, config.out_hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_media, num_patches, _ = hidden_states.shape
        normed = self.norm(hidden_states)
        grouped = normed.view(batch_media, num_patches // self.merge_factor, self.merged_dim)
        return self.fc2(self.act(self.fc1(grouped)))


class Qwen4VisionTransformer(nn.Module):
    """3D tubelet ViT encoder with bilinearly interpolated 2D pos embeddings, 2D RoPE, and PatchMerger."""

    def __init__(self, config: Qwen4VisionConfig) -> None:
        super().__init__()
        self.config = config
        self.patch_embed = nn.Linear(config.patch_input_dim, config.hidden_size, bias=True)
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.rotary_emb = VisionRotaryEmbedding2D(config.head_dim, base=config.rope_theta)
        self.blocks = nn.ModuleList([Qwen4VisionBlock(config) for _ in range(config.depth)])
        self.merger = Qwen4VisionPatchMerger(config)
        self.deepstack_mergers = nn.ModuleDict({str(layer_idx): Qwen4VisionPatchMerger(config) for layer_idx in config.deepstack_visual_indexes})

    def _patchify(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        if pixel_values.ndim == 4:
            # Single-frame images are duplicated along temporal_patch_size to form 1 temporal tubelet
            videos = pixel_values.unsqueeze(2).repeat(1, 1, self.config.temporal_patch_size, 1, 1)
        elif pixel_values.ndim == 5:
            videos = pixel_values
        else:
            raise ValueError(f"Expected 4D images (N, C, H, W) or 5D videos (N, C, T, H, W), got shape {tuple(pixel_values.shape)}.")

        num_media, channels, frames, height, width = videos.shape
        patch = self.config.patch_size
        t_patch = self.config.temporal_patch_size
        merge = self.config.spatial_merge_size
        spatial_stride = patch * merge

        if channels != self.config.in_channels:
            raise ValueError(f"Expected {self.config.in_channels} input channels, got {channels}.")
        if frames % t_patch != 0:
            raise ValueError(f"Frame count {frames} must be divisible by temporal_patch_size ({t_patch}).")
        if height % spatial_stride != 0 or width % spatial_stride != 0:
            raise ValueError(f"Spatial dimensions ({height}, {width}) must be divisible by patch_size * spatial_merge_size ({spatial_stride}).")

        t_grid = frames // t_patch
        h_grid = height // patch
        w_grid = width // patch

        reshaped = videos.view(
            num_media,
            channels,
            t_grid,
            t_patch,
            h_grid // merge,
            merge,
            patch,
            w_grid // merge,
            merge,
            patch,
        )
        # Group adjacent merge x merge spatial patches consecutively so PatchMerger is a contiguous reshape
        ordered = reshaped.permute(0, 2, 4, 7, 5, 8, 1, 3, 6, 9).contiguous()
        flat_patches = ordered.view(num_media, t_grid * h_grid * w_grid, self.config.patch_input_dim)
        return flat_patches, (t_grid, h_grid, w_grid)

    def _interpolated_pos_embed(self, grid_thw: tuple[int, int, int], dtype: torch.dtype) -> torch.Tensor:
        t_grid, h_grid, w_grid = grid_thw
        merge = self.config.spatial_merge_size
        base_size = self.config.pos_grid_size

        table = self.pos_embed.weight.to(torch.float32)
        grid_2d = table.view(1, base_size, base_size, self.config.hidden_size).permute(0, 3, 1, 2)
        if (h_grid, w_grid) != (base_size, base_size):
            resized = F.interpolate(grid_2d, size=(h_grid, w_grid), mode="bilinear", align_corners=False)
        else:
            resized = grid_2d

        spatial = resized.squeeze(0).permute(1, 2, 0)
        ordered_spatial = (
            spatial.view(h_grid // merge, merge, w_grid // merge, merge, self.config.hidden_size).permute(0, 2, 1, 3, 4).reshape(1, h_grid * w_grid, self.config.hidden_size)
        )
        tiled = ordered_spatial.repeat(1, t_grid, 1)
        return tiled.to(dtype)

    def _spatial_coordinates(self, grid_thw: tuple[int, int, int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        t_grid, h_grid, w_grid = grid_thw
        merge = self.config.spatial_merge_size

        rows = torch.arange(h_grid, device=device).view(h_grid, 1).expand(h_grid, w_grid)
        cols = torch.arange(w_grid, device=device).view(1, w_grid).expand(h_grid, w_grid)

        ordered_rows = rows.view(h_grid // merge, merge, w_grid // merge, merge).permute(0, 2, 1, 3).reshape(-1).repeat(t_grid)
        ordered_cols = cols.view(h_grid // merge, merge, w_grid // merge, merge).permute(0, 2, 1, 3).reshape(-1).repeat(t_grid)
        return ordered_rows, ordered_cols

    def forward(self, pixel_values: torch.Tensor) -> VisionEncoderOutput:
        patches, grid_thw = self._patchify(pixel_values)
        hidden = self.patch_embed(patches) + self._interpolated_pos_embed(grid_thw, dtype=patches.dtype)
        row_ids, col_ids = self._spatial_coordinates(grid_thw, device=patches.device)
        cos, sin = self.rotary_emb(row_ids, col_ids, dtype=hidden.dtype)

        deepstack_outputs: dict[int, torch.Tensor] = {}
        for block_idx, block in enumerate(self.blocks):
            hidden = block(hidden, cos, sin)
            key = str(block_idx)
            if key in self.deepstack_mergers:
                deepstack_outputs[block_idx] = self.deepstack_mergers[key](hidden)

        merged = self.merger(hidden)
        return VisionEncoderOutput(visual_embeds=merged, deepstack_embeds=deepstack_outputs, grid_thw=grid_thw)
