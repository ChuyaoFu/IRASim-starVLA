"""Compact LightEWM-style DiT for compressed Qwen latent trajectories.

The module intentionally implements only the pieces required by the RoboTwin
oracle-replay study:

* clean history plus jointly noised future frames;
* a first-frame/history-protected, bidirectional future attention mask;
* group-diagonal action cross-attention; and
* Wan-style velocity prediction in the 96-D S-VAE space.

It does not depend on the LightEWM runtime or on the 5B Wan checkpoint.  The
architecture follows the Apache-2.0 LightEWM Wan DiT design while keeping the
implementation self-contained for StarVLA's shared Python environment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def sinusoidal_embedding_1d(dim: int, values: torch.Tensor) -> torch.Tensor:
    """Return sinusoidal embeddings for arbitrary floating-point values."""
    if dim < 2:
        raise ValueError(f"Embedding dim must be at least two, got {dim}")
    half = dim // 2
    frequencies = torch.exp(
        -math.log(10_000.0)
        * torch.arange(half, dtype=torch.float32, device=values.device)
        / max(half, 1)
    )
    arguments = values.float().reshape(-1, 1) * frequencies.reshape(1, -1)
    result = torch.cat((arguments.cos(), arguments.sin()), dim=-1)
    if dim % 2:
        result = F.pad(result, (0, 1))
    return result.to(dtype=values.dtype if values.is_floating_point() else torch.float32)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1.0e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        dtype = value.dtype
        normalized = value.float() * torch.rsqrt(
            value.float().square().mean(dim=-1, keepdim=True) + self.eps
        )
        return normalized.to(dtype) * self.weight


def _rope_axis_dims(head_dim: int) -> tuple[int, int, int]:
    """Split a head across temporal, row, and column RoPE axes.

    Wan uses a near-even three-way split.  Rounding the spatial axes down to
    an even value also supports compact head dimensions such as 64.
    """
    spatial = (head_dim // 3) // 2 * 2
    temporal = head_dim - 2 * spatial
    if min(temporal, spatial) <= 0 or temporal % 2 or spatial % 2:
        raise ValueError(f"Cannot construct 3D RoPE for head_dim={head_dim}")
    return temporal, spatial, spatial


def _axis_rope(position: torch.Tensor, dim: int, theta: float = 10_000.0) -> torch.Tensor:
    frequency = 1.0 / (
        theta
        ** (
            torch.arange(0, dim, 2, dtype=torch.float32, device=position.device)
            / float(dim)
        )
    )
    phase = torch.outer(position.float(), frequency)
    return torch.polar(torch.ones_like(phase), phase)


def build_3d_rope(
    temporal_position: torch.Tensor,
    row_position: torch.Tensor,
    column_position: torch.Tensor,
    head_dim: int,
) -> torch.Tensor:
    """Build complex RoPE frequencies with shape ``[sequence, head_dim/2]``."""
    time_dim, row_dim, column_dim = _rope_axis_dims(head_dim)
    return torch.cat(
        (
            _axis_rope(temporal_position, time_dim),
            _axis_rope(row_position, row_dim),
            _axis_rope(column_position, column_dim),
        ),
        dim=-1,
    )


def apply_rope(value: torch.Tensor, frequencies: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to ``[B, heads, sequence, head_dim]`` Q/K tensors."""
    original_dtype = value.dtype
    complex_value = torch.view_as_complex(
        value.float().reshape(*value.shape[:-1], value.shape[-1] // 2, 2)
    )
    rotated = complex_value * frequencies.to(complex_value.device)[None, None]
    return torch.view_as_real(rotated).flatten(-2).to(original_dtype)


class SelfAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, eps: float) -> None:
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.num_heads = int(num_heads)
        self.head_dim = hidden_dim // num_heads
        self.q = nn.Linear(hidden_dim, hidden_dim)
        self.k = nn.Linear(hidden_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.q_norm = RMSNorm(self.head_dim, eps)
        self.k_norm = RMSNorm(self.head_dim, eps)

    def forward(
        self,
        value: torch.Tensor,
        frequencies: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        batch, sequence, hidden = value.shape
        q = self.q(value).reshape(batch, sequence, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k(value).reshape(batch, sequence, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(value).reshape(batch, sequence, self.num_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(self.q_norm(q), frequencies)
        k = apply_rope(self.k_norm(k), frequencies)
        mask = attention_mask[None, None] if attention_mask is not None else None
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        attended = attended.transpose(1, 2).reshape(batch, sequence, hidden)
        return self.out(attended)


class CrossAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, eps: float) -> None:
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.num_heads = int(num_heads)
        self.head_dim = hidden_dim // num_heads
        self.q = nn.Linear(hidden_dim, hidden_dim)
        self.k = nn.Linear(hidden_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.q_norm = RMSNorm(self.head_dim, eps)
        self.k_norm = RMSNorm(self.head_dim, eps)

    def forward(
        self,
        value: torch.Tensor,
        context: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch, sequence, hidden = value.shape
        context_length = context.shape[1]
        q = self.q(value).reshape(batch, sequence, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k(context).reshape(
            batch, context_length, self.num_heads, self.head_dim
        ).transpose(1, 2)
        v = self.v(context).reshape(
            batch, context_length, self.num_heads, self.head_dim
        ).transpose(1, 2)
        attended = F.scaled_dot_product_attention(
            self.q_norm(q),
            self.k_norm(k),
            v,
            attn_mask=attention_mask[None, None],
        )
        attended = attended.transpose(1, 2).reshape(batch, sequence, hidden)
        return self.out(attended)


def _modulate(value: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return value * (1.0 + scale) + shift


class ConditionalDiTBlock(nn.Module):
    """Wan-style DiT block with token-wise diffusion modulation."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        mlp_ratio: float,
        eps: float,
    ) -> None:
        super().__init__()
        self.self_attention = SelfAttention(hidden_dim, num_heads, eps)
        self.cross_attention = CrossAttention(hidden_dim, num_heads, eps)
        self.self_norm = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        self.cross_norm = nn.LayerNorm(hidden_dim, eps=eps)
        self.mlp_norm = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, int(round(hidden_dim * mlp_ratio))),
            nn.GELU(approximate="tanh"),
            nn.Linear(int(round(hidden_dim * mlp_ratio)), hidden_dim),
        )
        self.modulation = nn.Parameter(torch.randn(1, 1, 6, hidden_dim) / hidden_dim**0.5)

    def forward(
        self,
        value: torch.Tensor,
        context: torch.Tensor,
        time_modulation: torch.Tensor,
        frequencies: torch.Tensor,
        self_attention_mask: torch.Tensor,
        context_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        modulation = self.modulation.to(time_modulation) + time_modulation
        shift_sa, scale_sa, gate_sa, shift_mlp, scale_mlp, gate_mlp = modulation.unbind(2)
        residual = self.self_attention(
            _modulate(self.self_norm(value), shift_sa, scale_sa),
            frequencies,
            self_attention_mask,
        )
        value = value + gate_sa * residual
        value = value + self.cross_attention(
            self.cross_norm(value), context, context_attention_mask
        )
        residual = self.mlp(_modulate(self.mlp_norm(value), shift_mlp, scale_mlp))
        return value + gate_mlp * residual


class OutputHead(nn.Module):
    def __init__(self, hidden_dim: int, output_dim: int, eps: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        self.projection = nn.Linear(hidden_dim, output_dim)
        self.modulation = nn.Parameter(torch.randn(1, 1, 2, hidden_dim) / hidden_dim**0.5)

    def forward(self, value: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        shift, scale = (self.modulation.to(time_embedding) + time_embedding[:, :, None]).unbind(2)
        return self.projection(_modulate(self.norm(value), shift, scale))


@dataclass(frozen=True)
class PatchLayout:
    original_height: int
    original_width: int
    padded_height: int
    padded_width: int
    patch_height: int
    patch_width: int
    grid_height: int
    grid_width: int


class ConditionalBidirectionalLatentDiT(nn.Module):
    """Jointly predict a future Qwen-latent chunk from clean history and actions."""

    def __init__(
        self,
        value_dim: int = 96,
        num_views: int = 3,
        grid_height: int = 9,
        grid_width: int = 12,
        history_length: int = 1,
        prediction_horizon: int = 8,
        action_dim: int = 14,
        state_dim: int = 14,
        num_tasks: int = 4,
        hidden_dim: int = 512,
        depth: int = 8,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        patch_size: tuple[int, int] = (2, 2),
        attention_mode: str = "first_frame_causal",
        action_group_mask: str = "group_diagonal",
        gradient_checkpointing: bool = False,
        eps: float = 1.0e-6,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        _rope_axis_dims(hidden_dim // num_heads)
        if attention_mode not in {"first_frame_causal", "per_frame_causal", "bidirectional"}:
            raise ValueError(f"Unsupported attention_mode={attention_mode!r}")
        if action_group_mask not in {"group_diagonal", "causal"}:
            raise ValueError(f"Unsupported action_group_mask={action_group_mask!r}")
        if history_length < 1 or prediction_horizon < 1:
            raise ValueError("history_length and prediction_horizon must be positive")
        self.value_dim = int(value_dim)
        self.num_views = int(num_views)
        self.grid_height = int(grid_height)
        self.grid_width = int(grid_width)
        self.history_length = int(history_length)
        self.prediction_horizon = int(prediction_horizon)
        self.action_dim = int(action_dim)
        self.state_dim = int(state_dim)
        self.num_tasks = int(num_tasks)
        self.hidden_dim = int(hidden_dim)
        self.depth = int(depth)
        self.num_heads = int(num_heads)
        self.patch_size = tuple(map(int, patch_size))
        self.attention_mode = str(attention_mode)
        self.action_group_mask = str(action_group_mask)
        self.gradient_checkpointing = bool(gradient_checkpointing)

        patch_h, patch_w = self.patch_size
        padded_h = math.ceil(self.grid_height / patch_h) * patch_h
        padded_w = math.ceil(self.grid_width / patch_w) * patch_w
        self.layout = PatchLayout(
            original_height=self.grid_height,
            original_width=self.grid_width,
            padded_height=padded_h,
            padded_width=padded_w,
            patch_height=patch_h,
            patch_width=patch_w,
            grid_height=padded_h // patch_h,
            grid_width=padded_w // patch_w,
        )
        self.tokens_per_frame = (
            self.num_views * self.layout.grid_height * self.layout.grid_width
        )
        self.total_frames = self.history_length + self.prediction_horizon

        self.patch_embedding = nn.Conv3d(
            self.value_dim,
            self.hidden_dim,
            kernel_size=(1, patch_h, patch_w),
            stride=(1, patch_h, patch_w),
        )
        self.view_embedding = nn.Parameter(
            torch.randn(1, 1, self.num_views, 1, 1, self.hidden_dim)
            / self.hidden_dim**0.5
        )
        self.action_embedding = nn.Linear(self.action_dim, self.hidden_dim)
        self.state_embedding = nn.Sequential(
            nn.Linear(self.state_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.task_embedding = nn.Embedding(self.num_tasks, self.hidden_dim)
        self.context_type_embedding = nn.Parameter(
            torch.randn(1, 3, self.hidden_dim) / self.hidden_dim**0.5
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(self.hidden_dim, 6 * self.hidden_dim)
        )
        self.blocks = nn.ModuleList(
            [
                ConditionalDiTBlock(hidden_dim, num_heads, mlp_ratio, eps)
                for _ in range(self.depth)
            ]
        )
        output_dim = self.value_dim * patch_h * patch_w
        self.output_head = OutputHead(self.hidden_dim, output_dim, eps)

        temporal, row, column, view = self._token_positions()
        self.register_buffer("token_temporal_position", temporal, persistent=False)
        self.register_buffer("token_row_position", row, persistent=False)
        self.register_buffer("token_column_position", column, persistent=False)
        self.register_buffer("token_view_position", view, persistent=False)
        self.register_buffer(
            "rope_frequencies",
            build_3d_rope(temporal, row, column, self.hidden_dim // self.num_heads),
            persistent=False,
        )
        self.register_buffer(
            "self_attention_mask",
            self._build_self_attention_mask(),
            persistent=False,
        )
        self.register_buffer(
            "context_attention_mask",
            self._build_context_attention_mask(),
            persistent=False,
        )

    def _token_positions(self) -> tuple[torch.Tensor, ...]:
        positions = []
        for time in range(self.total_frames):
            for view in range(self.num_views):
                for row in range(self.layout.grid_height):
                    for column in range(self.layout.grid_width):
                        positions.append((time, row, column, view))
        tensor = torch.tensor(positions, dtype=torch.long)
        return tuple(tensor[:, index] for index in range(4))

    def _build_self_attention_mask(self) -> torch.Tensor:
        sequence = self.total_frames * self.tokens_per_frame
        if self.attention_mode == "bidirectional":
            return torch.ones(sequence, sequence, dtype=torch.bool)
        frame = self.token_temporal_position
        if self.attention_mode == "per_frame_causal":
            return frame[:, None] >= frame[None, :]
        mask = torch.ones(sequence, sequence, dtype=torch.bool)
        history_queries = frame < self.history_length
        future_keys = frame >= self.history_length
        mask[history_queries[:, None] & future_keys[None, :]] = False
        return mask

    def _build_context_attention_mask(self) -> torch.Tensor:
        # Context is [current_state, task, action_0, ..., action_(K-1)].
        sequence = self.total_frames * self.tokens_per_frame
        mask = torch.zeros(sequence, 2 + self.prediction_horizon, dtype=torch.bool)
        mask[:, :2] = True
        frame = self.token_temporal_position
        for future_index in range(self.prediction_horizon):
            queries = frame == self.history_length + future_index
            if self.action_group_mask == "group_diagonal":
                mask[queries, 2 + future_index] = True
            else:
                mask[queries, 2 : 3 + future_index] = True
        return mask

    def _validate_inputs(
        self,
        history: torch.Tensor,
        noisy_future: torch.Tensor,
        sigma: torch.Tensor,
        action: torch.Tensor,
        state: torch.Tensor,
        task_id: torch.Tensor,
    ) -> None:
        expected_tail = (
            self.num_views,
            self.grid_height,
            self.grid_width,
            self.value_dim,
        )
        if history.ndim != 6 or tuple(history.shape[1:]) != (
            self.history_length,
            *expected_tail,
        ):
            raise ValueError(
                f"history must be [B,{self.history_length},{expected_tail}], got {tuple(history.shape)}"
            )
        if noisy_future.ndim != 6 or tuple(noisy_future.shape[1:]) != (
            self.prediction_horizon,
            *expected_tail,
        ):
            raise ValueError(
                "noisy_future must be "
                f"[B,{self.prediction_horizon},{expected_tail}], got {tuple(noisy_future.shape)}"
            )
        batch = history.shape[0]
        if tuple(sigma.shape) != (batch,):
            raise ValueError(f"sigma must be [{batch}], got {tuple(sigma.shape)}")
        if tuple(action.shape) != (batch, self.prediction_horizon, self.action_dim):
            raise ValueError(
                f"action must be [{batch},{self.prediction_horizon},{self.action_dim}]"
            )
        if tuple(state.shape) != (batch, self.state_dim):
            raise ValueError(f"state must be [{batch},{self.state_dim}]")
        if tuple(task_id.shape) != (batch,):
            raise ValueError(f"task_id must be [{batch}]")

    def patchify(self, value: torch.Tensor) -> torch.Tensor:
        """Convert ``[B,T,V,H,W,C]`` latents to DiT tokens."""
        batch, frames, views, height, width, channels = value.shape
        if (views, height, width, channels) != (
            self.num_views,
            self.grid_height,
            self.grid_width,
            self.value_dim,
        ):
            raise ValueError(f"Unexpected latent shape {tuple(value.shape)}")
        value = value.permute(0, 2, 5, 1, 3, 4).reshape(
            batch * views, channels, frames, height, width
        )
        value = F.pad(
            value,
            (0, self.layout.padded_width - width, 0, self.layout.padded_height - height),
        )
        value = self.patch_embedding(value)
        value = value.reshape(
            batch,
            views,
            self.hidden_dim,
            frames,
            self.layout.grid_height,
            self.layout.grid_width,
        ).permute(0, 3, 1, 4, 5, 2)
        value = value + self.view_embedding.to(value)
        return value.reshape(batch, frames * self.tokens_per_frame, self.hidden_dim)

    def unpatchify(self, value: torch.Tensor, frames: int) -> torch.Tensor:
        """Convert patch predictions to ``[B,T,V,H,W,C]``."""
        batch = value.shape[0]
        patch_h, patch_w = self.patch_size
        value = value.reshape(
            batch,
            frames,
            self.num_views,
            self.layout.grid_height,
            self.layout.grid_width,
            patch_h,
            patch_w,
            self.value_dim,
        )
        value = value.permute(0, 1, 2, 3, 5, 4, 6, 7).reshape(
            batch,
            frames,
            self.num_views,
            self.layout.padded_height,
            self.layout.padded_width,
            self.value_dim,
        )
        return value[:, :, :, : self.grid_height, : self.grid_width].contiguous()

    def _context(
        self, action: torch.Tensor, state: torch.Tensor, task_id: torch.Tensor
    ) -> torch.Tensor:
        action_tokens = self.action_embedding(action)
        action_position = sinusoidal_embedding_1d(
            self.hidden_dim,
            torch.arange(
                self.prediction_horizon,
                device=action.device,
                dtype=action.dtype,
            ),
        )
        action_tokens = action_tokens + action_position[None].to(action_tokens)
        state_token = self.state_embedding(state)[:, None]
        task_token = self.task_embedding(task_id)[:, None]
        context = torch.cat((state_token, task_token, action_tokens), dim=1)
        context_types = torch.cat(
            (
                self.context_type_embedding[:, :1],
                self.context_type_embedding[:, 1:2],
                self.context_type_embedding[:, 2:3].expand(
                    -1, self.prediction_horizon, -1
                ),
            ),
            dim=1,
        )
        return context + context_types.to(context)

    def forward(
        self,
        noisy_future: torch.Tensor,
        history: torch.Tensor,
        sigma: torch.Tensor,
        action: torch.Tensor,
        state: torch.Tensor,
        task_id: torch.Tensor,
    ) -> torch.Tensor:
        self._validate_inputs(history, noisy_future, sigma, action, state, task_id)
        batch = history.shape[0]
        full_latents = torch.cat((history, noisy_future), dim=1)
        hidden = self.patchify(full_latents)

        token_sigma = torch.zeros(
            batch,
            self.total_frames,
            self.tokens_per_frame,
            device=sigma.device,
            dtype=sigma.dtype,
        )
        token_sigma[:, self.history_length :] = sigma[:, None, None]
        token_sigma = token_sigma.reshape(batch, -1)
        embedded_time = self.time_embedding(
            sinusoidal_embedding_1d(self.hidden_dim, token_sigma.reshape(-1))
        ).reshape(batch, -1, self.hidden_dim)
        time_modulation = self.time_projection(embedded_time).reshape(
            batch, -1, 6, self.hidden_dim
        )
        context = self._context(action, state, task_id)
        frequencies = self.rope_frequencies

        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                hidden = checkpoint(
                    lambda x, c, modulation: block(
                        x,
                        c,
                        modulation,
                        frequencies,
                        self.self_attention_mask,
                        self.context_attention_mask,
                    ),
                    hidden,
                    context,
                    time_modulation,
                    use_reentrant=False,
                )
            else:
                hidden = block(
                    hidden,
                    context,
                    time_modulation,
                    frequencies,
                    self.self_attention_mask,
                    self.context_attention_mask,
                )

        prediction = self.output_head(hidden, embedded_time)
        future_start = self.history_length * self.tokens_per_frame
        prediction = prediction[:, future_start:]
        return self.unpatchify(prediction, self.prediction_horizon)


__all__ = [
    "ConditionalBidirectionalLatentDiT",
    "PatchLayout",
    "build_3d_rope",
    "sinusoidal_embedding_1d",
]
