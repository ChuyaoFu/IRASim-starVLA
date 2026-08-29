"""IRASim-style diffusion transformer for Qwen S-VAE latent trajectories.

The model is an independent StarVLA implementation of the factorized
space/time and frame-wise AdaLN ideas used by IRASim (Apache-2.0).  It differs
from RGB/video-latent IRASim in the parts that matter for TokenWorld:

* every 96-D Qwen S-VAE token is preserved (there is no spatial patchify);
* clean long-term memory and local history are protected from future leakage;
* future frames are denoised jointly and bidirectionally;
* the 14-D RoboTwin pose at each frame conditions both spatial and temporal
  blocks through frame-wise AdaLN-zero; and
* frozen Qwen language-token features condition spatial blocks by
  cross-attention and every block through a pooled language embedding.

Inputs use the channel-last cache layout ``[B,T,V,H,W,C]``.  ``state`` is not
an output: the pose sequence is a conditioning trajectory aligned to the
memory/history/future vision frames.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def sinusoidal_embedding(dim: int, values: torch.Tensor) -> torch.Tensor:
    """Return a floating-point sinusoidal embedding with a final size of ``dim``."""
    if dim < 2:
        raise ValueError(f"dim must be at least 2, got {dim}")
    half = dim // 2
    frequencies = torch.exp(
        -math.log(10_000.0)
        * torch.arange(half, device=values.device, dtype=torch.float32)
        / max(half, 1)
    )
    arguments = values.float().reshape(-1, 1) * frequencies.reshape(1, -1)
    embedding = torch.cat((arguments.cos(), arguments.sin()), dim=-1)
    if dim % 2:
        embedding = F.pad(embedding, (0, 1))
    return embedding.to(dtype=values.dtype if values.is_floating_point() else torch.float32)


def _modulate(value: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    if shift.ndim == 2:
        shift = shift[:, None]
        scale = scale[:, None]
    return value * (1.0 + scale) + shift


class SelfAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int) -> None:
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.num_heads = int(num_heads)
        self.head_dim = hidden_dim // num_heads
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim, bias=True)
        self.output = nn.Linear(hidden_dim, hidden_dim, bias=True)

    def forward(
        self,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, sequence, hidden = value.shape
        qkv = self.qkv(value).reshape(
            batch, sequence, 3, self.num_heads, self.head_dim
        ).permute(2, 0, 3, 1, 4)
        query, key, content = qkv.unbind(0)
        mask = attention_mask[:, None] if attention_mask is not None else None
        attended = F.scaled_dot_product_attention(
            query,
            key,
            content,
            attn_mask=mask,
            dropout_p=0.0,
        )
        return self.output(attended.transpose(1, 2).reshape(batch, sequence, hidden))


class CrossAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int) -> None:
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.num_heads = int(num_heads)
        self.head_dim = hidden_dim // num_heads
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.key_value = nn.Linear(hidden_dim, 2 * hidden_dim, bias=True)
        self.output = nn.Linear(hidden_dim, hidden_dim, bias=True)

    def forward(
        self,
        value: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch, sequence, hidden = value.shape
        context_length = context.shape[1]
        query = self.query(value).reshape(
            batch, sequence, self.num_heads, self.head_dim
        ).transpose(1, 2)
        key_value = self.key_value(context).reshape(
            batch, context_length, 2, self.num_heads, self.head_dim
        ).permute(2, 0, 3, 1, 4)
        key, content = key_value.unbind(0)
        attended = F.scaled_dot_product_attention(
            query,
            key,
            content,
            attn_mask=context_mask[:, None, None, :],
            dropout_p=0.0,
        )
        return self.output(attended.transpose(1, 2).reshape(batch, sequence, hidden))


class AdaLNZeroBlock(nn.Module):
    """Transformer block accepting sequence-wise or token-wise conditions."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        mlp_ratio: float,
        eps: float,
    ) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(
            hidden_dim, eps=eps, elementwise_affine=False
        )
        self.attention = SelfAttention(hidden_dim, num_heads)
        self.mlp_norm = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        mlp_dim = int(round(hidden_dim * mlp_ratio))
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_dim, hidden_dim),
        )
        self.modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 6 * hidden_dim),
        )

    def forward(
        self,
        value: torch.Tensor,
        condition: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation(condition).chunk(6, dim=-1)
        )
        if gate_attn.ndim == 2:
            gate_attn = gate_attn[:, None]
            gate_mlp = gate_mlp[:, None]
        value = value + gate_attn * self.attention(
            _modulate(self.attention_norm(value), shift_attn, scale_attn),
            attention_mask,
        )
        return value + gate_mlp * self.mlp(
            _modulate(self.mlp_norm(value), shift_mlp, scale_mlp)
        )


class SpatialAdaLNZeroBlock(AdaLNZeroBlock):
    """IRASim-style spatial block augmented with Qwen-language cross-attention."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        mlp_ratio: float,
        eps: float,
    ) -> None:
        super().__init__(hidden_dim, num_heads, mlp_ratio, eps)
        self.language_norm = nn.LayerNorm(hidden_dim, eps=eps)
        self.language_attention = CrossAttention(hidden_dim, num_heads)
        self.language_gate = nn.Parameter(torch.zeros(hidden_dim))

    def forward(
        self,
        value: torch.Tensor,
        condition: torch.Tensor,
        language: torch.Tensor,
        language_mask: torch.Tensor,
    ) -> torch.Tensor:
        value = super().forward(value, condition)
        language_residual = self.language_attention(
            self.language_norm(value), language, language_mask
        )
        return value + self.language_gate.to(language_residual) * language_residual


class FinalLayer(nn.Module):
    def __init__(self, hidden_dim: int, output_dim: int, eps: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        self.modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * hidden_dim),
        )
        self.output = nn.Linear(hidden_dim, output_dim)

    def forward(self, value: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        shift, scale = self.modulation(condition).chunk(2, dim=-1)
        return self.output(_modulate(self.norm(value), shift, scale))


class IRASimVLMLatentDiT(nn.Module):
    """Factorized, pose-conditioned Qwen-latent rectified-flow backbone."""

    def __init__(
        self,
        value_dim: int = 96,
        num_views: int = 3,
        grid_height: int = 9,
        grid_width: int = 12,
        memory_length: int = 4,
        history_length: int = 4,
        max_prediction_horizon: int = 32,
        pose_dim: int = 14,
        language_dim: int = 2560,
        hidden_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        pose_dropout: float = 0.1,
        language_dropout: float = 0.1,
        gradient_checkpointing: bool = True,
        eps: float = 1.0e-6,
    ) -> None:
        super().__init__()
        if depth < 2 or depth % 2:
            raise ValueError("depth must be a positive even number (spatial/temporal pairs)")
        if min(memory_length, history_length) < 0 or history_length < 1:
            raise ValueError("memory_length must be non-negative and history_length positive")
        if max_prediction_horizon < 1:
            raise ValueError("max_prediction_horizon must be positive")
        if not 0.0 <= pose_dropout < 1.0 or not 0.0 <= language_dropout < 1.0:
            raise ValueError("conditioning dropout probabilities must be in [0, 1)")
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")

        self.value_dim = int(value_dim)
        self.num_views = int(num_views)
        self.grid_height = int(grid_height)
        self.grid_width = int(grid_width)
        self.memory_length = int(memory_length)
        self.history_length = int(history_length)
        self.max_prediction_horizon = int(max_prediction_horizon)
        self.pose_dim = int(pose_dim)
        self.language_dim = int(language_dim)
        self.hidden_dim = int(hidden_dim)
        self.depth = int(depth)
        self.num_heads = int(num_heads)
        self.pose_dropout = float(pose_dropout)
        self.language_dropout = float(language_dropout)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.clean_frames = self.memory_length + self.history_length
        self.total_frames = self.clean_frames + self.max_prediction_horizon
        self.tokens_per_frame = self.num_views * self.grid_height * self.grid_width

        # A linear map per Qwen token is intentional: this is the no-patchify path.
        self.input_projection = nn.Linear(self.value_dim, self.hidden_dim)
        self.output_projection = FinalLayer(self.hidden_dim, self.value_dim, eps)
        self.view_embedding = nn.Parameter(
            torch.randn(self.num_views, self.hidden_dim) / self.hidden_dim**0.5
        )
        self.frame_role_embedding = nn.Embedding(3, self.hidden_dim)
        self.pose_embedding = nn.Sequential(
            nn.Linear(self.pose_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.null_pose = nn.Parameter(torch.zeros(self.hidden_dim))
        self.language_projection = nn.Sequential(
            nn.LayerNorm(self.language_dim),
            nn.Linear(self.language_dim, self.hidden_dim),
        )
        self.null_language = nn.Parameter(torch.zeros(self.hidden_dim))
        self.diffusion_time_embedding = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.frame_position_projection = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )

        pair_count = self.depth // 2
        self.spatial_blocks = nn.ModuleList(
            [
                SpatialAdaLNZeroBlock(hidden_dim, num_heads, mlp_ratio, eps)
                for _ in range(pair_count)
            ]
        )
        self.temporal_blocks = nn.ModuleList(
            [
                AdaLNZeroBlock(hidden_dim, num_heads, mlp_ratio, eps)
                for _ in range(pair_count)
            ]
        )

        spatial_position = self._build_spatial_position()
        roles = torch.cat(
            (
                torch.zeros(self.memory_length, dtype=torch.long),
                torch.ones(self.history_length, dtype=torch.long),
                torch.full((self.max_prediction_horizon,), 2, dtype=torch.long),
            )
        )
        self.register_buffer("spatial_position", spatial_position, persistent=False)
        self.register_buffer("frame_roles", roles, persistent=False)
        self._initialize_weights()

    @property
    def uses_patchify(self) -> bool:
        return False

    def _build_spatial_position(self) -> torch.Tensor:
        rows = []
        columns = []
        views = []
        for view in range(self.num_views):
            for row in range(self.grid_height):
                for column in range(self.grid_width):
                    views.append(view)
                    rows.append(row)
                    columns.append(column)
        row_tensor = torch.tensor(rows, dtype=torch.float32)
        column_tensor = torch.tensor(columns, dtype=torch.float32)
        fixed = sinusoidal_embedding(self.hidden_dim, row_tensor)
        fixed = fixed + sinusoidal_embedding(self.hidden_dim, column_tensor)
        # View parameters are added in forward so this registered tensor stays fixed.
        return fixed.reshape(1, 1, self.tokens_per_frame, self.hidden_dim)

    def _initialize_weights(self) -> None:
        def initialize(module: nn.Module) -> None:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        self.apply(initialize)
        for block in [*self.spatial_blocks, *self.temporal_blocks]:
            nn.init.zeros_(block.modulation[-1].weight)
            nn.init.zeros_(block.modulation[-1].bias)
        nn.init.zeros_(self.output_projection.modulation[-1].weight)
        nn.init.zeros_(self.output_projection.modulation[-1].bias)
        nn.init.zeros_(self.output_projection.output.weight)
        nn.init.zeros_(self.output_projection.output.bias)

    def _validate_inputs(
        self,
        noisy_future: torch.Tensor,
        history: torch.Tensor,
        memory: torch.Tensor,
        sigma: torch.Tensor,
        pose: torch.Tensor,
        language: torch.Tensor,
        language_mask: torch.Tensor,
        memory_mask: torch.Tensor,
        future_mask: torch.Tensor,
        frame_positions: torch.Tensor,
    ) -> None:
        tail = (self.num_views, self.grid_height, self.grid_width, self.value_dim)
        batch = noisy_future.shape[0]
        expected = {
            "noisy_future": (batch, self.max_prediction_horizon, *tail),
            "history": (batch, self.history_length, *tail),
            "memory": (batch, self.memory_length, *tail),
            "pose": (batch, self.total_frames, self.pose_dim),
            "memory_mask": (batch, self.memory_length),
            "future_mask": (batch, self.max_prediction_horizon),
            "frame_positions": (batch, self.total_frames),
        }
        actual = {
            "noisy_future": tuple(noisy_future.shape),
            "history": tuple(history.shape),
            "memory": tuple(memory.shape),
            "pose": tuple(pose.shape),
            "memory_mask": tuple(memory_mask.shape),
            "future_mask": tuple(future_mask.shape),
            "frame_positions": tuple(frame_positions.shape),
        }
        for name, shape in expected.items():
            if actual[name] != shape:
                raise ValueError(f"{name} must be {shape}, got {actual[name]}")
        if sigma.shape not in {
            torch.Size((batch,)),
            torch.Size((batch, self.max_prediction_horizon)),
        }:
            raise ValueError(
                "sigma must be [B] or [B,max_prediction_horizon], "
                f"got {tuple(sigma.shape)}"
            )
        if language.ndim != 3 or language.shape[0] != batch or language.shape[2] != self.language_dim:
            raise ValueError(
                f"language must be [B,L,{self.language_dim}], got {tuple(language.shape)}"
            )
        if tuple(language_mask.shape) != tuple(language.shape[:2]):
            raise ValueError("language_mask must match the first two language dimensions")
        if not future_mask.bool().any(dim=1).all():
            raise ValueError("every sample must contain at least one valid future frame")
        # Variable horizons are represented as a valid prefix followed by padding.
        if (future_mask[:, 1:].bool() & ~future_mask[:, :-1].bool()).any():
            raise ValueError("future_mask must be prefix-valid (True...True, False...False)")

    def build_temporal_attention_mask(
        self,
        memory_mask: torch.Tensor,
        future_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build clean-protected attention and return it with frame validity."""
        batch = future_mask.shape[0]
        history_valid = torch.ones(
            batch,
            self.history_length,
            device=future_mask.device,
            dtype=torch.bool,
        )
        frame_valid = torch.cat(
            (memory_mask.bool(), history_valid, future_mask.bool()), dim=1
        )
        attention = frame_valid[:, :, None] & frame_valid[:, None, :]
        clean_query = torch.arange(self.total_frames, device=future_mask.device) < self.clean_frames
        future_key = ~clean_query
        attention &= ~(clean_query[None, :, None] & future_key[None, None, :])
        # Invalid padded queries attend only themselves; they are zeroed after every pair.
        invalid = ~frame_valid
        diagonal = torch.eye(
            self.total_frames, device=future_mask.device, dtype=torch.bool
        )[None]
        attention = torch.where(invalid[:, :, None], diagonal, attention)
        return attention, frame_valid

    def _language_condition(
        self,
        language: torch.Tensor,
        language_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        projected = self.language_projection(language)
        mask = language_mask.bool().clone()
        if not mask.any(dim=1).all():
            raise ValueError("each sample needs at least one valid language token")
        if self.training and self.language_dropout > 0.0:
            dropped = torch.rand(len(projected), device=projected.device) < self.language_dropout
            if dropped.any():
                projected = projected.clone()
                mask = mask.clone()
                projected[dropped] = self.null_language.to(projected)
                mask[dropped] = False
                mask[dropped, 0] = True
        weights = mask.to(projected.dtype).unsqueeze(-1)
        pooled = (projected * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        return projected, mask, pooled

    def _frame_condition(
        self,
        sigma: torch.Tensor,
        pose: torch.Tensor,
        language_pooled: torch.Tensor,
        future_mask: torch.Tensor,
        frame_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = len(pose)
        if sigma.ndim == 1:
            future_sigma = sigma[:, None].expand(-1, self.max_prediction_horizon)
        else:
            future_sigma = sigma
        future_sigma = future_sigma * future_mask.to(future_sigma.dtype)
        frame_sigma = torch.cat(
            (
                torch.zeros(
                    batch,
                    self.clean_frames,
                    device=sigma.device,
                    dtype=sigma.dtype,
                ),
                future_sigma,
            ),
            dim=1,
        )
        time = self.diffusion_time_embedding(
            sinusoidal_embedding(self.hidden_dim, (frame_sigma * 1000.0).reshape(-1))
        ).reshape(batch, self.total_frames, self.hidden_dim)
        pose_condition = self.pose_embedding(pose)
        if self.training and self.pose_dropout > 0.0:
            dropped = torch.rand(batch, device=pose.device) < self.pose_dropout
            if dropped.any():
                pose_condition = pose_condition.clone()
                pose_condition[dropped] = self.null_pose.to(pose_condition)
        position = self.frame_position_projection(
            sinusoidal_embedding(self.hidden_dim, frame_positions.reshape(-1))
        ).reshape(batch, self.total_frames, self.hidden_dim)
        role = self.frame_role_embedding(self.frame_roles)[None].to(time)
        condition = time + pose_condition + language_pooled[:, None] + role
        return condition, position

    def forward(
        self,
        noisy_future: torch.Tensor,
        history: torch.Tensor,
        memory: torch.Tensor,
        sigma: torch.Tensor,
        pose: torch.Tensor,
        language: torch.Tensor,
        language_mask: torch.Tensor,
        memory_mask: torch.Tensor,
        future_mask: torch.Tensor,
        frame_positions: torch.Tensor,
    ) -> torch.Tensor:
        self._validate_inputs(
            noisy_future,
            history,
            memory,
            sigma,
            pose,
            language,
            language_mask,
            memory_mask,
            future_mask,
            frame_positions,
        )
        batch = len(noisy_future)
        temporal_mask, frame_valid = self.build_temporal_attention_mask(
            memory_mask, future_mask
        )
        language, language_mask, language_pooled = self._language_condition(
            language, language_mask
        )
        condition, temporal_position = self._frame_condition(
            sigma, pose, language_pooled, future_mask, frame_positions
        )

        full_latent = torch.cat((memory, history, noisy_future), dim=1)
        hidden = self.input_projection(full_latent).reshape(
            batch, self.total_frames, self.tokens_per_frame, self.hidden_dim
        )
        view = self.view_embedding[:, None, None].expand(
            self.num_views, self.grid_height, self.grid_width, self.hidden_dim
        ).reshape(1, 1, self.tokens_per_frame, self.hidden_dim)
        hidden = hidden + self.spatial_position.to(hidden) + view.to(hidden)
        hidden = hidden + temporal_position[:, :, None]
        hidden = hidden * frame_valid[:, :, None, None].to(hidden.dtype)

        spatial_language = language[:, None].expand(
            batch, self.total_frames, language.shape[1], self.hidden_dim
        ).reshape(batch * self.total_frames, language.shape[1], self.hidden_dim)
        spatial_language_mask = language_mask[:, None].expand(
            batch, self.total_frames, language_mask.shape[1]
        ).reshape(batch * self.total_frames, language_mask.shape[1])
        temporal_attention_mask = temporal_mask.repeat_interleave(
            self.tokens_per_frame, dim=0
        )

        for spatial_block, temporal_block in zip(
            self.spatial_blocks, self.temporal_blocks
        ):
            spatial_value = hidden.reshape(
                batch * self.total_frames, self.tokens_per_frame, self.hidden_dim
            )
            spatial_condition = condition.reshape(
                batch * self.total_frames, self.hidden_dim
            )
            if self.gradient_checkpointing and self.training:
                spatial_value = checkpoint(
                    spatial_block,
                    spatial_value,
                    spatial_condition,
                    spatial_language,
                    spatial_language_mask,
                    use_reentrant=False,
                )
            else:
                spatial_value = spatial_block(
                    spatial_value,
                    spatial_condition,
                    spatial_language,
                    spatial_language_mask,
                )
            hidden = spatial_value.reshape(
                batch, self.total_frames, self.tokens_per_frame, self.hidden_dim
            )

            temporal_value = hidden.permute(0, 2, 1, 3).reshape(
                batch * self.tokens_per_frame, self.total_frames, self.hidden_dim
            )
            temporal_condition = condition[:, None].expand(
                batch,
                self.tokens_per_frame,
                self.total_frames,
                self.hidden_dim,
            ).reshape(
                batch * self.tokens_per_frame,
                self.total_frames,
                self.hidden_dim,
            )
            if self.gradient_checkpointing and self.training:
                temporal_value = checkpoint(
                    temporal_block,
                    temporal_value,
                    temporal_condition,
                    temporal_attention_mask,
                    use_reentrant=False,
                )
            else:
                temporal_value = temporal_block(
                    temporal_value,
                    temporal_condition,
                    temporal_attention_mask,
                )
            hidden = temporal_value.reshape(
                batch, self.tokens_per_frame, self.total_frames, self.hidden_dim
            ).permute(0, 2, 1, 3)
            hidden = hidden * frame_valid[:, :, None, None].to(hidden.dtype)

        output = self.output_projection(
            hidden.reshape(batch * self.total_frames, self.tokens_per_frame, self.hidden_dim),
            condition.reshape(batch * self.total_frames, self.hidden_dim),
        ).reshape(
            batch,
            self.total_frames,
            self.num_views,
            self.grid_height,
            self.grid_width,
            self.value_dim,
        )
        future = output[:, self.clean_frames :]
        return future * future_mask[:, :, None, None, None, None].to(future.dtype)


__all__ = ["IRASimVLMLatentDiT", "sinusoidal_embedding"]
