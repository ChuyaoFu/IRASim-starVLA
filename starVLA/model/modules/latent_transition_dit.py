"""Compact action-conditioned DiT for TokenWorld latent dynamics tests."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Create sinusoidal timestep embeddings."""
    half = dim // 2
    frequencies = torch.exp(
        -math.log(max_period)
        * torch.arange(half, dtype=torch.float32, device=timesteps.device)
        / max(half, 1)
    )
    arguments = timesteps.float()[:, None] * frequencies[None]
    embedding = torch.cat((torch.cos(arguments), torch.sin(arguments)), dim=-1)
    if dim % 2:
        embedding = torch.cat((embedding, torch.zeros_like(embedding[:, :1])), dim=-1)
    return embedding


class LatentTransitionDiT(nn.Module):
    """Denoise a future latent conditioned on current latent and robot inputs.

    Latents use ``[B, views, spatial_tokens, value_dim]``.  E2 has
    ``value_dim=96``; E1 concatenates four 96-channel streams so both variants
    retain the same 3x108 attention-token topology.
    """

    def __init__(
        self,
        value_dim: int,
        num_views: int = 3,
        tokens_per_view: int = 108,
        action_dim: int = 14,
        state_dim: int = 14,
        num_tasks: int = 4,
        hidden_dim: int = 384,
        depth: int = 6,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.value_dim = int(value_dim)
        self.num_views = int(num_views)
        self.tokens_per_view = int(tokens_per_view)
        self.action_dim = int(action_dim)
        self.state_dim = int(state_dim)
        self.num_tasks = int(num_tasks)
        self.hidden_dim = int(hidden_dim)
        self.depth = int(depth)
        self.num_heads = int(num_heads)

        self.noisy_projection = nn.Linear(self.value_dim, self.hidden_dim)
        self.current_projection = nn.Linear(self.value_dim, self.hidden_dim)
        self.action_projection = nn.Sequential(
            nn.Linear(self.action_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.state_projection = nn.Sequential(
            nn.Linear(self.state_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.time_projection = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.task_embedding = nn.Embedding(self.num_tasks, self.hidden_dim)
        self.view_embedding = nn.Parameter(
            torch.zeros(1, self.num_views, 1, self.hidden_dim)
        )
        self.spatial_embedding = nn.Parameter(
            torch.zeros(1, 1, self.tokens_per_view, self.hidden_dim)
        )
        layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=self.num_heads,
            dim_feedforward=int(round(self.hidden_dim * mlp_ratio)),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=self.depth)
        self.output_norm = nn.LayerNorm(self.hidden_dim)
        self.output_projection = nn.Linear(self.hidden_dim, self.value_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.view_embedding, std=0.02)
        nn.init.normal_(self.spatial_embedding, std=0.02)
        # A zero output is the stable DiT initialization for both v-prediction
        # and the deterministic normalized-target baseline.
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def _validate(self, tensor: torch.Tensor, name: str) -> None:
        expected = (self.num_views, self.tokens_per_view, self.value_dim)
        if tensor.ndim != 4 or tuple(tensor.shape[1:]) != expected:
            raise ValueError(f"{name} must be [B,{expected}], got {tuple(tensor.shape)}")

    def forward(
        self,
        noisy_future: torch.Tensor,
        current: torch.Tensor,
        timesteps: torch.Tensor,
        action: torch.Tensor,
        state: torch.Tensor,
        task_id: torch.Tensor,
        use_action: bool = True,
    ) -> torch.Tensor:
        self._validate(noisy_future, "noisy_future")
        self._validate(current, "current")
        batch_size = noisy_future.shape[0]
        if tuple(action.shape) != (batch_size, self.action_dim):
            raise ValueError(f"action must be [{batch_size},{self.action_dim}]")
        if tuple(state.shape) != (batch_size, self.state_dim):
            raise ValueError(f"state must be [{batch_size},{self.state_dim}]")
        if tuple(timesteps.shape) != (batch_size,):
            raise ValueError(f"timesteps must be [{batch_size}]")

        hidden = self.noisy_projection(noisy_future) + self.current_projection(current)
        hidden = hidden + self.view_embedding + self.spatial_embedding
        condition = self.time_projection(timestep_embedding(timesteps, self.hidden_dim))
        condition = condition + self.state_projection(state) + self.task_embedding(task_id)
        if use_action:
            condition = condition + self.action_projection(action)
        hidden = hidden + condition[:, None, None]
        hidden = hidden.reshape(
            batch_size,
            self.num_views * self.tokens_per_view,
            self.hidden_dim,
        )
        hidden = self.blocks(hidden)
        output = self.output_projection(self.output_norm(hidden))
        return output.reshape(
            batch_size,
            self.num_views,
            self.tokens_per_view,
            self.value_dim,
        )


__all__ = ["LatentTransitionDiT", "timestep_embedding"]
