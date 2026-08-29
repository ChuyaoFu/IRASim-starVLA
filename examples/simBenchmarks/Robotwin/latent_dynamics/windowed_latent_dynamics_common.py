"""Shared contracts for conditional-bidirectional oracle trajectory replay."""

from __future__ import annotations

import math
from pathlib import Path

import torch

from latent_dynamics_common import (
    atomic_json_dump,
    atomic_torch_save,
    denormalize,
    distributed_info,
    load_sequence_index,
    load_sequence_stats,
    normalize,
    pack_latents,
    records_for_split,
    sha256_file,
)
from starVLA.model.modules.conditional_bidirectional_latent_dit import (
    ConditionalBidirectionalLatentDiT,
)


WINDOWED_DYNAMICS_CHECKPOINT_VERSION = 2
WINDOWED_TRAINING_METHODS = ("deterministic", "diffusion")
ORACLE_REPLAY_HORIZONS = (1, 4, 8, 16)


class EpisodeWindowStore:
    """Preload episode shards and expose contiguous history/future windows.

    A reference ``(episode, start)`` maps to:

    * history: ``z[start : start + H]``;
    * future: ``z[start + H : start + H + K]``;
    * action: transitions beginning at the last history frame; and
    * state: only the last observed state, never a future state.
    """

    def __init__(
        self,
        records: list[dict],
        latent_method: str,
        history_length: int,
        prediction_horizon: int,
        grid_height: int = 9,
        grid_width: int = 12,
    ) -> None:
        self.history_length = int(history_length)
        self.prediction_horizon = int(prediction_horizon)
        self.grid_height = int(grid_height)
        self.grid_width = int(grid_width)
        self.episodes: list[dict] = []
        references = []
        for record_index, record in enumerate(records):
            payload = torch.load(record["absolute_path"], map_location="cpu", weights_only=True)
            cached = payload["latents"][latent_method]
            latent_count = 4 if cached.ndim == 5 else 1
            packed = pack_latents(cached, latent_count).contiguous()
            if packed.shape[2] != self.grid_height * self.grid_width:
                raise ValueError(
                    f"Expected {self.grid_height}x{self.grid_width} latent grid, "
                    f"got {tuple(packed.shape)} in {record['absolute_path']}"
                )
            latents = packed.reshape(
                packed.shape[0],
                packed.shape[1],
                self.grid_height,
                self.grid_width,
                packed.shape[-1],
            )
            episode = {
                "latents": latents,
                "actions": payload["actions"].float().contiguous(),
                "states": payload["states"].float().contiguous(),
                "task_id": int(record["task_id"]),
                "record": record,
            }
            self.episodes.append(episode)
            window_length = self.history_length + self.prediction_horizon
            references.extend(
                (record_index, start)
                for start in range(max(len(latents) - window_length + 1, 0))
            )
        if not references:
            raise ValueError("Window store is empty")
        self.references = torch.tensor(references, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.references)

    def batch(self, references: torch.Tensor, device: torch.device) -> dict[str, torch.Tensor]:
        history, future, action, state, task_id = [], [], [], [], []
        for episode_index, start in references.tolist():
            episode = self.episodes[episode_index]
            history_end = start + self.history_length
            future_end = history_end + self.prediction_horizon
            action_start = history_end - 1
            history.append(episode["latents"][start:history_end])
            future.append(episode["latents"][history_end:future_end])
            action.append(
                episode["actions"][action_start : action_start + self.prediction_horizon]
            )
            state.append(episode["states"][history_end - 1])
            task_id.append(episode["task_id"])
        return {
            "history": torch.stack(history).to(device=device, non_blocking=True),
            "future": torch.stack(future).to(device=device, non_blocking=True),
            "action": torch.stack(action).to(device=device, non_blocking=True),
            "state": torch.stack(state).to(device=device, non_blocking=True),
            "task_id": torch.tensor(task_id, dtype=torch.long, device=device),
        }


def normalize_window_batch(
    batch: dict[str, torch.Tensor],
    stats: dict,
    latent_method: str,
    normalize_latents: bool,
) -> dict[str, torch.Tensor]:
    result = dict(batch)
    if normalize_latents:
        result["history"] = normalize(batch["history"].float(), stats, latent_method)
        result["future"] = normalize(batch["future"].float(), stats, latent_method)
    else:
        result["history"] = batch["history"].float()
        result["future"] = batch["future"].float()
    result["action"] = normalize(batch["action"].float(), stats, "action")
    result["state"] = normalize(batch["state"].float(), stats, "state")
    return result


class WanVelocityFlow:
    """LightEWM/Wan rectified-flow schedule with velocity target ``eps - x``."""

    def __init__(self, shift: float = 5.0) -> None:
        if shift <= 0:
            raise ValueError("shift must be positive")
        self.shift = float(shift)

    def shifted_sigma(self, sigma: torch.Tensor) -> torch.Tensor:
        return self.shift * sigma / (1.0 + (self.shift - 1.0) * sigma)

    def sample_sigma(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        uniform = torch.rand(batch_size, device=device, dtype=dtype, generator=generator)
        return self.shifted_sigma(uniform)

    @staticmethod
    def add_noise(
        clean: torch.Tensor, noise: torch.Tensor, sigma: torch.Tensor
    ) -> torch.Tensor:
        aligned = sigma.reshape(len(sigma), *((1,) * (clean.ndim - 1)))
        return (1.0 - aligned) * clean + aligned * noise

    @staticmethod
    def training_target(clean: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return noise - clean

    @torch.no_grad()
    def sample(
        self,
        model: ConditionalBidirectionalLatentDiT,
        history: torch.Tensor,
        action: torch.Tensor,
        state: torch.Tensor,
        task_id: torch.Tensor,
        sampling_steps: int,
        initial_noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if sampling_steps < 1:
            raise ValueError("sampling_steps must be positive")
        shape = (
            len(history),
            model.prediction_horizon,
            model.num_views,
            model.grid_height,
            model.grid_width,
            model.value_dim,
        )
        value = (
            torch.randn(shape, device=history.device, dtype=history.dtype)
            if initial_noise is None
            else initial_noise.clone()
        )
        base_sigmas = torch.linspace(
            1.0,
            0.0,
            sampling_steps + 1,
            device=history.device,
            dtype=history.dtype,
        )
        sigmas = self.shifted_sigma(base_sigmas)
        for index in range(sampling_steps):
            sigma = torch.full(
                (len(history),),
                float(sigmas[index]),
                device=history.device,
                dtype=history.dtype,
            )
            velocity = model(value, history, sigma, action, state, task_id)
            step = sigmas[index + 1] - sigmas[index]
            value = value + step * velocity
        return value


def windowed_model_config(
    value_dim: int,
    num_tasks: int,
    history_length: int,
    prediction_horizon: int,
    hidden_dim: int,
    depth: int,
    num_heads: int,
    patch_size: int,
    gradient_checkpointing: bool,
    num_views: int = 3,
    grid_height: int = 9,
    grid_width: int = 12,
) -> dict:
    return {
        "value_dim": int(value_dim),
        "num_views": int(num_views),
        "grid_height": int(grid_height),
        "grid_width": int(grid_width),
        "history_length": int(history_length),
        "prediction_horizon": int(prediction_horizon),
        "action_dim": 14,
        "state_dim": 14,
        "num_tasks": int(num_tasks),
        "hidden_dim": int(hidden_dim),
        "depth": int(depth),
        "num_heads": int(num_heads),
        "mlp_ratio": 4.0,
        "patch_size": (int(patch_size), int(patch_size)),
        "attention_mode": "first_frame_causal",
        "action_group_mask": "group_diagonal",
        "gradient_checkpointing": bool(gradient_checkpointing),
        "eps": 1.0e-6,
    }


def instantiate_windowed_model(config: dict) -> ConditionalBidirectionalLatentDiT:
    return ConditionalBidirectionalLatentDiT(**config)


def count_model_parameters(config: dict) -> int:
    model = instantiate_windowed_model(config)
    return sum(parameter.numel() for parameter in model.parameters())


__all__ = [
    "EpisodeWindowStore",
    "ORACLE_REPLAY_HORIZONS",
    "WINDOWED_DYNAMICS_CHECKPOINT_VERSION",
    "WINDOWED_TRAINING_METHODS",
    "WanVelocityFlow",
    "atomic_json_dump",
    "atomic_torch_save",
    "count_model_parameters",
    "denormalize",
    "distributed_info",
    "instantiate_windowed_model",
    "load_sequence_index",
    "load_sequence_stats",
    "normalize",
    "normalize_window_batch",
    "records_for_split",
    "sha256_file",
    "windowed_model_config",
]
