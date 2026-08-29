"""Contracts and diffusion utilities for the TokenWorld dynamics study."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import torch

from starVLA.model.modules.latent_transition_dit import LatentTransitionDiT


SEQUENCE_CACHE_VERSION = 1
DYNAMICS_CHECKPOINT_VERSION = 1
LATENT_METHODS = ("e1_multi_latent_oracle", "e2_final_single_latent")
TRAIN_METHODS = ("deterministic", "diffusion", "diffusion_no_action")
ROLLOUT_HORIZONS = (1, 4, 8, 16)


def atomic_json_dump(value: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with open(temporary, "w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def atomic_torch_save(value: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    torch.save(value, temporary)
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def distributed_info() -> tuple[int, int, int]:
    return (
        int(os.environ.get("RANK", "0")),
        int(os.environ.get("WORLD_SIZE", "1")),
        int(os.environ.get("LOCAL_RANK", "0")),
    )


def load_sequence_index(cache_root: Path) -> dict:
    with open(cache_root / "index.json", "r") as handle:
        index = json.load(handle)
    if int(index.get("version", -1)) != SEQUENCE_CACHE_VERSION:
        raise ValueError(f"Unsupported sequence cache version: {index.get('version')}")
    return index


def load_sequence_stats(cache_root: Path) -> dict:
    payload = torch.load(cache_root / "train_stats.pt", map_location="cpu", weights_only=True)
    if int(payload.get("version", -1)) != SEQUENCE_CACHE_VERSION:
        raise ValueError("Unsupported sequence statistics")
    return payload


def records_for_split(cache_root: Path, split: str) -> list[dict]:
    index = load_sequence_index(cache_root)
    records = [dict(row) for row in index["records"] if row["split"] == split]
    for row in records:
        row["absolute_path"] = str(cache_root / row["path"])
    if not records:
        raise ValueError(f"No {split} records in {cache_root}")
    return records


def pack_latents(latents: torch.Tensor, latent_count: int) -> torch.Tensor:
    """Convert E1/E2 cache tensors to [T,V,N,count*D]."""
    if latent_count == 1:
        if latents.ndim != 4:
            raise ValueError(f"E2 latents must be [T,V,N,D], got {tuple(latents.shape)}")
        return latents
    if latents.ndim != 5 or latents.shape[2] != latent_count:
        raise ValueError(
            f"E1 latents must be [T,V,{latent_count},N,D], got {tuple(latents.shape)}"
        )
    return latents.permute(0, 1, 3, 2, 4).reshape(
        latents.shape[0],
        latents.shape[1],
        latents.shape[3],
        latent_count * latents.shape[4],
    )


def unpack_latents(packed: torch.Tensor, latent_count: int, latent_dim: int) -> torch.Tensor:
    """Inverse of :func:`pack_latents`, preserving an optional batch prefix."""
    if latent_count == 1:
        return packed
    prefix = packed.shape[:-3]
    views, tokens, channels = packed.shape[-3:]
    if channels != latent_count * latent_dim:
        raise ValueError(f"Packed channel mismatch: {channels}")
    return packed.reshape(*prefix, views, tokens, latent_count, latent_dim).permute(
        *range(len(prefix)),
        len(prefix),
        len(prefix) + 2,
        len(prefix) + 1,
        len(prefix) + 3,
    )


def normalize(value: torch.Tensor, stats: dict, key: str) -> torch.Tensor:
    mean = stats[key]["mean"].to(device=value.device, dtype=value.dtype)
    std = stats[key]["std"].to(device=value.device, dtype=value.dtype)
    while mean.ndim < value.ndim:
        mean = mean.unsqueeze(0)
        std = std.unsqueeze(0)
    return (value - mean) / std.clamp_min(1.0e-6)


def denormalize(value: torch.Tensor, stats: dict, key: str) -> torch.Tensor:
    mean = stats[key]["mean"].to(device=value.device, dtype=value.dtype)
    std = stats[key]["std"].to(device=value.device, dtype=value.dtype)
    while mean.ndim < value.ndim:
        mean = mean.unsqueeze(0)
        std = std.unsqueeze(0)
    return value * std + mean


def cosine_beta_schedule(steps: int, s: float = 0.008) -> torch.Tensor:
    x = torch.linspace(0, steps, steps + 1, dtype=torch.float64)
    cumulative = torch.cos(((x / steps) + s) / (1 + s) * math.pi * 0.5).square()
    cumulative = cumulative / cumulative[0]
    betas = 1.0 - cumulative[1:] / cumulative[:-1]
    return betas.clamp(1.0e-5, 0.999).float()


class VPredictionSchedule:
    def __init__(self, steps: int, device: torch.device | str) -> None:
        self.steps = int(steps)
        betas = cosine_beta_schedule(self.steps).to(device)
        self.alpha_bars = torch.cumprod(1.0 - betas, dim=0)

    def coefficients(self, timesteps: torch.Tensor, ndim: int) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = self.alpha_bars[timesteps]
        shape = (len(timesteps),) + (1,) * (ndim - 1)
        return alpha.sqrt().reshape(shape), (1.0 - alpha).sqrt().reshape(shape)

    def noisy_and_velocity(
        self,
        clean: torch.Tensor,
        timesteps: torch.Tensor,
        noise: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sqrt_alpha, sqrt_one_minus = self.coefficients(timesteps, clean.ndim)
        noisy = sqrt_alpha * clean + sqrt_one_minus * noise
        velocity = sqrt_alpha * noise - sqrt_one_minus * clean
        return noisy, velocity

    def clean_from_velocity(
        self,
        noisy: torch.Tensor,
        velocity: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        sqrt_alpha, sqrt_one_minus = self.coefficients(timesteps, noisy.ndim)
        return sqrt_alpha * noisy - sqrt_one_minus * velocity

    @torch.no_grad()
    def sample(
        self,
        model: LatentTransitionDiT,
        current: torch.Tensor,
        action: torch.Tensor,
        state: torch.Tensor,
        task_id: torch.Tensor,
        sampling_steps: int,
        use_action: bool,
        initial_noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        value = torch.randn_like(current) if initial_noise is None else initial_noise.clone()
        schedule = torch.linspace(
            self.steps - 1,
            0,
            steps=min(int(sampling_steps), self.steps),
            device=current.device,
        ).round().long().unique_consecutive()
        for index, timestep in enumerate(schedule):
            times = torch.full(
                (len(current),), int(timestep), device=current.device, dtype=torch.long
            )
            velocity = model(value, current, times, action, state, task_id, use_action)
            sqrt_alpha, sqrt_one_minus = self.coefficients(times, value.ndim)
            clean = sqrt_alpha * value - sqrt_one_minus * velocity
            epsilon = sqrt_alpha * velocity + sqrt_one_minus * value
            if index + 1 == len(schedule):
                value = clean
            else:
                next_times = torch.full_like(times, int(schedule[index + 1]))
                next_alpha, next_one_minus = self.coefficients(next_times, value.ndim)
                value = next_alpha * clean + next_one_minus * epsilon
        return value


def model_config(
    value_dim: int,
    num_tasks: int,
    hidden_dim: int,
    depth: int,
    num_heads: int,
    num_views: int = 3,
    tokens_per_view: int = 108,
) -> dict:
    return {
        "value_dim": int(value_dim),
        "num_views": int(num_views),
        "tokens_per_view": int(tokens_per_view),
        "action_dim": 14,
        "state_dim": 14,
        "num_tasks": int(num_tasks),
        "hidden_dim": int(hidden_dim),
        "depth": int(depth),
        "num_heads": int(num_heads),
        "dropout": 0.0,
    }


def instantiate_model(config: dict) -> LatentTransitionDiT:
    return LatentTransitionDiT(**config)


__all__ = [
    "DYNAMICS_CHECKPOINT_VERSION",
    "LATENT_METHODS",
    "ROLLOUT_HORIZONS",
    "SEQUENCE_CACHE_VERSION",
    "TRAIN_METHODS",
    "VPredictionSchedule",
    "atomic_json_dump",
    "atomic_torch_save",
    "denormalize",
    "distributed_info",
    "instantiate_model",
    "load_sequence_index",
    "load_sequence_stats",
    "model_config",
    "normalize",
    "pack_latents",
    "records_for_split",
    "sha256_file",
    "unpack_latents",
]
