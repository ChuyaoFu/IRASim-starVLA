"""Data and rectified-flow contracts for the IRASim-style VLM world model."""

from __future__ import annotations

import json
from collections import OrderedDict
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
from starVLA.model.modules.irasim_vlm_latent_dit import IRASimVLMLatentDiT


IRASIM_VLM_CHECKPOINT_VERSION = 1
QWEN_LANGUAGE_CACHE_VERSION = 1
DEFAULT_HORIZONS = (8, 16, 24, 32)


def parse_int_tuple(value: str) -> tuple[int, ...]:
    result = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not result or min(result) < 1 or len(set(result)) != len(result):
        raise ValueError(f"Expected distinct positive comma-separated integers, got {value!r}")
    return tuple(sorted(result))


def parse_float_tuple(value: str, expected_length: int) -> tuple[float, ...]:
    result = tuple(float(part.strip()) for part in value.split(",") if part.strip())
    if len(result) != expected_length or min(result) < 0.0 or sum(result) <= 0.0:
        raise ValueError(
            f"Expected {expected_length} non-negative weights with positive sum, got {value!r}"
        )
    total = sum(result)
    return tuple(weight / total for weight in result)


class QwenLanguageBank:
    """Frozen Qwen token features, indexed in the sequence cache's task order."""

    def __init__(self, path: Path, task_names: list[str]) -> None:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if int(payload.get("version", -1)) != QWEN_LANGUAGE_CACHE_VERSION:
            raise ValueError(f"Unsupported language-cache version in {path}")
        cached_names = list(payload["task_names"])
        if len(cached_names) != len(set(cached_names)):
            raise ValueError("Language cache contains duplicate task names")
        lookup = {name: index for index, name in enumerate(cached_names)}
        missing = [name for name in task_names if name not in lookup]
        if missing:
            raise ValueError(f"Language cache is missing {len(missing)} tasks: {missing[:5]}")
        order = torch.tensor([lookup[name] for name in task_names], dtype=torch.long)
        self.features = payload["token_features"][order].float().contiguous()
        self.mask = payload["attention_mask"][order].bool().contiguous()
        self.task_names = list(task_names)
        self.feature_dim = int(self.features.shape[-1])
        self.path = Path(path)

    def batch(self, task_id: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        indices = task_id.detach().to(device="cpu", dtype=torch.long)
        return (
            self.features[indices].to(device=device, non_blocking=True),
            self.mask[indices].to(device=device, non_blocking=True),
        )


class VariableHorizonEpisodeStore:
    """Stream 50-Hz episode shards and construct aligned 10-Hz windows.

    A sample with future start ``f`` uses:

    * history vision/pose at ``f-H*s, ..., f-s``;
    * future vision/pose at ``f, f+s, ..., f+(K-1)*s``; and
    * optional memory before local history, spaced by ``memory_stride*s``.

    Crucially, future pose comes from ``observation.state`` at the exact same
    indices as future vision.  The redundant ``action`` column is checked
    against state and is never used as a prediction target.
    """

    def __init__(
        self,
        records: list[dict],
        latent_method: str = "e2_final_single_latent",
        history_length: int = 4,
        memory_length: int = 4,
        horizons: tuple[int, ...] = DEFAULT_HORIZONS,
        frame_stride: int = 5,
        memory_stride: int = 10,
        grid_height: int = 9,
        grid_width: int = 12,
        lru_episodes: int = 8,
        verify_action_equals_state: bool = True,
    ) -> None:
        if history_length < 1 or memory_length < 0:
            raise ValueError("history_length must be positive and memory_length non-negative")
        if frame_stride < 1 or memory_stride < 1:
            raise ValueError("frame_stride and memory_stride must be positive")
        if not horizons or min(horizons) < 1:
            raise ValueError("horizons must be positive")
        self.records = [dict(record) for record in records]
        self.latent_method = str(latent_method)
        self.history_length = int(history_length)
        self.memory_length = int(memory_length)
        self.horizons = tuple(sorted(set(map(int, horizons))))
        self.max_horizon = max(self.horizons)
        self.frame_stride = int(frame_stride)
        self.memory_stride = int(memory_stride)
        self.grid_height = int(grid_height)
        self.grid_width = int(grid_width)
        self.lru_episodes = max(int(lru_episodes), 1)
        self.verify_action_equals_state = bool(verify_action_equals_state)
        self._cache: OrderedDict[int, dict] = OrderedDict()
        self._eligible: dict[int, list[int]] = {}
        for horizon in self.horizons:
            eligible = [
                index
                for index, record in enumerate(self.records)
                if self._start_count(record, horizon) > 0
            ]
            if not eligible:
                raise ValueError(f"No episodes support horizon {horizon}")
            self._eligible[horizon] = eligible

    def _frame_count(self, record: dict) -> int:
        return int(record.get("num_frames", record.get("episode_length", 0)))

    def _start_bounds(self, record: dict, horizon: int) -> tuple[int, int]:
        minimum = self.history_length * self.frame_stride
        maximum = self._frame_count(record) - 1 - (horizon - 1) * self.frame_stride
        return minimum, maximum

    def _start_count(self, record: dict, horizon: int) -> int:
        minimum, maximum = self._start_bounds(record, horizon)
        return max((maximum - minimum) // self.frame_stride + 1, 0)

    def window_count(self, horizon: int) -> int:
        return sum(self._start_count(self.records[index], horizon) for index in self._eligible[horizon])

    def sample_references(
        self,
        horizon: int,
        batch_size: int,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """Sample episodes uniformly, then sample a valid start within each episode."""
        eligible = self._eligible[int(horizon)]
        episode_draw = torch.randint(len(eligible), (batch_size,), generator=generator)
        references = []
        for draw in episode_draw.tolist():
            episode_index = eligible[draw]
            record = self.records[episode_index]
            minimum, _ = self._start_bounds(record, horizon)
            count = self._start_count(record, horizon)
            offset = int(torch.randint(count, (1,), generator=generator))
            references.append((episode_index, minimum + offset * self.frame_stride))
        return torch.tensor(references, dtype=torch.long)

    def validation_references(
        self,
        horizon: int,
        max_per_episode: int = 1,
        max_total: int = 0,
    ) -> torch.Tensor:
        references = []
        for episode_index in self._eligible[int(horizon)]:
            record = self.records[episode_index]
            minimum, maximum = self._start_bounds(record, horizon)
            count = self._start_count(record, horizon)
            take = count if max_per_episode <= 0 else min(count, max_per_episode)
            if take == 1:
                starts = [minimum + ((count - 1) // 2) * self.frame_stride]
            else:
                offsets = torch.linspace(0, count - 1, take).round().long().tolist()
                starts = [minimum + int(offset) * self.frame_stride for offset in offsets]
            references.extend((episode_index, min(start, maximum)) for start in starts)
            if max_total > 0 and len(references) >= max_total:
                references = references[:max_total]
                break
        if not references:
            raise ValueError(f"No validation references for horizon {horizon}")
        return torch.tensor(references, dtype=torch.long)

    def _load_episode(self, episode_index: int) -> dict:
        if episode_index in self._cache:
            payload = self._cache.pop(episode_index)
            self._cache[episode_index] = payload
            return payload
        record = self.records[episode_index]
        raw = torch.load(record["absolute_path"], map_location="cpu", weights_only=True)
        cached = raw["latents"][self.latent_method]
        latent_count = 4 if cached.ndim == 5 else 1
        packed = pack_latents(cached, latent_count).contiguous()
        if packed.shape[2] != self.grid_height * self.grid_width:
            raise ValueError(
                f"Expected {self.grid_height}x{self.grid_width} grid in {record['absolute_path']}, "
                f"got {tuple(packed.shape)}"
            )
        latents = packed.reshape(
            packed.shape[0],
            packed.shape[1],
            self.grid_height,
            self.grid_width,
            packed.shape[-1],
        )
        states = raw["states"].float().contiguous()
        actions = raw.get("actions")
        if self.verify_action_equals_state:
            if actions is None or actions.shape != states.shape or not torch.equal(actions.float(), states):
                maximum_error = (
                    float((actions.float() - states).abs().max())
                    if actions is not None and actions.shape == states.shape
                    else float("inf")
                )
                raise ValueError(
                    "Dataset contract violation: action must exactly equal observation.state; "
                    f"episode={record['absolute_path']} max_abs_error={maximum_error}"
                )
        if "timestamps" in raw:
            timestamps = raw["timestamps"].float().contiguous()
        else:
            timestamps = torch.arange(len(states), dtype=torch.float32) / 50.0
        payload = {"latents": latents, "states": states, "timestamps": timestamps}
        self._cache[episode_index] = payload
        while len(self._cache) > self.lru_episodes:
            self._cache.popitem(last=False)
        return payload

    def batch(
        self,
        references: torch.Tensor,
        horizon: int,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        horizon = int(horizon)
        if horizon not in self.horizons:
            raise ValueError(f"Unsupported horizon {horizon}; expected one of {self.horizons}")
        memories = []
        histories = []
        futures = []
        poses = []
        memory_masks = []
        future_masks = []
        positions = []
        task_ids = []
        for episode_index, future_start in references.tolist():
            episode = self._load_episode(episode_index)
            history_start = future_start - self.history_length * self.frame_stride
            history_indices = list(range(history_start, future_start, self.frame_stride))
            future_indices = [future_start + index * self.frame_stride for index in range(horizon)]
            memory_indices = [
                history_start
                - (self.memory_length - index) * self.memory_stride * self.frame_stride
                for index in range(self.memory_length)
            ]
            valid_memory = [index >= 0 for index in memory_indices]

            latent_shape = episode["latents"].shape[1:]
            memory = torch.zeros(self.memory_length, *latent_shape, dtype=episode["latents"].dtype)
            memory_pose = torch.zeros(self.memory_length, episode["states"].shape[-1])
            memory_position = torch.zeros(self.memory_length)
            anchor_time = episode["timestamps"][future_start]
            for slot, (index, valid) in enumerate(zip(memory_indices, valid_memory)):
                if valid:
                    memory[slot] = episode["latents"][index]
                    memory_pose[slot] = episode["states"][index]
                    memory_position[slot] = episode["timestamps"][index] - anchor_time

            history = episode["latents"][history_indices]
            history_pose = episode["states"][history_indices]
            history_position = episode["timestamps"][history_indices] - anchor_time
            future = torch.zeros(self.max_horizon, *latent_shape, dtype=episode["latents"].dtype)
            future[:horizon] = episode["latents"][future_indices]
            future_pose = torch.zeros(self.max_horizon, episode["states"].shape[-1])
            future_pose[:horizon] = episode["states"][future_indices]
            future_position = torch.zeros(self.max_horizon)
            future_position[:horizon] = episode["timestamps"][future_indices] - anchor_time

            memories.append(memory)
            histories.append(history)
            futures.append(future)
            poses.append(torch.cat((memory_pose, history_pose, future_pose), dim=0))
            memory_masks.append(torch.tensor(valid_memory, dtype=torch.bool))
            valid_future = torch.zeros(self.max_horizon, dtype=torch.bool)
            valid_future[:horizon] = True
            future_masks.append(valid_future)
            positions.append(
                torch.cat((memory_position, history_position, future_position), dim=0)
            )
            task_ids.append(int(self.records[episode_index]["task_id"]))
        return {
            "memory": torch.stack(memories).to(device=device, non_blocking=True),
            "history": torch.stack(histories).to(device=device, non_blocking=True),
            "future": torch.stack(futures).to(device=device, non_blocking=True),
            "pose": torch.stack(poses).to(device=device, non_blocking=True),
            "memory_mask": torch.stack(memory_masks).to(device=device, non_blocking=True),
            "future_mask": torch.stack(future_masks).to(device=device, non_blocking=True),
            "frame_positions": torch.stack(positions).to(device=device, non_blocking=True),
            "task_id": torch.tensor(task_ids, dtype=torch.long, device=device),
        }


def normalize_irasim_vlm_batch(
    batch: dict[str, torch.Tensor],
    stats: dict,
    latent_method: str,
    normalize_latents: bool = True,
) -> dict[str, torch.Tensor]:
    result = dict(batch)
    for key in ("memory", "history", "future"):
        value = batch[key].float()
        result[key] = normalize(value, stats, latent_method) if normalize_latents else value
    memory_valid = batch["memory_mask"][:, :, None, None, None, None]
    future_valid = batch["future_mask"][:, :, None, None, None, None]
    result["memory"] = result["memory"] * memory_valid.to(result["memory"].dtype)
    result["future"] = result["future"] * future_valid.to(result["future"].dtype)
    result["pose"] = normalize(batch["pose"].float(), stats, "state")
    pose_valid = torch.cat(
        (
            batch["memory_mask"],
            torch.ones(
                len(batch["pose"]),
                batch["history"].shape[1],
                dtype=torch.bool,
                device=batch["pose"].device,
            ),
            batch["future_mask"],
        ),
        dim=1,
    )
    result["pose"] = result["pose"] * pose_valid[:, :, None].to(result["pose"].dtype)
    return result


class WanVelocityFlowV3:
    """Shifted rectified flow with velocity target ``noise - clean``."""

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
    def add_noise(clean: torch.Tensor, noise: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        aligned = sigma.reshape(len(sigma), *((1,) * (clean.ndim - 1)))
        return (1.0 - aligned) * clean + aligned * noise

    @staticmethod
    def training_target(clean: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return noise - clean

    @torch.no_grad()
    def sample(
        self,
        model: IRASimVLMLatentDiT,
        batch: dict[str, torch.Tensor],
        language: torch.Tensor,
        language_mask: torch.Tensor,
        sampling_steps: int,
        initial_noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if sampling_steps < 1:
            raise ValueError("sampling_steps must be positive")
        value = (
            torch.randn_like(batch["future"])
            if initial_noise is None
            else initial_noise.clone()
        )
        value *= batch["future_mask"][:, :, None, None, None, None].to(value.dtype)
        sigmas = self.shifted_sigma(
            torch.linspace(
                1.0,
                0.0,
                sampling_steps + 1,
                device=value.device,
                dtype=value.dtype,
            )
        )
        for index in range(sampling_steps):
            sigma = torch.full(
                (len(value),),
                float(sigmas[index]),
                device=value.device,
                dtype=value.dtype,
            )
            velocity = model(
                value,
                batch["history"],
                batch["memory"],
                sigma,
                batch["pose"],
                language,
                language_mask,
                batch["memory_mask"],
                batch["future_mask"],
                batch["frame_positions"],
            )
            value = value + (sigmas[index + 1] - sigmas[index]) * velocity
        return value


def irasim_vlm_model_config(
    *,
    value_dim: int,
    language_dim: int,
    num_views: int = 3,
    grid_height: int = 9,
    grid_width: int = 12,
    memory_length: int = 4,
    history_length: int = 4,
    max_prediction_horizon: int = 32,
    pose_dim: int = 14,
    hidden_dim: int = 768,
    depth: int = 12,
    num_heads: int = 12,
    pose_dropout: float = 0.1,
    language_dropout: float = 0.1,
    gradient_checkpointing: bool = True,
) -> dict:
    return {
        "value_dim": int(value_dim),
        "num_views": int(num_views),
        "grid_height": int(grid_height),
        "grid_width": int(grid_width),
        "memory_length": int(memory_length),
        "history_length": int(history_length),
        "max_prediction_horizon": int(max_prediction_horizon),
        "pose_dim": int(pose_dim),
        "language_dim": int(language_dim),
        "hidden_dim": int(hidden_dim),
        "depth": int(depth),
        "num_heads": int(num_heads),
        "mlp_ratio": 4.0,
        "pose_dropout": float(pose_dropout),
        "language_dropout": float(language_dropout),
        "gradient_checkpointing": bool(gradient_checkpointing),
        "eps": 1.0e-6,
    }


def instantiate_irasim_vlm_model(config: dict) -> IRASimVLMLatentDiT:
    return IRASimVLMLatentDiT(**config)


__all__ = [
    "DEFAULT_HORIZONS",
    "IRASIM_VLM_CHECKPOINT_VERSION",
    "QWEN_LANGUAGE_CACHE_VERSION",
    "QwenLanguageBank",
    "VariableHorizonEpisodeStore",
    "WanVelocityFlowV3",
    "atomic_json_dump",
    "atomic_torch_save",
    "denormalize",
    "distributed_info",
    "instantiate_irasim_vlm_model",
    "irasim_vlm_model_config",
    "load_sequence_index",
    "load_sequence_stats",
    "normalize_irasim_vlm_batch",
    "parse_float_tuple",
    "parse_int_tuple",
    "records_for_split",
    "sha256_file",
]
