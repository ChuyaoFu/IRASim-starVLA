"""Replay held-out trajectories with oracle actions and matched-size world models."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.distributed as dist
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

_HERE = Path(__file__).resolve().parent
_ROBOTWIN = _HERE.parent
_CODEC = _ROBOTWIN / "codec_fidelity"
_ROOT = _HERE.parents[3]
for _path in (_ROOT, _HERE, _CODEC):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from common import evenly_spaced_indices  # noqa: E402
from deepstack_common import load_deepstack_codec_checkpoint  # noqa: E402
from deepstack_qwen_utils import (  # noqa: E402
    build_qwen_template,
    injected_qwen_signature,
    robot_prompt,
)
from evaluate_latent_rollouts import (  # noqa: E402
    METRIC_SIZE,
    _decode_packed,
    _metric_report,
    _tail,
    _update_horizon,
)
from latent_dynamics_common import pack_latents  # noqa: E402
from windowed_latent_dynamics_common import (  # noqa: E402
    ORACLE_REPLAY_HORIZONS,
    WINDOWED_DYNAMICS_CHECKPOINT_VERSION,
    WanVelocityFlow,
    atomic_json_dump,
    denormalize,
    distributed_info,
    instantiate_windowed_model,
    load_sequence_stats,
    normalize,
    records_for_split,
    sha256_file,
)


class OracleChunkPredictor:
    def __init__(
        self,
        method: str,
        checkpoint: Path | None,
        stats: dict,
        latent_method: str,
        device: torch.device,
        sampling_steps: int,
        seed: int,
        fallback_history_length: int,
        fallback_prediction_horizon: int,
    ) -> None:
        if method not in {"persistence", "deterministic", "diffusion"}:
            raise ValueError(method)
        self.method = method
        self.stats = stats
        self.latent_method = latent_method
        self.device = device
        self.sampling_steps = int(sampling_steps)
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.model = None
        self.flow = None
        self.normalize_latents = True
        self.checkpoint_payload = None
        self.preferred_state_dict = None
        self.fallback_history_length = int(fallback_history_length)
        self.fallback_prediction_horizon = int(fallback_prediction_horizon)
        if method == "persistence":
            if checkpoint is not None:
                raise ValueError("Persistence does not take a checkpoint")
            return
        if checkpoint is None:
            raise ValueError(f"{method} requires --checkpoint")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if int(payload.get("version", -1)) != WINDOWED_DYNAMICS_CHECKPOINT_VERSION:
            raise ValueError(f"Unsupported windowed checkpoint: {checkpoint}")
        if payload["training_method"] != method:
            raise ValueError(
                f"Checkpoint method {payload['training_method']} does not match {method}"
            )
        if payload["latent_method"] != latent_method:
            raise ValueError("Checkpoint latent method mismatch")
        if payload.get("action_group_mask") != "group_diagonal":
            raise ValueError("Oracle replay requires the group_diagonal experiment")
        self.model = instantiate_windowed_model(payload["model_config"]).to(device).eval()
        preferred_state_dict = payload.get("preferred_state_dict", "ema_state_dict")
        if preferred_state_dict not in {"state_dict", "ema_state_dict"}:
            raise ValueError(
                f"Unsupported preferred_state_dict={preferred_state_dict!r}"
            )
        self.model.load_state_dict(payload[preferred_state_dict], strict=True)
        self.preferred_state_dict = preferred_state_dict
        self.normalize_latents = bool(payload["normalize_latents"])
        self.flow = WanVelocityFlow(float(payload.get("flow_shift", 5.0)))
        self.checkpoint_payload = payload

    @property
    def history_length(self) -> int:
        return self.fallback_history_length if self.model is None else int(self.model.history_length)

    @property
    def prediction_horizon(self) -> int:
        return (
            self.fallback_prediction_horizon
            if self.model is None
            else int(self.model.prediction_horizon)
        )

    @property
    def parameter_count(self) -> int | None:
        if self.model is None:
            return None
        return sum(parameter.numel() for parameter in self.model.parameters())

    @torch.no_grad()
    def predict(
        self,
        history_raw: torch.Tensor,
        action_raw: torch.Tensor,
        state_raw: torch.Tensor,
        task_id: torch.Tensor,
        samples_per_input: int,
    ) -> torch.Tensor:
        """Return ``[B*samples,K,V,H,W,C]`` predicted future chunks."""
        batch = len(history_raw)
        horizon = action_raw.shape[1]
        if horizon != self.prediction_horizon:
            raise ValueError(
                f"Expected {self.prediction_horizon} actions, got {horizon}"
            )
        if self.method == "persistence":
            return history_raw[:, -1:].repeat(1, horizon, 1, 1, 1, 1).float()
        assert self.model is not None
        history = history_raw.float()
        if self.normalize_latents:
            history = normalize(history, self.stats, self.latent_method)
        action = normalize(action_raw.float(), self.stats, "action")
        state = normalize(state_raw.float(), self.stats, "state")
        repeats = int(samples_per_input)
        if repeats > 1:
            history = history.repeat_interleave(repeats, dim=0)
            action = action.repeat_interleave(repeats, dim=0)
            state = state.repeat_interleave(repeats, dim=0)
            task_id = task_id.repeat_interleave(repeats, dim=0)
        if self.method == "deterministic":
            model_input = torch.zeros(
                len(history),
                self.prediction_horizon,
                self.model.num_views,
                self.model.grid_height,
                self.model.grid_width,
                self.model.value_dim,
                device=history.device,
                dtype=history.dtype,
            )
            sigma = torch.zeros(len(history), device=history.device, dtype=history.dtype)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = self.model(
                    model_input, history, sigma, action, state, task_id
                )
        else:
            assert self.flow is not None
            noise = torch.randn(
                (
                    len(history),
                    self.prediction_horizon,
                    self.model.num_views,
                    self.model.grid_height,
                    self.model.grid_width,
                    self.model.value_dim,
                ),
                generator=self.generator,
                device=history.device,
                dtype=history.dtype,
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = self.flow.sample(
                    self.model,
                    history,
                    action,
                    state,
                    task_id,
                    self.sampling_steps,
                    initial_noise=noise,
                )
        prediction = prediction.float()
        if self.normalize_latents:
            prediction = denormalize(prediction, self.stats, self.latent_method)
        return prediction


def _teacher_record_map(cache_root: Path) -> dict[tuple[str, int], dict]:
    with open(cache_root / "index.json", "r") as handle:
        index = json.load(handle)
    return {
        (row["dataset"], int(row["episode_index"])): row
        for row in index["records"]
        if row["split"] == "val"
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--latent-method", default="e2_final_single_latent")
    parser.add_argument(
        "--prediction-method",
        choices=("persistence", "deterministic", "diffusion"),
        required=True,
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("/mnt/dataset/wfm-chuyao/TokenWorld/models/Qwen3-VL-4B-Instruct"),
    )
    parser.add_argument("--starts-per-episode", type=int, default=2)
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--sampling-steps", type=int, default=20)
    parser.add_argument("--history-length", type=int, default=1)
    parser.add_argument("--prediction-horizon", type=int, default=8)
    parser.add_argument("--max-episodes", type=int, default=0)
    parser.add_argument("--seed", type=int, default=3047)
    args = parser.parse_args()

    rank, world_size, local_rank = distributed_info()
    if not torch.cuda.is_available():
        raise RuntimeError("Oracle replay evaluation requires CUDA")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world_size > 1:
        dist.init_process_group("nccl")
    args.cache = args.cache.resolve()
    args.teacher_cache = args.teacher_cache.resolve()
    args.output = args.output.resolve()
    checkpoint = args.checkpoint.resolve() if args.checkpoint else None
    stats = load_sequence_stats(args.cache)
    with open(args.cache / "cache_spec.json", "r") as handle:
        cache_spec = json.load(handle)
    latent_spec = cache_spec["latent_specs"][args.latent_method]
    latent_count = int(latent_spec["latent_count"])
    latent_dim = int(latent_spec["latent_dim"])
    if latent_count != 1 or latent_dim != 96:
        raise ValueError("Oracle replay v2 currently supports only E2 1x96 latents")
    predictor = OracleChunkPredictor(
        args.prediction_method,
        checkpoint,
        stats,
        args.latent_method,
        device,
        args.sampling_steps,
        args.seed + rank * 7919,
        args.history_length,
        args.prediction_horizon,
    )
    if predictor.history_length != 1:
        raise ValueError("The initial replay protocol is fixed to history_length=1")

    codec_path = Path(cache_spec["codec_checkpoints"][args.latent_method])
    codec, _ = load_deepstack_codec_checkpoint(codec_path, device=device)
    codec.eval()
    if sha256_file(codec_path) != cache_spec["codec_checkpoint_sha256"][args.latent_method]:
        raise ValueError("Sequence cache codec checksum mismatch")
    processor = AutoProcessor.from_pretrained(args.model)
    processor.tokenizer.padding_side = "left"
    qwen = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    ).to(device).eval()
    height, width = map(int, cache_spec["image_size"])
    dummy_images = [Image.new("RGB", (width, height)) for _ in cache_spec["video_keys"]]
    template_cache = {}
    teacher_map = _teacher_record_map(args.teacher_cache)
    sequence_records = records_for_split(args.cache, "val")[rank::world_size]
    if args.max_episodes > 0:
        sequence_records = sequence_records[: args.max_episodes]

    metrics = {
        horizon: torch.zeros(METRIC_SIZE, dtype=torch.float64, device=device)
        for horizon in ORACLE_REPLAY_HORIZONS
    }
    local_rows = []
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()

    @torch.inference_mode()
    def evaluate_start(
        latents: torch.Tensor,
        actions: torch.Tensor,
        states: torch.Tensor,
        task_id_value: int,
        teacher_features: torch.Tensor,
        start: int,
        record: dict,
    ) -> None:
        # Only the initial visual latent is teacher-forced.  Later chunk starts
        # carry the previously predicted last latent, while action and state at
        # each chunk boundary remain oracle controls.
        history = latents[start : start + 1].unsqueeze(0).to(
            device=device, dtype=torch.float32
        )
        branches = 1
        prediction_by_horizon = {}
        maximum_horizon = max(ORACLE_REPLAY_HORIZONS)
        chunk_size = predictor.prediction_horizon
        for offset in range(0, maximum_horizon, chunk_size):
            action = actions[start + offset : start + offset + chunk_size].unsqueeze(0).to(device)
            state = states[start + offset : start + offset + 1].to(device)
            task_id = torch.tensor([task_id_value], dtype=torch.long, device=device)
            if branches > 1:
                action = action.expand(branches, -1, -1)
                state = state.expand(branches, -1)
                task_id = task_id.expand(branches)
            samples = (
                args.num_samples
                if args.prediction_method == "diffusion" and offset == 0
                else 1
            )
            chunk = predictor.predict(history, action, state, task_id, samples)
            branches = len(chunk)
            for horizon in ORACLE_REPLAY_HORIZONS:
                if offset < horizon <= offset + chunk_size:
                    prediction_by_horizon[horizon] = chunk[:, horizon - offset - 1]
            history = chunk[:, -1:].contiguous()

        for horizon in ORACLE_REPLAY_HORIZONS:
            predictions_grid = prediction_by_horizon[horizon]
            predictions = predictions_grid.flatten(2, 3)
            target = latents[start + horizon : start + horizon + 1].flatten(2, 3).to(
                device=device, dtype=torch.float32
            )
            mean_prediction = predictions.mean(dim=0, keepdim=True)
            predicted_bundle = _decode_packed(codec, mean_prediction, latent_count, latent_dim)
            true_bundle = _decode_packed(codec, target, latent_count, latent_dim)
            teacher = teacher_features[start + horizon : start + horizon + 1].to(device)
            key = (record["task"], record["outcome"])
            if key not in template_cache:
                template_cache[key] = build_qwen_template(
                    processor, dummy_images, robot_prompt(*key)
                )
            template = template_cache[key]
            teacher_hidden, teacher_logits = injected_qwen_signature(
                qwen, template, teacher[0], device
            )
            predicted_hidden, predicted_logits = injected_qwen_signature(
                qwen, template, predicted_bundle[0], device
            )
            true_hidden, true_logits = injected_qwen_signature(
                qwen, template, true_bundle[0], device
            )
            hidden_nmse, logits_kl = _update_horizon(
                metrics[horizon],
                predictions,
                target,
                predicted_bundle,
                true_bundle,
                teacher,
                (
                    teacher_hidden,
                    teacher_logits,
                    predicted_hidden,
                    predicted_logits,
                    true_hidden,
                    true_logits,
                ),
            )
            local_rows.append(
                {
                    "horizon": horizon,
                    "task": record["task"],
                    "outcome": record["outcome"],
                    "hidden_nmse": hidden_nmse,
                    "logits_kl": logits_kl,
                }
            )

    for record in sequence_records:
        payload = torch.load(record["absolute_path"], map_location="cpu", weights_only=True)
        packed = pack_latents(payload["latents"][args.latent_method], latent_count)
        latents = packed.reshape(
            packed.shape[0], packed.shape[1], 9, 12, packed.shape[-1]
        )
        teacher_record = teacher_map[(record["dataset"], int(record["episode_index"]))]
        teacher_payload = torch.load(
            args.teacher_cache / teacher_record["path"], map_location="cpu", weights_only=True
        )
        teacher_features = teacher_payload["features"]
        available = len(latents) - max(ORACLE_REPLAY_HORIZONS)
        for start in evenly_spaced_indices(available, args.starts_per_episode):
            evaluate_start(
                latents,
                payload["actions"],
                payload["states"],
                int(record["task_id"]),
                teacher_features,
                start,
                record,
            )

    if dist.is_initialized():
        for tensor in metrics.values():
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        gathered = [None for _ in range(world_size)] if rank == 0 else None
        dist.gather_object(local_rows, gathered, dst=0)
        rows = [row for part in gathered for row in part] if rank == 0 else []
    else:
        rows = local_rows
    peak = torch.tensor(
        [torch.cuda.max_memory_allocated(device) / 2**30],
        dtype=torch.float64,
        device=device,
    )
    if dist.is_initialized():
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    if rank == 0:
        horizon_reports = {
            str(horizon): _metric_report(values.cpu()) for horizon, values in metrics.items()
        }
        grouped = defaultdict(list)
        for row in rows:
            grouped[f"h{row['horizon']}::{row['task']}::{row['outcome']}"].append(row)
        per_group = {
            group: {
                "examples": len(group_rows),
                "hidden_nmse": sum(row["hidden_nmse"] for row in group_rows) / len(group_rows),
                "logits_kl": sum(row["logits_kl"] for row in group_rows) / len(group_rows),
            }
            for group, group_rows in sorted(grouped.items())
        }
        for horizon in ORACLE_REPLAY_HORIZONS:
            selected = [row for row in rows if row["horizon"] == horizon]
            horizon_reports[str(horizon)]["tail"] = {
                key: _tail(selected, key) for key in ("hidden_nmse", "logits_kl")
            }
        report = {
            "version": WINDOWED_DYNAMICS_CHECKPOINT_VERSION,
            "protocol": "oracle_conditioned_chunk_replay",
            "oracle_action_chunks": True,
            "oracle_state_at_chunk_boundaries": True,
            "teacher_forced_visual_frames": 1,
            "prediction_method": args.prediction_method,
            "objective": (
                None
                if predictor.checkpoint_payload is None
                else predictor.checkpoint_payload.get("objective")
            ),
            "action_group_mask": "group_diagonal",
            "latent_method": args.latent_method,
            "checkpoint": str(checkpoint) if checkpoint else None,
            "checkpoint_sha256": sha256_file(checkpoint) if checkpoint else None,
            "checkpoint_weights": predictor.preferred_state_dict,
            "parameters": predictor.parameter_count,
            "prediction_horizon": predictor.prediction_horizon,
            "num_samples": args.num_samples if args.prediction_method == "diffusion" else 1,
            "sampling_steps": args.sampling_steps if args.prediction_method == "diffusion" else None,
            "starts_per_episode": args.starts_per_episode,
            "horizons": horizon_reports,
            "per_task_outcome": per_group,
            "world_size": world_size,
            "peak_memory_allocated_gib": float(peak.cpu()),
            "elapsed_seconds": time.perf_counter() - started,
        }
        atomic_json_dump(report, args.output)
        print(json.dumps(report, indent=2), flush=True)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
