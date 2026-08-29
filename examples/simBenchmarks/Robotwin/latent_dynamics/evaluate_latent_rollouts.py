"""Evaluate one-step/multi-step latent dynamics through frozen codec and Qwen."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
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
from deepstack_common import (  # noqa: E402
    DEEPSTACK_TAP_NAMES,
    load_deepstack_codec_checkpoint,
)
from deepstack_qwen_utils import (  # noqa: E402
    build_qwen_template,
    injected_qwen_signature,
    robot_prompt,
)
from latent_dynamics_common import (  # noqa: E402
    DYNAMICS_CHECKPOINT_VERSION,
    ROLLOUT_HORIZONS,
    VPredictionSchedule,
    atomic_json_dump,
    denormalize,
    distributed_info,
    instantiate_model,
    load_sequence_stats,
    normalize,
    pack_latents,
    records_for_split,
    sha256_file,
    unpack_latents,
)


METRIC_SIZE = 60


class Predictor:
    def __init__(
        self,
        method: str,
        checkpoint: Path | None,
        stats: dict,
        latent_method: str,
        device: torch.device,
        sampling_steps: int,
        seed: int,
    ) -> None:
        self.method = method
        self.stats = stats
        self.latent_method = latent_method
        self.device = device
        self.sampling_steps = int(sampling_steps)
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.model = None
        self.schedule = None
        self.normalize_latents = True
        self.checkpoint_payload = None
        if method != "persistence":
            if checkpoint is None:
                raise ValueError(f"{method} requires --checkpoint")
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if int(payload.get("version", -1)) != DYNAMICS_CHECKPOINT_VERSION:
                raise ValueError(f"Bad dynamics checkpoint: {checkpoint}")
            if payload["training_method"] != method:
                raise ValueError(
                    f"Checkpoint method {payload['training_method']} does not match {method}"
                )
            if payload["latent_method"] != latent_method:
                raise ValueError("Dynamics checkpoint latent method mismatch")
            self.model = instantiate_model(payload["model_config"]).to(device).eval()
            self.model.load_state_dict(payload["ema_state_dict"], strict=True)
            self.normalize_latents = bool(payload["normalize_latents"])
            self.schedule = VPredictionSchedule(int(payload["diffusion_steps"]), device)
            self.checkpoint_payload = {
                "training_method": payload["training_method"],
                "latent_method": payload["latent_method"],
            }
            del payload

    @torch.no_grad()
    def predict(
        self,
        current_raw: torch.Tensor,
        action_raw: torch.Tensor,
        state_raw: torch.Tensor,
        task_id: torch.Tensor,
        samples_per_input: int,
    ) -> torch.Tensor:
        """Return [B*K,V,N,C], with K stochastic futures per input."""
        if self.method == "persistence":
            return current_raw.float()
        assert self.model is not None
        batch_size = len(current_raw)
        repeats = int(samples_per_input)
        current = current_raw.float()
        if self.normalize_latents:
            current = normalize(current, self.stats, self.latent_method)
        action = normalize(action_raw.float(), self.stats, "action")
        state = normalize(state_raw.float(), self.stats, "state")
        if repeats > 1:
            current = current.repeat_interleave(repeats, dim=0)
            action = action.repeat_interleave(repeats, dim=0)
            state = state.repeat_interleave(repeats, dim=0)
            task_id = task_id.repeat_interleave(repeats, dim=0)
        if self.method == "deterministic":
            times = torch.zeros(len(current), dtype=torch.long, device=self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                predicted = self.model(
                    torch.zeros_like(current), current, times, action, state, task_id, True
                )
        else:
            assert self.schedule is not None
            noise = torch.randn(
                current.shape,
                generator=self.generator,
                device=current.device,
                dtype=current.dtype,
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                predicted = self.schedule.sample(
                    self.model,
                    current,
                    action,
                    state,
                    task_id,
                    self.sampling_steps,
                    use_action=self.method != "diffusion_no_action",
                    initial_noise=noise,
                )
        predicted = predicted.float()
        if self.normalize_latents:
            predicted = denormalize(predicted, self.stats, self.latent_method)
        return predicted


def _teacher_record_map(cache_root: Path) -> dict[tuple[str, int], dict]:
    with open(cache_root / "index.json", "r") as handle:
        index = json.load(handle)
    return {
        (row["dataset"], int(row["episode_index"])): row
        for row in index["records"]
        if row["split"] == "val"
    }


def _decode_packed(codec, packed: torch.Tensor, latent_count: int, latent_dim: int) -> torch.Tensor:
    unpacked = unpack_latents(packed, latent_count, latent_dim)
    batch_size, views = packed.shape[:2]
    codec_input = unpacked.reshape(batch_size * views, *unpacked.shape[2:])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        decoded = codec.decode(codec_input)
    return decoded.reshape(batch_size, views, *decoded.shape[1:])


def _update_feature_block(
    metrics: torch.Tensor,
    base: int,
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> None:
    for tap in range(4):
        pred = prediction[:, tap].double()
        truth = target[:, tap].double()
        offset = base + 4 * tap
        metrics[offset] += (pred - truth).square().sum()
        metrics[offset + 1] += truth.square().sum()
        cosine = F.cosine_similarity(pred, truth, dim=-1)
        metrics[offset + 2] += cosine.sum()
        metrics[offset + 3] += cosine.numel()


def _update_qwen_block(
    metrics: torch.Tensor,
    base: int,
    reference_hidden: torch.Tensor,
    reference_logits: torch.Tensor,
    candidate_hidden: torch.Tensor,
    candidate_logits: torch.Tensor,
) -> tuple[float, float]:
    error = candidate_hidden.double() - reference_hidden.double()
    hidden_sse = error.square().sum()
    hidden_energy = reference_hidden.double().square().sum()
    hidden_cosine = F.cosine_similarity(candidate_hidden, reference_hidden, dim=-1)
    logits_cosine = F.cosine_similarity(candidate_logits, reference_logits, dim=-1)
    logits_kl = F.kl_div(
        F.log_softmax(candidate_logits, dim=-1),
        F.softmax(reference_logits, dim=-1),
        reduction="batchmean",
    )
    top1 = candidate_logits.argmax(-1).eq(reference_logits.argmax(-1))
    values = (
        hidden_sse,
        hidden_energy,
        hidden_cosine.double().sum(),
        hidden_cosine.numel(),
        logits_cosine.double().sum(),
        logits_cosine.numel(),
        logits_kl.double(),
        1,
        top1.sum(),
        reference_logits.shape[0],
    )
    for index, value in enumerate(values):
        metrics[base + index] += value
    return float(hidden_sse / hidden_energy.clamp_min(1.0e-12)), float(logits_kl)


def _update_horizon(
    metrics: torch.Tensor,
    predictions: torch.Tensor,
    target: torch.Tensor,
    predicted_bundle: torch.Tensor,
    true_bundle: torch.Tensor,
    teacher_bundle: torch.Tensor,
    qwen_signatures: tuple,
) -> tuple[float, float]:
    # predictions [K,V,N,C], target [1,V,N,C]
    mean_prediction = predictions.mean(dim=0, keepdim=True)
    truth = target.double()
    mean_double = mean_prediction.double()
    metrics[0] += (mean_double - truth).square().sum()
    metrics[1] += truth.square().sum()
    cosine = F.cosine_similarity(mean_double, truth, dim=-1)
    metrics[2] += cosine.sum()
    metrics[3] += cosine.numel()
    per_sample_sse = (predictions.double() - truth).square().flatten(1).sum(dim=1)
    metrics[4] += per_sample_sse.min()
    metrics[5] += truth.square().sum()
    metrics[6] += predictions.double().var(dim=0, unbiased=False).sum()
    metrics[7] += predictions[0].numel()
    _update_feature_block(metrics, 8, predicted_bundle[0], teacher_bundle[0])
    _update_feature_block(metrics, 24, true_bundle[0], teacher_bundle[0])
    teacher_hidden, teacher_logits, predicted_hidden, predicted_logits, true_hidden, true_logits = qwen_signatures
    hidden_nmse, logits_kl = _update_qwen_block(
        metrics, 40, teacher_hidden, teacher_logits, predicted_hidden, predicted_logits
    )
    _update_qwen_block(metrics, 50, teacher_hidden, teacher_logits, true_hidden, true_logits)
    return hidden_nmse, logits_kl


def _metric_report(values: torch.Tensor) -> dict:
    report = {
        "latent_nmse": float(values[0] / values[1].clamp_min(1.0e-12)),
        "latent_cosine": float(values[2] / values[3].clamp_min(1.0)),
        "latent_best_of_k_nmse": float(values[4] / values[5].clamp_min(1.0e-12)),
        "latent_sample_variance": float(values[6] / values[7].clamp_min(1.0)),
        "decoded_per_tap": {},
        "codec_floor_per_tap": {},
    }
    for tap, name in enumerate(DEEPSTACK_TAP_NAMES):
        for key, base in (("decoded_per_tap", 8), ("codec_floor_per_tap", 24)):
            offset = base + 4 * tap
            report[key][name] = {
                "feature_nmse": float(values[offset] / values[offset + 1].clamp_min(1.0e-12)),
                "feature_cosine": float(values[offset + 2] / values[offset + 3].clamp_min(1.0)),
            }
    for label, base in (("qwen", 40), ("codec_floor_qwen", 50)):
        report[label] = {
            "text_hidden_nmse": float(values[base] / values[base + 1].clamp_min(1.0e-12)),
            "text_hidden_cosine": float(values[base + 2] / values[base + 3].clamp_min(1.0)),
            "final_logits_cosine": float(values[base + 4] / values[base + 5].clamp_min(1.0)),
            "final_logits_kl": float(values[base + 6] / values[base + 7].clamp_min(1.0)),
            "final_top1_agreement": float(values[base + 8] / values[base + 9].clamp_min(1.0)),
            "examples": int(values[base + 9]),
        }
    return report


def _tail(rows: list[dict], key: str) -> dict:
    values = torch.tensor([row[key] for row in rows], dtype=torch.float64)
    return {
        "mean": float(values.mean()),
        "p50": float(torch.quantile(values, 0.50)),
        "p90": float(torch.quantile(values, 0.90)),
        "p95": float(torch.quantile(values, 0.95)),
        "p99": float(torch.quantile(values, 0.99)),
        "max": float(values.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--latent-method", required=True)
    parser.add_argument(
        "--prediction-method",
        choices=("persistence", "deterministic", "diffusion", "diffusion_no_action"),
        required=True,
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("/mnt/dataset/wfm-chuyao/TokenWorld/models/Qwen3-VL-4B-Instruct"),
    )
    parser.add_argument("--one-step-starts-per-episode", type=int, default=10)
    parser.add_argument("--rollout-starts-per-episode", type=int, default=2)
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--sampling-steps", type=int, default=20)
    parser.add_argument("--max-episodes", type=int, default=0)
    parser.add_argument("--seed", type=int, default=3047)
    args = parser.parse_args()

    rank, world_size, local_rank = distributed_info()
    if not torch.cuda.is_available():
        raise RuntimeError("Rollout evaluation requires CUDA")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world_size > 1:
        dist.init_process_group("nccl")
    args.cache = args.cache.resolve()
    args.teacher_cache = args.teacher_cache.resolve()
    args.output = args.output.resolve()
    stats = load_sequence_stats(args.cache)
    with open(args.cache / "cache_spec.json", "r") as handle:
        cache_spec = json.load(handle)
    latent_spec = cache_spec["latent_specs"][args.latent_method]
    latent_count = int(latent_spec["latent_count"])
    latent_dim = int(latent_spec["latent_dim"])
    checkpoint = args.checkpoint.resolve() if args.checkpoint else None
    predictor = Predictor(
        args.prediction_method,
        checkpoint,
        stats,
        args.latent_method,
        device,
        args.sampling_steps,
        args.seed + rank * 7919,
    )
    codec_path = Path(cache_spec["codec_checkpoints"][args.latent_method])
    codec, codec_payload = load_deepstack_codec_checkpoint(codec_path, device=device)
    codec.eval()
    if sha256_file(codec_path) != cache_spec["codec_checkpoint_sha256"][args.latent_method]:
        raise ValueError("Sequence cache codec checksum mismatch")
    del codec_payload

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
        for horizon in ROLLOUT_HORIZONS
    }
    local_rows = []
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()

    @torch.inference_mode()
    def evaluate_start(
        packed: torch.Tensor,
        actions: torch.Tensor,
        states: torch.Tensor,
        task_id_value: int,
        teacher_features: torch.Tensor,
        start: int,
        max_horizon: int,
        record_horizons: set[int],
        record: dict,
    ) -> None:
        trajectories = packed[start : start + 1].to(device=device, dtype=torch.float32)
        samples = args.num_samples if args.prediction_method.startswith("diffusion") else 1
        for step in range(1, max_horizon + 1):
            action = actions[start + step - 1 : start + step].to(device)
            state = states[start + step - 1 : start + step].to(device)
            task_id = torch.tensor([task_id_value], dtype=torch.long, device=device)
            if step == 1:
                trajectories = predictor.predict(trajectories, action, state, task_id, samples)
            else:
                trajectories = predictor.predict(
                    trajectories,
                    action.expand(len(trajectories), -1),
                    state.expand(len(trajectories), -1),
                    task_id.expand(len(trajectories)),
                    1,
                )
            if step not in record_horizons:
                continue
            target = packed[start + step : start + step + 1].to(device=device, dtype=torch.float32)
            mean_prediction = trajectories.mean(dim=0, keepdim=True)
            predicted_bundle = _decode_packed(
                codec, mean_prediction, latent_count, latent_dim
            )
            true_bundle = _decode_packed(codec, target, latent_count, latent_dim)
            teacher = teacher_features[start + step : start + step + 1].to(device)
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
                metrics[step],
                trajectories,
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
                    "horizon": step,
                    "task": record["task"],
                    "outcome": record["outcome"],
                    "hidden_nmse": hidden_nmse,
                    "logits_kl": logits_kl,
                }
            )

    for record in sequence_records:
        payload = torch.load(record["absolute_path"], map_location="cpu", weights_only=True)
        packed = pack_latents(payload["latents"][args.latent_method], latent_count)
        teacher_record = teacher_map[(record["dataset"], int(record["episode_index"]))]
        teacher_payload = torch.load(
            args.teacher_cache / teacher_record["path"], map_location="cpu", weights_only=True
        )
        teacher_features = teacher_payload["features"]
        if len(teacher_features) != len(packed):
            raise ValueError(f"Teacher/sequence frame mismatch for {record}")
        one_step_starts = evenly_spaced_indices(len(packed) - 1, args.one_step_starts_per_episode)
        rollout_available = len(packed) - max(ROLLOUT_HORIZONS)
        rollout_starts = evenly_spaced_indices(
            rollout_available,
            args.rollout_starts_per_episode,
        )
        for start in one_step_starts:
            evaluate_start(
                packed,
                payload["actions"],
                payload["states"],
                int(record["task_id"]),
                teacher_features,
                start,
                1,
                {1},
                record,
            )
        for start in rollout_starts:
            evaluate_start(
                packed,
                payload["actions"],
                payload["states"],
                int(record["task_id"]),
                teacher_features,
                start,
                max(ROLLOUT_HORIZONS),
                set(ROLLOUT_HORIZONS) - {1},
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
        per_group = {}
        grouped = defaultdict(list)
        for row in rows:
            grouped[f"h{row['horizon']}::{row['task']}::{row['outcome']}"].append(row)
        for group, group_rows in sorted(grouped.items()):
            per_group[group] = {
                "examples": len(group_rows),
                "hidden_nmse": sum(row["hidden_nmse"] for row in group_rows) / len(group_rows),
                "logits_kl": sum(row["logits_kl"] for row in group_rows) / len(group_rows),
            }
        for horizon in ROLLOUT_HORIZONS:
            selected = [row for row in rows if row["horizon"] == horizon]
            horizon_reports[str(horizon)]["tail"] = {
                key: _tail(selected, key) for key in ("hidden_nmse", "logits_kl")
            }
        report = {
            "version": 1,
            "prediction_method": args.prediction_method,
            "latent_method": args.latent_method,
            "checkpoint": str(checkpoint) if checkpoint else None,
            "checkpoint_sha256": sha256_file(checkpoint) if checkpoint else None,
            "num_samples": args.num_samples if args.prediction_method.startswith("diffusion") else 1,
            "sampling_steps": args.sampling_steps if args.prediction_method.startswith("diffusion") else None,
            "one_step_starts_per_episode": args.one_step_starts_per_episode,
            "rollout_starts_per_episode": args.rollout_starts_per_episode,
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
