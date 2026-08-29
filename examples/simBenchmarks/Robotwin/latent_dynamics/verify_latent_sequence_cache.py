"""Verify sequence-cache E1/E2 latents against the frozen codecs."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_CODEC = _HERE.parent / "codec_fidelity"
_ROOT = _HERE.parents[3]
for _path in (_ROOT, _HERE, _CODEC):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from deepstack_common import load_deepstack_codec_checkpoint  # noqa: E402
from latent_dynamics_common import (  # noqa: E402
    LATENT_METHODS,
    atomic_json_dump,
    distributed_info,
    records_for_split,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=32)
    parser.add_argument("--seed", type=int, default=3047)
    args = parser.parse_args()
    rank, world_size, local_rank = distributed_info()
    if not torch.cuda.is_available():
        raise RuntimeError("Sequence-cache identity requires CUDA")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world_size > 1:
        dist.init_process_group("nccl")
    with open(args.cache / "cache_spec.json", "r") as handle:
        spec = json.load(handle)
    with open(args.teacher_cache / "index.json", "r") as handle:
        teacher_index = json.load(handle)
    teacher_map = {
        (row["dataset"], int(row["episode_index"])): row
        for row in teacher_index["records"]
        if row["split"] == "val"
    }
    frames_per_codec_batch = int(spec.get("codec_encode_image_batch_size", 12)) // 3
    if frames_per_codec_batch <= 0:
        raise ValueError("Invalid codec batch size in sequence-cache spec")
    # Reproduce the encoder's original GEMM batch shape. BF16 linear kernels are
    # numerically batch-shape dependent, so encoding one frame (3 views) cannot
    # be compared bitwise with export chunks containing 4 frames (12 views).
    groups = []
    remaining = args.max_frames
    validation_records = records_for_split(args.cache, "val")
    random.Random(args.seed).shuffle(validation_records)
    for record in validation_records:
        if remaining <= 0:
            break
        groups.append((record, min(frames_per_codec_batch, remaining)))
        remaining -= min(frames_per_codec_batch, remaining)
    groups = groups[rank::world_size]
    codecs = {
        method: load_deepstack_codec_checkpoint(
            Path(spec["codec_checkpoints"][method]), device=device
        )[0].eval()
        for method in LATENT_METHODS
    }
    # Per method: SSE, energy, cosine sum, count, exact elements, elements, frames.
    metrics = torch.zeros(len(LATENT_METHODS), 7, dtype=torch.float64, device=device)
    for record, comparison_frames in groups:
        sequence = torch.load(record["absolute_path"], map_location="cpu", weights_only=True)
        teacher_record = teacher_map[(record["dataset"], int(record["episode_index"]))]
        teacher = torch.load(
            args.teacher_cache / teacher_record["path"], map_location="cpu", weights_only=True
        )["features"][:frames_per_codec_batch].to(device)
        flat_teacher = teacher.reshape(-1, *teacher.shape[2:])
        for method_index, method in enumerate(LATENT_METHODS):
            codec = codecs[method]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                _, flat_mean, _ = codec.encode_with_posterior(
                    flat_teacher, sample_posterior=False
                )
            mean = flat_mean.reshape(
                len(teacher), teacher.shape[1], *flat_mean.shape[1:]
            )[:comparison_frames]
            cached = sequence["latents"][method][:comparison_frames].to(device)
            error = cached.double() - mean.double()
            metrics[method_index, 0] += error.square().sum()
            metrics[method_index, 1] += mean.double().square().sum()
            cosine = F.cosine_similarity(cached.float(), mean.float(), dim=-1)
            metrics[method_index, 2] += cosine.double().sum()
            metrics[method_index, 3] += cosine.numel()
            metrics[method_index, 4] += cached.eq(mean).sum()
            metrics[method_index, 5] += cached.numel()
            metrics[method_index, 6] += comparison_frames
    if dist.is_initialized():
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
    failed = torch.zeros(1, dtype=torch.int32, device=device)
    if rank == 0:
        values = metrics.cpu()
        methods = {
            method: {
                "latent_nmse": float(values[index, 0] / values[index, 1].clamp_min(1.0e-12)),
                "latent_cosine": float(values[index, 2] / values[index, 3].clamp_min(1.0)),
                "exact_element_fraction": float(values[index, 4] / values[index, 5].clamp_min(1.0)),
            }
            for index, method in enumerate(LATENT_METHODS)
        }
        passed = all(
            row["latent_nmse"] <= 1.0e-10 and row["latent_cosine"] >= 0.999999
            for row in methods.values()
        )
        report = {
            "version": 1,
            "evaluated_frames": int(values[0, 6]),
            "world_size": world_size,
            "methods": methods,
            "passed": passed,
        }
        atomic_json_dump(report, args.output)
        print(json.dumps(report, indent=2))
        failed[0] = 0 if passed else 1
    if dist.is_initialized():
        dist.broadcast(failed, 0)
        dist.destroy_process_group()
    if int(failed.item()):
        raise RuntimeError("Latent sequence cache identity failed")


if __name__ == "__main__":
    main()
