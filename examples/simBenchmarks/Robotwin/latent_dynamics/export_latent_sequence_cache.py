"""Export full contiguous E1/E2 latent trajectories from LeRobot episodes."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

_HERE = Path(__file__).resolve().parent
_ROBOTWIN = _HERE.parent
_CODEC = _ROBOTWIN / "codec_fidelity"
_ROOT = _HERE.parents[3]
for _path in (_ROOT, _HERE, _CODEC):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from common import (  # noqa: E402
    VIDEO_KEYS,
    build_episode_records,
    normalize_qwen_image_features,
    resolve_video_paths,
)
from deepstack_common import load_deepstack_codec_checkpoint  # noqa: E402
from extract_qwen_deepstack_teacher_cache import _decode_selected_frames  # noqa: E402
from latent_dynamics_common import (  # noqa: E402
    LATENT_METHODS,
    SEQUENCE_CACHE_VERSION,
    atomic_json_dump,
    atomic_torch_save,
    distributed_info,
    pack_latents,
    sha256_file,
)


def _episode_data_path(data_root: Path, record: dict) -> Path:
    dataset_dir = data_root / record["dataset"]
    with open(dataset_dir / "meta/info.json", "r") as handle:
        info = json.load(handle)
    episode_index = int(record["episode_index"])
    fields = {
        "episode_index": episode_index,
        "episode_chunk": episode_index // int(info["chunks_size"]),
    }
    path = dataset_dir / str(info["data_path"]).format(**fields)
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _cache_path(cache_root: Path, record: dict) -> Path:
    return (
        cache_root
        / record["split"]
        / record["dataset"]
        / f"episode_{int(record['episode_index']):06d}.pt"
    )


@torch.inference_mode()
def _encode_frames(
    model,
    processor,
    codecs: dict,
    frames: list[list],
    device: torch.device,
    image_batch_size: int,
) -> tuple[dict[str, torch.Tensor], list[int]]:
    flat_images = [image for frame in frames for image in frame]
    chunks = {method: [] for method in codecs}
    observed_grid = None
    merge = int(model.config.vision_config.spatial_merge_size)
    for start in range(0, len(flat_images), image_batch_size):
        images = flat_images[start : start + image_batch_size]
        encoded = processor.image_processor(images=images, return_tensors="pt")
        grid = encoded["image_grid_thw"]
        if observed_grid is None:
            observed_grid = grid[0].tolist()
        if any(row.tolist() != observed_grid for row in grid):
            raise ValueError(f"Dynamic image grid in sequence export: {grid.tolist()}")
        counts = [int(row.prod()) // (merge**2) for row in grid]
        image_embeds, deepstack_embeds = model.get_image_features(
            encoded["pixel_values"].to(device=device, dtype=torch.bfloat16),
            grid.to(device),
        )
        final = normalize_qwen_image_features(image_embeds, counts)
        if len(deepstack_embeds) != 3:
            raise ValueError(f"Expected 3 DeepStack tensors, got {len(deepstack_embeds)}")
        split_deep = [torch.split(tap, counts, dim=0) for tap in deepstack_embeds]
        teacher = torch.stack(
            [
                torch.stack(
                    [split_deep[tap][image] for tap in range(3)] + [final[image]],
                    dim=0,
                )
                for image in range(len(images))
            ],
            dim=0,
        )
        for method, codec in codecs.items():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, mean, _ = codec.encode_with_posterior(teacher, sample_posterior=False)
            chunks[method].append(mean.detach().to(device="cpu", dtype=torch.bfloat16))
    if observed_grid is None:
        raise RuntimeError("No frames were encoded")
    outputs = {}
    for method, values in chunks.items():
        flat = torch.cat(values, dim=0)
        outputs[method] = flat.reshape(len(frames), len(VIDEO_KEYS), *flat.shape[1:])
    return outputs, observed_grid


def _plan(args, records: list[dict]) -> dict:
    return {
        "version": SEQUENCE_CACHE_VERSION,
        "model": str(args.model.resolve()),
        "model_config_sha256": sha256_file(args.model / "config.json"),
        "data_root": str(args.data_root.resolve()),
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256_file(args.manifest),
        "image_size": [args.image_height, args.image_width],
        "codec_encode_image_batch_size": args.image_batch_size,
        "video_keys": list(VIDEO_KEYS),
        "codec_checkpoints": {
            "e1_multi_latent_oracle": str(args.e1_checkpoint.resolve()),
            "e2_final_single_latent": str(args.e2_checkpoint.resolve()),
        },
        "codec_checkpoint_sha256": {
            "e1_multi_latent_oracle": sha256_file(args.e1_checkpoint),
            "e2_final_single_latent": sha256_file(args.e2_checkpoint),
        },
        "records": records,
    }


def _running_stats_update(accumulator: dict, values: torch.Tensor) -> None:
    values = values.double().reshape(-1, values.shape[-1])
    if "sum" not in accumulator:
        accumulator["sum"] = torch.zeros(values.shape[-1], dtype=torch.float64)
        accumulator["square_sum"] = torch.zeros_like(accumulator["sum"])
        accumulator["count"] = 0
    accumulator["sum"] += values.sum(dim=0)
    accumulator["square_sum"] += values.square().sum(dim=0)
    accumulator["count"] += values.shape[0]


def _finish_stats(accumulator: dict) -> dict:
    count = max(int(accumulator["count"]), 1)
    mean = accumulator["sum"] / count
    variance = accumulator["square_sum"] / count - mean.square()
    return {"mean": mean.float(), "std": variance.clamp_min(1.0e-12).sqrt().float(), "count": count}


def _finalize(cache_root: Path) -> None:
    with open(cache_root / "cache_plan.json", "r") as handle:
        plan = json.load(handle)
    records = []
    accumulators = {"action": {}, "state": {}, **{method: {} for method in LATENT_METHODS}}
    task_names = sorted({row["task"] for row in plan["records"]})
    task_to_id = {task: index for index, task in enumerate(task_names)}
    missing = []
    latent_specs = None
    total_frames = {"train": 0, "val": 0}
    for row in plan["records"]:
        path = _cache_path(cache_root, row)
        if not path.is_file():
            missing.append(str(path))
            continue
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if int(payload.get("version", -1)) != SEQUENCE_CACHE_VERSION:
            raise ValueError(f"Bad payload version: {path}")
        frames = int(payload["actions"].shape[0])
        if frames != int(row["episode_length"]):
            raise ValueError(f"Frame mismatch in {path}: {frames}")
        current_specs = {
            method: {
                "shape_per_frame": list(payload["latents"][method].shape[1:]),
                "latent_count": 4 if payload["latents"][method].ndim == 5 else 1,
                "latent_dim": int(payload["latents"][method].shape[-1]),
            }
            for method in LATENT_METHODS
        }
        latent_specs = latent_specs or current_specs
        if current_specs != latent_specs:
            raise ValueError(f"Latent shape mismatch in {path}")
        if row["split"] == "train":
            _running_stats_update(accumulators["action"], payload["actions"][:-1])
            _running_stats_update(accumulators["state"], payload["states"][:-1])
            for method in LATENT_METHODS:
                count = latent_specs[method]["latent_count"]
                packed = pack_latents(payload["latents"][method], count)
                _running_stats_update(accumulators[method], packed)
        total_frames[row["split"]] += frames
        records.append(
            {
                **{key: row[key] for key in ("dataset", "outcome", "task", "split", "episode_index")},
                "task_id": task_to_id[row["task"]],
                "num_frames": frames,
                "num_transitions": max(frames - 1, 0),
                "path": str(path.relative_to(cache_root)),
            }
        )
    if missing:
        raise RuntimeError(f"Sequence cache incomplete: {len(missing)} missing shards")
    assert latent_specs is not None
    stats = {
        "version": SEQUENCE_CACHE_VERSION,
        "action": _finish_stats(accumulators["action"]),
        "state": _finish_stats(accumulators["state"]),
    }
    for method in LATENT_METHODS:
        stats[method] = _finish_stats(accumulators[method])
    atomic_torch_save(stats, cache_root / "train_stats.pt")
    spec = {
        key: plan[key]
        for key in (
            "version",
            "model",
            "model_config_sha256",
            "data_root",
            "manifest",
            "manifest_sha256",
            "image_size",
            "codec_encode_image_batch_size",
            "video_keys",
            "codec_checkpoints",
            "codec_checkpoint_sha256",
        )
    }
    spec.update(
        {
            "task_names": task_names,
            "task_to_id": task_to_id,
            "latent_specs": latent_specs,
            "export_dtype": "bfloat16",
            "transition_alignment": "z_t, action_t, state_t -> z_t_plus_1",
        }
    )
    atomic_json_dump(spec, cache_root / "cache_spec.json")
    atomic_json_dump(
        {
            "version": SEQUENCE_CACHE_VERSION,
            "totals": {
                split: {
                    "episodes": sum(row["split"] == split for row in records),
                    "frames": total_frames[split],
                    "transitions": sum(
                        row["num_transitions"] for row in records if row["split"] == split
                    ),
                }
                for split in ("train", "val")
            },
            "records": records,
        },
        cache_root / "index.json",
    )
    print(json.dumps({"cache": str(cache_root), "frames": total_frames, "latent_specs": latent_specs}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("/mnt/dataset/wfm-chuyao/TokenWorld/models/Qwen3-VL-4B-Instruct"),
    )
    parser.add_argument("--e1-checkpoint", type=Path, required=True)
    parser.add_argument("--e2-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/mnt/dataset/wfm-chuyao/TokenWorld/data/lerobot"),
    )
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-height", type=int, default=288)
    parser.add_argument("--image-width", type=int, default=384)
    parser.add_argument("--image-batch-size", type=int, default=12)
    parser.add_argument("--max-episodes-per-split", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--finalize-only", action="store_true")
    args = parser.parse_args()
    args.manifest = args.manifest or args.data_root / "tokenworld_episode_split.json"
    args.output = args.output.resolve()
    if args.finalize_only:
        _finalize(args.output)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Sequence cache export requires CUDA")
    if args.image_batch_size % len(VIDEO_KEYS):
        raise ValueError(
            f"--image-batch-size must be divisible by {len(VIDEO_KEYS)} views so codec "
            "batching is reproducible"
        )
    rank, world_size, local_rank = distributed_info()
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    records = build_episode_records(
        args.data_root,
        args.manifest,
        train_frames_per_episode=0,
        val_frames_per_episode=0,
        max_episodes_per_split=args.max_episodes_per_split,
    )
    plan = _plan(args, records)
    if rank == 0:
        plan_path = args.output / "cache_plan.json"
        if plan_path.is_file() and not args.overwrite:
            with open(plan_path, "r") as handle:
                existing = json.load(handle)
            comparable = dict(existing)
            comparable.setdefault("codec_encode_image_batch_size", args.image_batch_size)
            if comparable != plan:
                raise ValueError("Existing sequence cache plan differs; use a new output")
            if existing != plan:
                atomic_json_dump(plan, plan_path)
        atomic_json_dump(plan, plan_path)

    assigned = records[rank::world_size]
    pending = [
        row for row in assigned if args.overwrite or not _cache_path(args.output, row).is_file()
    ]
    print(f"[rank {rank}/{world_size}] assigned={len(assigned)} pending={len(pending)}", flush=True)
    if not pending:
        return
    codecs = {}
    for method, checkpoint in (
        ("e1_multi_latent_oracle", args.e1_checkpoint),
        ("e2_final_single_latent", args.e2_checkpoint),
    ):
        codec, checkpoint_payload = load_deepstack_codec_checkpoint(checkpoint, device=device)
        if checkpoint_payload["codec_config"]["method"] != method:
            raise ValueError(f"Checkpoint {checkpoint} is not {method}")
        codec.eval()
        codecs[method] = codec
        del checkpoint_payload
        gc.collect()
    processor = AutoProcessor.from_pretrained(args.model)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    ).to(device).eval()
    image_size = (args.image_height, args.image_width)
    for number, record in enumerate(pending, start=1):
        started = time.perf_counter()
        data = pd.read_parquet(_episode_data_path(args.data_root, record))
        actions = torch.from_numpy(np.stack(data["action"].to_numpy()).astype("float32"))
        states = torch.from_numpy(
            np.stack(data["observation.state"].to_numpy()).astype("float32")
        )
        timestamps = torch.as_tensor(data["timestamp"].to_numpy(), dtype=torch.float32)
        if len(actions) != int(record["episode_length"]):
            raise ValueError(f"Parquet length mismatch for {record}")
        frame_indices = list(range(len(actions)))
        frames = _decode_selected_frames(
            resolve_video_paths(args.data_root, record),
            frame_indices,
            image_size,
        )
        latents, grid = _encode_frames(
            model,
            processor,
            codecs,
            frames,
            device,
            args.image_batch_size,
        )
        payload = {
            "version": SEQUENCE_CACHE_VERSION,
            "dataset": record["dataset"],
            "outcome": record["outcome"],
            "task": record["task"],
            "split": record["split"],
            "episode_index": int(record["episode_index"]),
            "frame_indices": frame_indices,
            "timestamps": timestamps,
            "actions": actions,
            "states": states,
            "latents": latents,
            "image_grid_thw": grid,
        }
        path = _cache_path(args.output, record)
        atomic_torch_save(payload, path)
        print(
            f"[rank {rank}] {number}/{len(pending)} {record['split']} "
            f"{record['dataset']}:{record['episode_index']} frames={len(actions)} "
            f"e1={tuple(latents['e1_multi_latent_oracle'].shape)} "
            f"e2={tuple(latents['e2_final_single_latent'].shape)} "
            f"seconds={time.perf_counter() - started:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
