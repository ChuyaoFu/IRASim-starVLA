"""Extract frozen Qwen3-VL merger features for codec-only fidelity training.

The cache is episode-sharded, resumable and safe for independent torchrun
workers.  It stores BF16 teacher features and uint8 96x128 RGB targets without
depending on ffmpeg CLI binaries or any apt-installed package.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[3]
for _path in (_ROOT, _HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from common import (  # noqa: E402
    CACHE_VERSION,
    VIDEO_KEYS,
    atomic_json_dump,
    atomic_torch_save,
    build_episode_records,
    distributed_info,
    episode_cache_path,
    normalize_qwen_image_features,
    resolve_video_paths,
    sha256_file,
)


def _decode_selected_frames(
    video_paths: list[Path],
    frame_indices: list[int],
    image_size: tuple[int, int],
) -> list[list[Image.Image]]:
    selected = set(frame_indices)
    height, width = image_size
    per_view = []
    for path in video_paths:
        images = []
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            for frame_index, frame in enumerate(container.decode(video=0)):
                if frame_index in selected:
                    images.append(
                        frame.to_image()
                        .convert("RGB")
                        .resize((width, height), Image.Resampling.BILINEAR)
                    )
                if frame_index >= frame_indices[-1]:
                    break
        if len(images) != len(frame_indices):
            raise RuntimeError(
                f"Video {path} yielded {len(images)}/{len(frame_indices)} selected frames; "
                f"last requested index={frame_indices[-1]}"
            )
        per_view.append(images)
    return [
        [per_view[view_index][frame_index] for view_index in range(len(VIDEO_KEYS))]
        for frame_index in range(len(frame_indices))
    ]


def _rgb_targets(images: list[Image.Image], output_size: tuple[int, int]) -> torch.Tensor:
    height, width = output_size
    arrays = []
    for image in images:
        resized = image.resize((width, height), Image.Resampling.BILINEAR)
        array = np.asarray(resized, dtype=np.uint8)
        arrays.append(torch.from_numpy(array.copy()).permute(2, 0, 1))
    return torch.stack(arrays, dim=0)


@torch.inference_mode()
def _extract_episode(
    model,
    processor,
    device: torch.device,
    frames: list[list[Image.Image]],
    image_batch_size: int,
    pixel_output_size: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    flat_images = [image for frame in frames for image in frame]
    feature_batches = []
    observed_grid = None
    merge = int(model.config.vision_config.spatial_merge_size)
    for start in range(0, len(flat_images), image_batch_size):
        images = flat_images[start : start + image_batch_size]
        encoded = processor.image_processor(images=images, return_tensors="pt")
        grid = encoded["image_grid_thw"]
        if observed_grid is None:
            observed_grid = grid[0].tolist()
        if any(row.tolist() != observed_grid for row in grid):
            raise ValueError(f"Dynamic Qwen grid changed inside one cache shard: {grid.tolist()}")
        native_counts = [int(row.prod().item()) // (merge**2) for row in grid]
        pixel_values = encoded["pixel_values"].to(device=device, dtype=torch.bfloat16)
        image_grid_thw = grid.to(device=device)
        output = model.get_image_features(pixel_values, image_grid_thw)
        features = normalize_qwen_image_features(output, native_counts)
        feature_batches.extend(feature.detach().to(device="cpu", dtype=torch.bfloat16) for feature in features)
    assert observed_grid is not None
    teacher = torch.stack(feature_batches, dim=0)
    pixels = _rgb_targets(flat_images, pixel_output_size)
    num_frames = len(frames)
    num_views = len(VIDEO_KEYS)
    teacher = teacher.reshape(num_frames, num_views, teacher.shape[-2], teacher.shape[-1])
    pixels = pixels.reshape(num_frames, num_views, *pixels.shape[-3:])
    return teacher, pixels, observed_grid


def _plan(args, records: list[dict]) -> dict:
    model_config = args.model / "config.json"
    return {
        "version": CACHE_VERSION,
        "model": str(args.model.resolve()),
        "model_config_sha256": sha256_file(model_config) if model_config.is_file() else None,
        "data_root": str(args.data_root.resolve()),
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256_file(args.manifest),
        "image_size": [args.image_height, args.image_width],
        "pixel_target_size": [args.pixel_height, args.pixel_width],
        "video_keys": list(VIDEO_KEYS),
        "train_frames_per_episode": args.train_frames_per_episode,
        "val_frames_per_episode": args.val_frames_per_episode,
        "max_episodes_per_split": args.max_episodes_per_split,
        "records": records,
    }


def _finalize(cache_root: Path) -> None:
    plan_path = cache_root / "cache_plan.json"
    if not plan_path.is_file():
        raise FileNotFoundError(f"Cache plan is missing: {plan_path}")
    with open(plan_path, "r") as handle:
        plan = json.load(handle)
    index_records = []
    missing = []
    expected_feature_shape = None
    expected_pixel_shape = None
    expected_grid = None
    for record in plan["records"]:
        tensor_path = episode_cache_path(cache_root, record)
        metadata_path = tensor_path.with_suffix(".json")
        if not tensor_path.is_file() or not metadata_path.is_file():
            missing.append(str(tensor_path))
            continue
        with open(metadata_path, "r") as handle:
            metadata = json.load(handle)
        feature_shape = metadata["feature_shape"][-2:]
        pixel_shape = metadata["pixel_shape"][-3:]
        grid = metadata["image_grid_thw"]
        if metadata.get("frame_indices") != record["frame_indices"]:
            raise ValueError(
                f"Frame-selection mismatch between cache plan and shard metadata: {metadata_path}"
            )
        if int(metadata["feature_shape"][0]) != len(record["frame_indices"]):
            raise ValueError(f"Frame-count mismatch in cache shard: {metadata_path}")
        expected_feature_shape = expected_feature_shape or feature_shape
        expected_pixel_shape = expected_pixel_shape or pixel_shape
        expected_grid = expected_grid or grid
        if feature_shape != expected_feature_shape or pixel_shape != expected_pixel_shape or grid != expected_grid:
            raise ValueError(f"Inconsistent cache shard metadata: {metadata_path}")
        index_records.append(
            {
                **{key: record[key] for key in ("dataset", "outcome", "task", "split", "episode_index")},
                "num_frames": int(metadata["feature_shape"][0]),
                "path": str(tensor_path.relative_to(cache_root)),
                "metadata_path": str(metadata_path.relative_to(cache_root)),
            }
        )
    if missing:
        raise RuntimeError(f"Teacher cache is incomplete; {len(missing)} shards are missing. First: {missing[:5]}")
    if not index_records:
        raise RuntimeError("No teacher-cache shards were found")
    cache_spec = {
        key: plan[key]
        for key in (
            "version",
            "model",
            "model_config_sha256",
            "data_root",
            "manifest",
            "manifest_sha256",
            "image_size",
            "pixel_target_size",
            "video_keys",
            "train_frames_per_episode",
            "val_frames_per_episode",
            "max_episodes_per_split",
        )
    }
    cache_spec.update(
        {
            "image_grid_thw": expected_grid,
            "native_feature_shape": expected_feature_shape,
            "pixel_target_shape": expected_pixel_shape,
            "export_dtype": "bfloat16",
            "posterior": "not_applicable_teacher_features",
        }
    )
    totals = {}
    for split in ("train", "val"):
        selected = [record for record in index_records if record["split"] == split]
        totals[split] = {
            "episodes": len(selected),
            "frames": sum(record["num_frames"] for record in selected),
            "views": sum(record["num_frames"] for record in selected) * len(VIDEO_KEYS),
        }
    atomic_json_dump(cache_spec, cache_root / "cache_spec.json")
    atomic_json_dump(
        {"version": CACHE_VERSION, "totals": totals, "records": index_records},
        cache_root / "index.json",
    )
    print(json.dumps({"cache_root": str(cache_root), "totals": totals, "cache_spec": cache_spec}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("/mnt/dataset/wfm-chuyao/TokenWorld/models/Qwen3-VL-4B-Instruct"),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/mnt/dataset/wfm-chuyao/TokenWorld/data/lerobot"),
    )
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-height", type=int, default=288)
    parser.add_argument("--image-width", type=int, default=384)
    parser.add_argument("--pixel-height", type=int, default=96)
    parser.add_argument("--pixel-width", type=int, default=128)
    parser.add_argument("--image-batch-size", type=int, default=12)
    parser.add_argument("--train-frames-per-episode", type=int, default=32)
    parser.add_argument(
        "--val-frames-per-episode",
        type=int,
        default=0,
        help="0 caches every held-out validation frame",
    )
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
        raise RuntimeError("Qwen teacher extraction requires CUDA")
    rank, world_size, local_rank = distributed_info()
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    records = build_episode_records(
        args.data_root,
        args.manifest,
        args.train_frames_per_episode,
        args.val_frames_per_episode,
        args.max_episodes_per_split,
    )
    current_plan = _plan(args, records)
    if rank == 0:
        existing_plan_path = args.output / "cache_plan.json"
        if existing_plan_path.is_file() and not args.overwrite:
            with open(existing_plan_path, "r") as handle:
                existing_plan = json.load(handle)
            if existing_plan != current_plan:
                raise ValueError(
                    f"Cache plan at {existing_plan_path} differs from the requested extraction. "
                    "Use a new --output directory or pass --overwrite to rebuild every shard."
                )
        atomic_json_dump(current_plan, existing_plan_path)
    assigned = records[rank::world_size]
    pending = []
    for record in assigned:
        tensor_path = episode_cache_path(args.output, record)
        metadata_path = tensor_path.with_suffix(".json")
        if args.overwrite or not (tensor_path.is_file() and metadata_path.is_file()):
            pending.append(record)
    print(f"[rank {rank}/{world_size}] assigned={len(assigned)} pending={len(pending)}", flush=True)
    if not pending:
        return
    processor = AutoProcessor.from_pretrained(args.model)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    ).to(device).eval()
    image_size = (args.image_height, args.image_width)
    pixel_size = (args.pixel_height, args.pixel_width)
    for item_index, record in enumerate(pending, start=1):
        started = time.perf_counter()
        tensor_path = episode_cache_path(args.output, record)
        frames = _decode_selected_frames(
            resolve_video_paths(args.data_root, record),
            record["frame_indices"],
            image_size,
        )
        features, pixels, grid = _extract_episode(
            model,
            processor,
            device,
            frames,
            args.image_batch_size,
            pixel_size,
        )
        payload = {
            "version": CACHE_VERSION,
            "dataset": record["dataset"],
            "outcome": record["outcome"],
            "task": record["task"],
            "split": record["split"],
            "episode_index": int(record["episode_index"]),
            "episode_length": int(record["episode_length"]),
            "frame_indices": list(map(int, record["frame_indices"])),
            "features": features,
            "pixels": pixels,
        }
        atomic_torch_save(payload, tensor_path)
        atomic_json_dump(
            {
                "version": CACHE_VERSION,
                "feature_shape": list(features.shape),
                "feature_dtype": str(features.dtype),
                "pixel_shape": list(pixels.shape),
                "pixel_dtype": str(pixels.dtype),
                "image_grid_thw": grid,
                "frame_indices": payload["frame_indices"],
            },
            tensor_path.with_suffix(".json"),
        )
        elapsed = time.perf_counter() - started
        print(
            f"[rank {rank}] {item_index}/{len(pending)} {record['split']} "
            f"{record['dataset']}:{record['episode_index']} frames={len(frames)} "
            f"feature_shape={tuple(features.shape)} seconds={elapsed:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
