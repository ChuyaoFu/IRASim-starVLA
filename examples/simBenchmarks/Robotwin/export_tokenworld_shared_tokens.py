"""Export StarVLA shared tokens from the unified LeRobot dataset.

The output layout intentionally matches TokenWorld's existing simple RoboTwin
dataset reader, but token dimensions come from the StarVLA codec spec instead
of the legacy Pi0 constants.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import av
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from PIL import Image

from starVLA.model.framework.base_framework import build_framework
from starVLA.model.framework.share_tools import apply_config_compat


VIDEO_KEYS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)


def _resolve_checkpoint(path: Path) -> Path:
    if path.is_file():
        return path
    candidates = (
        path / "pytorch_model.pt",
        path / "model.safetensors",
        path / "final_model/pytorch_model.pt",
        path / "final_model/model.safetensors",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Could not resolve a StarVLA checkpoint below {path}")


def _load_state_dict(path: Path) -> dict:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and isinstance(state.get("state_dict"), dict):
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise TypeError(f"Unexpected checkpoint payload in {path}: {type(state)!r}")
    return {
        (key[len("module.") :] if key.startswith("module.") else key): value
        for key, value in state.items()
    }


def _atomic_json_dump(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def _atomic_torch_save(tensor: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(tensor, temporary)
    temporary.replace(path)


def _episode_paths(dataset_dir: Path, episode_index: int) -> tuple[Path, list[Path]]:
    with open(dataset_dir / "meta/info.json", "r") as handle:
        info = json.load(handle)
    chunk_size = int(info["chunks_size"])
    fields = {
        "episode_index": int(episode_index),
        "episode_chunk": int(episode_index) // chunk_size,
    }
    data_path = dataset_dir / str(info["data_path"]).format(**fields)
    video_paths = [
        dataset_dir / str(info["video_path"]).format(video_key=key, **fields)
        for key in VIDEO_KEYS
    ]
    missing = [str(path) for path in [data_path, *video_paths] if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Episode {episode_index} is incomplete; missing {missing}")
    return data_path, video_paths


def _encode_episode(
    interface,
    video_paths: list[Path],
    instruction: str,
    expected_frames: int,
    batch_size: int,
    image_size: tuple[int, int],
) -> torch.Tensor:
    """Return CPU float16 tokens shaped [T, V, N, D]."""
    image_height, image_width = image_size
    containers = [av.open(str(path)) for path in video_paths]
    decoders = [iter(container.decode(video=0)) for container in containers]
    token_batches = []
    try:
        for start in range(0, expected_frames, batch_size):
            current_batch = min(batch_size, expected_frames - start)
            examples = []
            for _ in range(current_batch):
                views = []
                for view_index, decoder in enumerate(decoders):
                    try:
                        frame = next(decoder)
                    except StopIteration as exc:
                        raise RuntimeError(
                            f"Video view {view_index} ended before frame {start + len(examples)}"
                        ) from exc
                    views.append(
                        frame.to_image()
                        .convert("RGB")
                        .resize((image_width, image_height), Image.Resampling.BILINEAR)
                    )
                examples.append(views)

            qwen_inputs = interface.build_qwenvl_inputs(
                images=examples,
                instructions=[instruction] * len(examples),
            )
            encoded = interface.extract_shared_vision_tokens(qwen_inputs)["tokens"]
            token_batches.append(encoded.detach().to(device="cpu", dtype=torch.float16))
    finally:
        for container in containers:
            container.close()
    return torch.cat(token_batches, dim=0)


def _iter_manifest_episodes(manifest: dict):
    for dataset_name, dataset_entry in manifest["datasets"].items():
        outcome = str(dataset_entry["outcome"])
        for task_name, task_entry in dataset_entry["tasks"].items():
            for split in ("train", "val"):
                for episode_index in task_entry[split]:
                    yield dataset_name, outcome, task_name, split, int(episode_index)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("examples/simBenchmarks/Robotwin/train_files/tokenworld_starvla_shared_tokens.yaml"),
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/mnt/dataset/wfm-chuyao/TokenWorld/data/lerobot"),
    )
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    manifest_path = args.manifest or args.data_root / "tokenworld_episode_split.json"
    output_root = args.output or args.data_root / "tokenworld_cache"
    with open(manifest_path, "r") as handle:
        manifest = json.load(handle)

    cfg = apply_config_compat(OmegaConf.load(args.config))
    model = build_framework(cfg)
    checkpoint_path = _resolve_checkpoint(args.checkpoint)
    incompatible = model.load_state_dict(_load_state_dict(checkpoint_path), strict=False)
    unexpected = [key for key in incompatible.unexpected_keys if not key.endswith("num_batches_tracked")]
    if unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys (first 20): {unexpected[:20]}")
    model = model.to(args.device).eval()
    interface = model.qwen_vl_interface
    token_spec = interface.shared_vision_token_spec
    if token_spec is None:
        raise RuntimeError("The StarVLA config must enable framework.qwenvl.shared_token_space")
    image_size = tuple(map(int, cfg.datasets.vla_data.obs_image_size))
    if len(image_size) != 2:
        raise ValueError(f"obs_image_size must be [height,width], got {image_size}")
    spec_image_size = token_spec.get("image_size")
    if spec_image_size is not None and tuple(map(int, spec_image_size)) != image_size:
        raise ValueError(
            f"Dataset image size {image_size} does not match shared-token spec {spec_image_size}"
        )

    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    output_spec = dict(token_spec)
    output_spec.update(
        {
            "num_views": len(VIDEO_KEYS),
            "video_keys": list(VIDEO_KEYS),
            "episode_split_manifest": str(manifest_path.resolve()),
            "episode_split_sha256": manifest_sha256,
            "checkpoint": str(checkpoint_path.resolve()),
        }
    )
    _atomic_json_dump(output_spec, output_root / "token_spec.json")

    completed = 0
    for dataset_name, outcome, task_name, split, episode_index in _iter_manifest_episodes(manifest):
        episode_key = f"{outcome}_episode_{episode_index:06d}"
        token_paths = [
            output_root / "vlm_tokens" / split / episode_key / f"cam_{view_index}.pth"
            for view_index in range(len(VIDEO_KEYS))
        ]
        annotation_path = output_root / f"annotation_{task_name}" / split / f"{episode_key}.json"
        if not args.overwrite and annotation_path.is_file() and all(path.is_file() for path in token_paths):
            completed += 1
            continue

        dataset_dir = args.data_root / dataset_name
        parquet_path, video_paths = _episode_paths(dataset_dir, episode_index)
        frame = pd.read_parquet(parquet_path)
        actions = np.stack(frame["action"].to_numpy()).astype(np.float32)
        states = np.stack(frame["observation.state"].to_numpy()).astype(np.float32)
        if len(actions) != len(states):
            raise ValueError(f"Action/state length mismatch in {parquet_path}")

        with torch.inference_mode():
            tokens = _encode_episode(
                interface,
                video_paths,
                instruction=task_name,
                expected_frames=len(actions),
                batch_size=args.batch_size,
                image_size=image_size,
            )
        if tuple(tokens.shape[1:]) != (
            len(VIDEO_KEYS),
            int(token_spec["tokens_per_view"]),
            int(token_spec["token_dim"]),
        ):
            raise ValueError(f"Unexpected shared token shape for {episode_key}: {tuple(tokens.shape)}")
        for view_index, token_path in enumerate(token_paths):
            _atomic_torch_save(tokens[:, view_index].contiguous(), token_path)

        annotation = {
            "task": task_name,
            "outcome": outcome,
            "source_dataset": dataset_name,
            "source_episode_index": episode_index,
            "action": actions.tolist(),
            "state": states.tolist(),
            "vlm_tokens": [
                {"vlm_token_path": str(path.relative_to(output_root))} for path in token_paths
            ],
        }
        _atomic_json_dump(annotation, annotation_path)
        completed += 1
        print(
            f"[{completed}] {task_name}/{split}/{episode_key}: "
            f"frames={len(actions)}, tokens={tuple(tokens.shape)}"
        )

    print(f"Export complete: {completed} episodes at {output_root}")


if __name__ == "__main__":
    main()
