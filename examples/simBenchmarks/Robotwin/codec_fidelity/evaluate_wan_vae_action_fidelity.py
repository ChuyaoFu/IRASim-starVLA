"""Evaluate RGB -> Wan VAE -> RGB fidelity through a frozen QwenOFT policy."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import av
import numpy as np
import torch
from diffusers import AutoencoderKLWan
from omegaconf import OmegaConf
from PIL import Image

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[3]
for _path in (_ROOT, _HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from common import atomic_json_dump, normalize_qwen_image_features, sha256_file  # noqa: E402
from evaluate_svae_action_fidelity import (  # noqa: E402
    FidelityAccumulator,
    _action_instruction,
    _action_metrics,
    _load_state_dict,
    _physical_action_metrics,
    _policy_signature,
)
from starVLA.model.framework.base_framework import build_framework  # noqa: E402
from starVLA.model.framework.share_tools import apply_config_compat  # noqa: E402


VIDEO_KEYS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)


def _video_paths(data_root: Path, dataset: str, episode_index: int) -> list[Path]:
    dataset_dir = data_root / dataset
    with open(dataset_dir / "meta/info.json", "r") as handle:
        info = json.load(handle)
    fields = {
        "episode_index": int(episode_index),
        "episode_chunk": int(episode_index) // int(info["chunks_size"]),
    }
    paths = [
        dataset_dir / str(info["video_path"]).format(video_key=key, **fields)
        for key in VIDEO_KEYS
    ]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Episode {episode_index} is missing video views: {missing}")
    return paths


def _read_selected_images(
    paths: list[Path],
    frame_indices: list[int],
    image_size: tuple[int, int],
) -> dict[int, list[Image.Image]]:
    requested = set(map(int, frame_indices))
    selected: dict[int, list[Image.Image]] = {index: [] for index in requested}
    height, width = image_size
    for path in paths:
        container = av.open(str(path))
        found = set()
        try:
            for frame_index, frame in enumerate(container.decode(video=0)):
                if frame_index not in requested:
                    if frame_index > max(requested):
                        break
                    continue
                image = frame.to_image().convert("RGB").resize(
                    (width, height), Image.Resampling.BILINEAR
                )
                selected[frame_index].append(image)
                found.add(frame_index)
                if found == requested:
                    break
        finally:
            container.close()
        missing = requested - found
        if missing:
            raise RuntimeError(f"{path} is missing requested frames {sorted(missing)}")
    for frame_index, images in selected.items():
        if len(images) != len(paths):
            raise RuntimeError(
                f"Frame {frame_index} has {len(images)} views, expected {len(paths)}"
            )
    return selected


@torch.inference_mode()
def _wan_round_trip(
    vae: AutoencoderKLWan,
    images: list[list[Image.Image]],
    device: torch.device,
) -> tuple[list[list[Image.Image]], torch.Tensor]:
    batch_size = len(images)
    views = len(images[0])
    arrays = [np.asarray(image, dtype=np.uint8) for sample in images for image in sample]
    pixels = torch.from_numpy(np.stack(arrays)).to(device=device, dtype=torch.float32)
    pixels = pixels.permute(0, 3, 1, 2).div_(255.0)
    video = pixels.mul(2.0).sub_(1.0).unsqueeze(2)
    latent = vae.encode(video).latent_dist.mean
    reconstruction = vae.decode(latent).sample[:, :, 0].add_(1.0).div_(2.0).clamp_(0.0, 1.0)
    uint8 = (
        reconstruction.mul(255.0)
        .round_()
        .to(dtype=torch.uint8, device="cpu")
        .permute(0, 2, 3, 1)
        .numpy()
    )
    reconstructed = [
        [Image.fromarray(uint8[sample * views + view], mode="RGB") for view in range(views)]
        for sample in range(batch_size)
    ]
    return reconstructed, latent


@torch.inference_mode()
def _qwen_features_and_template(
    policy,
    images: list[list[Image.Image]],
    task: str,
    outcome: str,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    instruction = _action_instruction(policy, task, outcome)
    inputs = policy.qwen_vl_interface.build_qwenvl_inputs(
        images=images,
        instructions=[instruction] * len(images),
    )
    causal_model = policy.qwen_vl_interface.model
    image_grid_thw = inputs["image_grid_thw"]
    vision_config = causal_model.config.vision_config
    merge_area = int(vision_config.spatial_merge_size) ** 2
    native_counts = [
        int(time * height * width) // merge_area
        for time, height, width in image_grid_thw.tolist()
    ]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = causal_model.get_image_features(inputs["pixel_values"], image_grid_thw)
    per_image = normalize_qwen_image_features(output, native_counts)
    if len(set(native_counts)) != 1:
        raise ValueError(f"All views must have the same token count, got {native_counts}")
    views = len(images[0])
    features = torch.stack(per_image, dim=0).reshape(
        len(images), views, native_counts[0], per_image[0].shape[-1]
    )
    template = {
        key: inputs[key]
        for key in ("input_ids", "attention_mask", "image_grid_thw")
    }
    return features, template


def _assert_same_template(reference: dict, candidate: dict) -> None:
    for key in ("input_ids", "attention_mask", "image_grid_thw"):
        if not torch.equal(reference[key], candidate[key]):
            raise ValueError(f"Original/reconstructed Qwen templates differ for {key}")


def _markdown(report: dict) -> str:
    fidelity = report["fidelity"]
    feature = fidelity["qwen_merger_features"]
    query = fidelity["qwen_action_token_hidden"]
    action = fidelity["normalized_actions"]
    physical = fidelity["physical_actions"]
    comparison = report["comparison_to_svae"]
    return "\n".join(
        [
            "# Wan VAE RGB round-trip → QwenOFT action fidelity",
            "",
            f"- Evaluation: {report['evaluation']['frames']} frames, "
            f"{report['evaluation']['episodes']} held-out success episodes",
            "- Wan path: RGB → posterior-mean encode/decode → reconstructed RGB",
            f"- Action output: `{report['action_expert']['horizon']} × "
            f"{report['action_expert']['action_dim']}` per frame",
            "",
            "| Level | NMSE | Relative RMSE | Cosine | MAE |",
            "|---|---:|---:|---:|---:|",
            f"| Qwen merger feature | {feature['nmse']:.6g} | "
            f"{feature['relative_rmse']:.6g} | {feature['row_cosine_similarity']:.6g} | "
            f"{feature['mae']:.6g} |",
            f"| Qwen action-token hidden | {query['nmse']:.6g} | "
            f"{query['relative_rmse']:.6g} | {query['row_cosine_similarity']:.6g} | "
            f"{query['mae']:.6g} |",
            f"| Normalized action | {action['nmse']:.6g} | "
            f"{action['relative_rmse']:.6g} | "
            f"{action['action_vector_cosine_similarity']:.6g} | {action['mae']:.6g} |",
            "",
            f"Normalized action MAE/RMSE: **{action['mae']:.6g} / {action['rmse']:.6g}**; "
            f"physical joint MAE/RMSE: **{physical['joint_mae']:.6g} / "
            f"{physical['joint_rmse']:.6g}**.",
            "",
            f"Relative to S-VAE, Wan action MAE is **{comparison['action_mae_ratio_wan_over_svae']:.3f}×** "
            f"and RMSE is **{comparison['action_rmse_ratio_wan_over_svae']:.3f}×**.",
            "",
            "This is a paired frozen-policy fidelity test, not a closed-loop success-rate test.",
            "",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--sample-report", type=Path, required=True)
    parser.add_argument("--wan-model", type=Path, required=True)
    parser.add_argument("--action-config", type=Path, required=True)
    parser.add_argument("--action-checkpoint", type=Path, required=True)
    parser.add_argument("--action-statistics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-episodes", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not str(args.device).startswith("cuda"):
        raise RuntimeError("Wan/Qwen action-fidelity evaluation requires CUDA")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    for name in (
        "data_root",
        "sample_report",
        "wan_model",
        "action_config",
        "action_checkpoint",
        "action_statistics",
        "output",
    ):
        setattr(args, name, getattr(args, name).resolve())

    with open(args.sample_report, "r") as handle:
        svae_report = json.load(handle)
    samples = svae_report["evaluation"].get("samples")
    if not samples:
        raise ValueError("The S-VAE report must contain the exact evaluation samples")
    if args.max_episodes > 0:
        samples = samples[: args.max_episodes]

    config = apply_config_compat(OmegaConf.load(args.action_config))
    policy = build_framework(config)
    incompatible = policy.load_state_dict(_load_state_dict(args.action_checkpoint), strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Action checkpoint mismatch: missing={incompatible.missing_keys[:20]}, "
            f"unexpected={incompatible.unexpected_keys[:20]}"
        )
    policy = policy.to(device).eval().requires_grad_(False)
    vae = AutoencoderKLWan.from_pretrained(
        args.wan_model,
        subfolder="vae",
        torch_dtype=torch.float32,
        local_files_only=True,
    ).to(device).eval().requires_grad_(False)

    image_size = tuple(map(int, config.datasets.vla_data.obs_image_size))
    feature_metrics = FidelityAccumulator()
    text_hidden_metrics = FidelityAccumulator()
    query_metrics = FidelityAccumulator()
    teacher_actions = []
    reconstructed_actions = []
    per_task_teacher: dict[str, list[np.ndarray]] = defaultdict(list)
    per_task_reconstructed: dict[str, list[np.ndarray]] = defaultdict(list)
    latent_shapes = set()
    started = time.perf_counter()

    for sample_number, sample in enumerate(samples, start=1):
        task = str(sample["task"])
        outcome = str(svae_report["evaluation"]["outcome"])
        frame_indices = list(map(int, sample["frame_indices"]))
        paths = _video_paths(
            args.data_root,
            dataset="robotwin_success",
            episode_index=int(sample["episode_index"]),
        )
        selected_images = _read_selected_images(paths, frame_indices, image_size)
        for start in range(0, len(frame_indices), args.batch_size):
            indices = frame_indices[start : start + args.batch_size]
            original_images = [selected_images[index] for index in indices]
            reconstructed_images, latent = _wan_round_trip(vae, original_images, device)
            latent_shapes.add(tuple(latent.shape[1:]))

            teacher_features, teacher_template = _qwen_features_and_template(
                policy, original_images, task, outcome
            )
            reconstructed_features, reconstructed_template = _qwen_features_and_template(
                policy, reconstructed_images, task, outcome
            )
            _assert_same_template(teacher_template, reconstructed_template)
            feature_metrics.update(teacher_features, reconstructed_features)
            teacher_text, teacher_queries, teacher_action = _policy_signature(
                policy, teacher_template, teacher_features
            )
            reconstructed_text, reconstructed_queries, reconstructed_action = _policy_signature(
                policy, teacher_template, reconstructed_features
            )
            text_hidden_metrics.update(teacher_text, reconstructed_text)
            query_metrics.update(teacher_queries, reconstructed_queries)
            teacher_numpy = teacher_action.cpu().numpy()
            reconstructed_numpy = reconstructed_action.cpu().numpy()
            teacher_actions.append(teacher_numpy)
            reconstructed_actions.append(reconstructed_numpy)
            per_task_teacher[task].append(teacher_numpy)
            per_task_reconstructed[task].append(reconstructed_numpy)
            del latent, teacher_features, reconstructed_features
            del teacher_text, reconstructed_text, teacher_queries, reconstructed_queries
        print(
            f"[{sample_number}/{len(samples)}] {task} "
            f"episode={sample['episode_index']} frames={len(frame_indices)}",
            flush=True,
        )

    teacher_array = np.concatenate(teacher_actions, axis=0)
    reconstructed_array = np.concatenate(reconstructed_actions, axis=0)
    actions = _action_metrics(teacher_array, reconstructed_array)
    physical = _physical_action_metrics(
        teacher_array, reconstructed_array, args.action_statistics
    )
    per_task = {
        task: _action_metrics(
            np.concatenate(per_task_teacher[task], axis=0),
            np.concatenate(per_task_reconstructed[task], axis=0),
        )
        for task in sorted(per_task_teacher)
    }
    svae_actions = svae_report["fidelity"]["normalized_actions"]
    comparison = {
        "svae_report": str(args.sample_report),
        "svae_action_mae": float(svae_actions["mae"]),
        "wan_action_mae": float(actions["mae"]),
        "action_mae_ratio_wan_over_svae": float(actions["mae"] / svae_actions["mae"]),
        "svae_action_rmse": float(svae_actions["rmse"]),
        "wan_action_rmse": float(actions["rmse"]),
        "action_rmse_ratio_wan_over_svae": float(actions["rmse"] / svae_actions["rmse"]),
        "svae_action_cosine": float(svae_actions["action_vector_cosine_similarity"]),
        "wan_action_cosine": float(actions["action_vector_cosine_similarity"]),
    }
    vae_weights = args.wan_model / "vae/diffusion_pytorch_model.safetensors"
    report = {
        "version": 1,
        "protocol": "paired_original_rgb_vs_wan_vae_mean_round_trip",
        "evaluation": {
            "frames": int(teacher_array.shape[0]),
            "episodes": len(samples),
            "tasks": sorted(per_task_teacher),
            "action_scalar_pairs": int(teacher_array.size),
            "samples": samples,
            "no_feature_or_rgb_cache_created": True,
            "elapsed_seconds": time.perf_counter() - started,
        },
        "wan_vae": {
            "model": str(args.wan_model),
            "weights_sha256": sha256_file(vae_weights),
            "posterior": "mean",
            "latent_shapes_without_batch": [list(shape) for shape in sorted(latent_shapes)],
            "input_range": [-1.0, 1.0],
        },
        "action_expert": {
            "config": str(args.action_config),
            "checkpoint": str(args.action_checkpoint),
            "checkpoint_sha256": sha256_file(args.action_checkpoint),
            "statistics": str(args.action_statistics),
            "framework": str(config.framework.name),
            "horizon": int(policy.action_horizon),
            "action_dim": int(teacher_array.shape[-1]),
            "deterministic": True,
        },
        "fidelity": {
            "qwen_merger_features": feature_metrics.report(),
            "qwen_final_non_image_hidden": text_hidden_metrics.report(),
            "qwen_action_token_hidden": query_metrics.report(),
            "normalized_actions": actions,
            "physical_actions": physical,
            "normalized_actions_per_task": per_task,
        },
        "comparison_to_svae": comparison,
    }
    atomic_json_dump(report, args.output)
    markdown_path = args.output.with_suffix(".md")
    markdown_path.write_text(_markdown(report))
    print(json.dumps(report, indent=2), flush=True)
    print(f"Wrote {args.output} and {markdown_path}", flush=True)


if __name__ == "__main__":
    main()
