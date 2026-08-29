"""Paired S-VAE fidelity evaluation through a trained QwenOFT action expert.

The teacher branch injects cached, frozen-Qwen merger features directly into
the trained policy.  The reconstruction branch first applies the S-VAE
posterior-mean encode/decode round trip and then uses the identical prompt,
language backbone, and deterministic MLP action head.  No feature cache is
created by this evaluator.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[3]
for _path in (_ROOT, _HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from common import (  # noqa: E402
    atomic_json_dump,
    evenly_spaced_indices,
    load_cache_index,
    load_codec_checkpoint,
    sha256_file,
)
from starVLA.model.framework.base_framework import build_framework  # noqa: E402
from starVLA.model.framework.share_tools import apply_config_compat  # noqa: E402


ACTION_DIMENSION_NAMES = [
    *(f"left_joint_{index}" for index in range(6)),
    *(f"right_joint_{index}" for index in range(6)),
    "left_gripper",
    "right_gripper",
]


def _load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and isinstance(state.get("state_dict"), dict):
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise TypeError(f"Unexpected action checkpoint payload: {type(state)!r}")
    return {
        (key[len("module.") :] if key.startswith("module.") else key): value
        for key, value in state.items()
    }


def _selected_frames(
    index: dict,
    split: str,
    outcome: str,
    frames_per_episode: int,
    max_frames: int,
    seed: int,
) -> list[tuple[dict, int]]:
    selected = []
    for record in index["records"]:
        if record["split"] != split or record.get("outcome") != outcome:
            continue
        frame_indices = evenly_spaced_indices(int(record["num_frames"]), frames_per_episode)
        selected.extend((record, frame_index) for frame_index in frame_indices)
    if not selected:
        raise ValueError(f"No cache records match split={split!r}, outcome={outcome!r}")
    random.Random(seed).shuffle(selected)
    return selected[:max_frames] if max_frames > 0 else selected


def _action_instruction(policy, task: str, outcome: str) -> str:
    action_tokens = policy.action_token * policy.chunk_len
    suffix = (
        f" Please predict the next {policy.chunk_len} robot actions: "
        f"<action>{action_tokens}<action>."
    )
    return f"{task}\nTrajectory outcome: {outcome}." + suffix


def _build_template(
    policy,
    batch_size: int,
    num_views: int,
    image_size: tuple[int, int],
    task: str,
    outcome: str,
    expected_grid: list[int],
) -> dict[str, torch.Tensor]:
    height, width = image_size
    dummy = Image.new("RGB", (width, height))
    instruction = _action_instruction(policy, task, outcome)
    inputs = policy.qwen_vl_interface.build_qwenvl_inputs(
        images=[[dummy] * num_views for _ in range(batch_size)],
        instructions=[instruction] * batch_size,
    )
    grids = inputs["image_grid_thw"].tolist()
    if grids != [expected_grid] * (batch_size * num_views):
        raise ValueError(
            f"Policy template grid mismatch: expected {expected_grid}, got {grids}"
        )
    return {
        key: inputs[key]
        for key in ("input_ids", "attention_mask", "image_grid_thw")
    }


def _injected_inputs(
    policy,
    template: dict[str, torch.Tensor],
    features: torch.Tensor,
) -> tuple[dict, torch.Tensor, torch.Tensor]:
    causal_model = policy.qwen_vl_interface.model
    backbone = causal_model.model
    input_ids = template["input_ids"]
    attention_mask = template["attention_mask"]
    image_grid_thw = template["image_grid_thw"]
    inputs_embeds = causal_model.get_input_embeddings()(input_ids)
    flat_features = features.reshape(-1, features.shape[-1]).to(
        device=inputs_embeds.device,
        dtype=inputs_embeds.dtype,
    )
    image_mask, _ = backbone.get_placeholder_mask(
        input_ids,
        inputs_embeds=inputs_embeds,
        image_features=flat_features,
    )
    inputs_embeds = inputs_embeds.masked_scatter(image_mask, flat_features)
    try:
        position_ids, _ = backbone.get_rope_index(
            input_ids=input_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=None,
            attention_mask=attention_mask,
        )
    except TypeError:
        position_ids = None
    forward_inputs = {
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "use_cache": False,
        "output_hidden_states": False,
        "return_dict": True,
    }
    if position_ids is not None:
        forward_inputs["position_ids"] = position_ids
    image_token_id = int(causal_model.config.image_token_id)
    text_mask = attention_mask.bool() & input_ids.ne(image_token_id)
    return forward_inputs, input_ids, text_mask


@torch.inference_mode()
def _policy_signature(
    policy,
    template: dict[str, torch.Tensor],
    features: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    forward_inputs, input_ids, text_mask = _injected_inputs(policy, template, features)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = policy.qwen_vl_interface.model.model(**forward_inputs)
    last_hidden = output.last_hidden_state
    action_queries = policy._gather_action_token_embeddings(
        last_hidden,
        input_ids,
        action_token_id=policy.action_token_id,
    )
    with torch.autocast("cuda", dtype=torch.float32):
        actions = policy.action_model.predict_action(action_queries)
    return last_hidden[text_mask].float(), action_queries.float(), actions.float()


class FidelityAccumulator:
    """Streaming element errors plus row-wise cosine similarity."""

    def __init__(self) -> None:
        self.sse = 0.0
        self.reference_energy = 0.0
        self.absolute_error = 0.0
        self.elements = 0
        self.cosine_sum = 0.0
        self.cosine_rows = 0
        self.maximum = 0.0

    def update(self, reference: torch.Tensor, candidate: torch.Tensor) -> None:
        reference = reference.detach().double()
        candidate = candidate.detach().double()
        difference = candidate - reference
        self.sse += float(difference.square().sum().cpu())
        self.reference_energy += float(reference.square().sum().cpu())
        self.absolute_error += float(difference.abs().sum().cpu())
        self.elements += difference.numel()
        self.maximum = max(self.maximum, float(difference.abs().max().cpu()))
        flat_reference = reference.reshape(-1, reference.shape[-1])
        flat_candidate = candidate.reshape(-1, candidate.shape[-1])
        cosine = F.cosine_similarity(flat_candidate, flat_reference, dim=-1)
        self.cosine_sum += float(cosine.sum().cpu())
        self.cosine_rows += cosine.numel()

    def report(self) -> dict:
        nmse = self.sse / max(self.reference_energy, 1.0e-12)
        return {
            "mse": self.sse / max(self.elements, 1),
            "mae": self.absolute_error / max(self.elements, 1),
            "max_absolute_error": self.maximum,
            "nmse": nmse,
            "relative_rmse": math.sqrt(nmse),
            "row_cosine_similarity": self.cosine_sum / max(self.cosine_rows, 1),
            "elements": self.elements,
            "rows": self.cosine_rows,
        }


def _pearson(reference: np.ndarray, candidate: np.ndarray) -> float:
    reference = reference.reshape(-1).astype(np.float64)
    candidate = candidate.reshape(-1).astype(np.float64)
    reference -= reference.mean()
    candidate -= candidate.mean()
    denominator = np.linalg.norm(reference) * np.linalg.norm(candidate)
    return float(np.dot(reference, candidate) / denominator) if denominator else float("nan")


def _action_metrics(reference: np.ndarray, candidate: np.ndarray) -> dict:
    difference = candidate.astype(np.float64) - reference.astype(np.float64)
    absolute = np.abs(difference)
    squared = np.square(difference)
    reference_energy = np.square(reference.astype(np.float64)).sum()
    nmse = float(squared.sum() / max(reference_energy, 1.0e-12))
    flat_reference = reference.reshape(-1, reference.shape[-1])
    flat_candidate = candidate.reshape(-1, candidate.shape[-1])
    cosine_denominator = np.linalg.norm(flat_reference, axis=-1) * np.linalg.norm(
        flat_candidate, axis=-1
    )
    cosine = np.divide(
        np.sum(flat_reference * flat_candidate, axis=-1),
        cosine_denominator,
        out=np.zeros_like(cosine_denominator, dtype=np.float64),
        where=cosine_denominator > 0,
    )
    return {
        "mae": float(absolute.mean()),
        "rmse": float(np.sqrt(squared.mean())),
        "max_absolute_error": float(absolute.max()),
        "nmse": nmse,
        "relative_rmse": math.sqrt(nmse),
        "action_vector_cosine_similarity": float(cosine.mean()),
        "global_pearson": _pearson(reference, candidate),
        "teacher_rms": float(np.sqrt(np.square(reference.astype(np.float64)).mean())),
        "teacher_std": float(reference.astype(np.float64).std()),
        "absolute_error_percentiles": {
            f"p{percentile}": float(np.percentile(absolute, percentile))
            for percentile in (50, 90, 95, 99)
        },
        "absolute_error_threshold_fraction": {
            f"le_{threshold:g}": float((absolute <= threshold).mean())
            for threshold in (0.01, 0.05, 0.1, 0.25, 0.5, 1.0)
        },
        "per_dimension": [
            {
                "name": name,
                "mae": float(absolute[..., index].mean()),
                "rmse": float(np.sqrt(squared[..., index].mean())),
                "max_absolute_error": float(absolute[..., index].max()),
            }
            for index, name in enumerate(ACTION_DIMENSION_NAMES)
        ],
        "per_horizon_mae": absolute.mean(axis=(0, 2)).tolist(),
    }


def _physical_action_metrics(
    reference: np.ndarray,
    candidate: np.ndarray,
    statistics_path: Path,
) -> dict:
    with open(statistics_path, "r") as handle:
        all_statistics = json.load(handle)
    if len(all_statistics) != 1:
        raise ValueError(
            "Action expert statistics must contain exactly one embodiment; "
            f"got {list(all_statistics)}"
        )
    statistics_key, embodiment = next(iter(all_statistics.items()))
    action_statistics = embodiment["action"]
    minimum = np.asarray(action_statistics["min"], dtype=np.float64)
    maximum = np.asarray(action_statistics["max"], dtype=np.float64)
    if minimum.shape != (reference.shape[-1],) or maximum.shape != minimum.shape:
        raise ValueError("Action statistics do not match the policy action dimension")

    # AgilexData50Config uses min-max for 12 joints and binary for two grippers.
    joint_reference = (reference[..., :12] + 1.0) * 0.5 * (
        maximum[:12] - minimum[:12]
    ) + minimum[:12]
    joint_candidate = (candidate[..., :12] + 1.0) * 0.5 * (
        maximum[:12] - minimum[:12]
    ) + minimum[:12]
    difference = joint_candidate - joint_reference
    absolute = np.abs(difference)
    gripper_reference = reference[..., 12:] > 0.49
    gripper_candidate = candidate[..., 12:] > 0.49
    return {
        "statistics_key": statistics_key,
        "joint_units": "RoboTwin absolute joint-position units",
        "joint_mae": float(absolute.mean()),
        "joint_rmse": float(np.sqrt(np.square(difference).mean())),
        "joint_max_absolute_error": float(absolute.max()),
        "joint_absolute_error_percentiles": {
            f"p{percentile}": float(np.percentile(absolute, percentile))
            for percentile in (50, 90, 95, 99)
        },
        "per_joint_mae": {
            ACTION_DIMENSION_NAMES[index]: float(absolute[..., index].mean())
            for index in range(12)
        },
        "gripper_binary_agreement": float(
            (gripper_reference == gripper_candidate).mean()
        ),
        "per_gripper_binary_agreement": {
            ACTION_DIMENSION_NAMES[index + 12]: float(
                (gripper_reference[..., index] == gripper_candidate[..., index]).mean()
            )
            for index in range(2)
        },
    }


def _markdown_report(report: dict) -> str:
    latent = report["fidelity"]["qwen_merger_features"]
    query = report["fidelity"]["qwen_action_token_hidden"]
    action = report["fidelity"]["normalized_actions"]
    physical = report["fidelity"]["physical_actions"]
    lines = [
        "# S-VAE → QwenOFT action fidelity",
        "",
        f"- Evaluation frames: {report['evaluation']['frames']} from "
        f"{report['evaluation']['episodes']} held-out success episodes",
        f"- S-VAE latent: `{report['codec']['tokens_per_view']} × "
        f"{report['codec']['token_dim']}` per view (posterior mean)",
        f"- Action output: `{report['action_expert']['horizon']} × "
        f"{report['action_expert']['action_dim']}` per frame",
        "",
        "| Level | NMSE | Relative RMSE | Cosine | MAE |",
        "|---|---:|---:|---:|---:|",
        f"| Qwen merger feature | {latent['nmse']:.6g} | "
        f"{latent['relative_rmse']:.6g} | {latent['row_cosine_similarity']:.6g} | "
        f"{latent['mae']:.6g} |",
        f"| Qwen action-token hidden | {query['nmse']:.6g} | "
        f"{query['relative_rmse']:.6g} | {query['row_cosine_similarity']:.6g} | "
        f"{query['mae']:.6g} |",
        f"| Normalized action | {action['nmse']:.6g} | "
        f"{action['relative_rmse']:.6g} | "
        f"{action['action_vector_cosine_similarity']:.6g} | {action['mae']:.6g} |",
        "",
        f"Normalized action RMSE: **{action['rmse']:.6g}**; "
        f"p95 |Δ|: **{action['absolute_error_percentiles']['p95']:.6g}**; "
        f"max |Δ|: **{action['max_absolute_error']:.6g}**.",
        "",
        f"Physical joint MAE/RMSE: **{physical['joint_mae']:.6g} / "
        f"{physical['joint_rmse']:.6g}**; gripper binary agreement: "
        f"**{physical['gripper_binary_agreement']:.2%}**.",
        "",
        "This is a paired representation-fidelity test with a frozen, deterministic "
        "action expert; it is not a closed-loop RoboTwin success-rate evaluation.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--codec-checkpoint", type=Path, required=True)
    parser.add_argument("--action-config", type=Path, required=True)
    parser.add_argument("--action-checkpoint", type=Path, required=True)
    parser.add_argument("--action-statistics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--outcome", default="success")
    parser.add_argument("--frames-per-episode", type=int, default=8)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=3047)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if not torch.cuda.is_available() or not str(args.device).startswith("cuda"):
        raise RuntimeError("The QwenOFT action-fidelity evaluator requires CUDA")
    if args.frames_per_episode <= 0 or args.batch_size <= 0:
        raise ValueError("--frames-per-episode and --batch-size must be positive")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    for name in (
        "cache",
        "codec_checkpoint",
        "action_config",
        "action_checkpoint",
        "action_statistics",
        "output",
    ):
        setattr(args, name, getattr(args, name).resolve())

    index = load_cache_index(args.cache)
    with open(args.cache / "cache_spec.json", "r") as handle:
        cache_spec = json.load(handle)
    selected = _selected_frames(
        index,
        args.split,
        args.outcome,
        args.frames_per_episode,
        args.max_frames,
        args.seed,
    )
    selected_by_record: dict[str, list[int]] = defaultdict(list)
    record_by_path = {}
    for record, frame_index in selected:
        selected_by_record[record["path"]].append(frame_index)
        record_by_path[record["path"]] = record

    codec, codec_payload = load_codec_checkpoint(args.codec_checkpoint, device=device)
    codec.eval()
    if codec_payload["codec_config"]["method"] != "symmetric_qwen":
        raise ValueError("This evaluator expects the trained symmetric_qwen S-VAE")

    config = apply_config_compat(OmegaConf.load(args.action_config))
    action_base_model = Path(str(config.framework.qwenvl.base_vlm)).resolve()
    action_base_config = action_base_model / "config.json"
    cached_model_config_sha256 = cache_spec.get("model_config_sha256")
    if cached_model_config_sha256:
        if not action_base_config.is_file():
            raise FileNotFoundError(
                f"Action expert base-model config is missing: {action_base_config}"
            )
        if sha256_file(action_base_config) != cached_model_config_sha256:
            raise ValueError(
                "Cached merger features and action expert use different Qwen base-model configs"
            )
    policy = build_framework(config)
    incompatible = policy.load_state_dict(_load_state_dict(args.action_checkpoint), strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "Action checkpoint/model mismatch: "
            f"missing={incompatible.missing_keys[:20]}, "
            f"unexpected={incompatible.unexpected_keys[:20]}"
        )
    policy = policy.to(device).eval()
    for parameter in policy.parameters():
        parameter.requires_grad_(False)

    image_size = tuple(map(int, cache_spec["image_size"]))
    expected_grid = list(map(int, cache_spec["image_grid_thw"]))
    expected_feature_shape = tuple(map(int, cache_spec["native_feature_shape"]))
    template_cache = {}
    merger_metrics = FidelityAccumulator()
    text_hidden_metrics = FidelityAccumulator()
    action_query_metrics = FidelityAccumulator()
    teacher_actions = []
    reconstructed_actions = []
    task_teacher_actions: dict[str, list[np.ndarray]] = defaultdict(list)
    task_reconstructed_actions: dict[str, list[np.ndarray]] = defaultdict(list)
    evaluated_episode_paths = set()
    started = time.perf_counter()

    for record_number, (relative_path, frame_indices) in enumerate(
        selected_by_record.items(), start=1
    ):
        record = record_by_path[relative_path]
        payload = torch.load(args.cache / relative_path, map_location="cpu", weights_only=True)
        all_features = payload["features"]
        for start in range(0, len(frame_indices), args.batch_size):
            indices = frame_indices[start : start + args.batch_size]
            teacher = all_features[indices].to(device)
            if tuple(teacher.shape[2:]) != expected_feature_shape:
                raise ValueError(
                    f"Cached feature shape {tuple(teacher.shape[2:])} does not match "
                    f"cache spec {expected_feature_shape}"
                )
            batch_size, views, native_tokens, feature_dim = teacher.shape
            flat_views = teacher.reshape(batch_size * views, native_tokens, feature_dim)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                latent = codec.encode(list(flat_views.unbind(0)))
                reconstructed = torch.stack(
                    codec.decode(latent, [native_tokens] * (batch_size * views)),
                    dim=0,
                ).reshape_as(teacher)
            merger_metrics.update(teacher, reconstructed)

            template_key = (record["task"], record["outcome"], batch_size, views)
            if template_key not in template_cache:
                template_cache[template_key] = _build_template(
                    policy,
                    batch_size=batch_size,
                    num_views=views,
                    image_size=image_size,
                    task=record["task"],
                    outcome=record["outcome"],
                    expected_grid=expected_grid,
                )
            template = template_cache[template_key]
            teacher_text, teacher_queries, teacher_action = _policy_signature(
                policy, template, teacher
            )
            reconstructed_text, reconstructed_queries, reconstructed_action = _policy_signature(
                policy, template, reconstructed
            )
            text_hidden_metrics.update(teacher_text, reconstructed_text)
            action_query_metrics.update(teacher_queries, reconstructed_queries)
            teacher_numpy = teacher_action.cpu().numpy()
            reconstructed_numpy = reconstructed_action.cpu().numpy()
            teacher_actions.append(teacher_numpy)
            reconstructed_actions.append(reconstructed_numpy)
            task_teacher_actions[record["task"]].append(teacher_numpy)
            task_reconstructed_actions[record["task"]].append(reconstructed_numpy)
            del teacher_text, reconstructed_text, teacher_queries, reconstructed_queries
            del teacher_action, reconstructed_action, latent, reconstructed, teacher
        evaluated_episode_paths.add(relative_path)
        print(
            f"[{record_number}/{len(selected_by_record)}] {record['task']} "
            f"episode={record['episode_index']} frames={len(frame_indices)}",
            flush=True,
        )

    teacher_array = np.concatenate(teacher_actions, axis=0)
    reconstructed_array = np.concatenate(reconstructed_actions, axis=0)
    action_metrics = _action_metrics(teacher_array, reconstructed_array)
    physical_metrics = _physical_action_metrics(
        teacher_array, reconstructed_array, args.action_statistics
    )
    per_task = {
        task: _action_metrics(
            np.concatenate(task_teacher_actions[task], axis=0),
            np.concatenate(task_reconstructed_actions[task], axis=0),
        )
        for task in sorted(task_teacher_actions)
    }
    codec_config = codec_payload["codec_config"]
    report = {
        "version": 1,
        "protocol": "paired_teacher_vs_svae_posterior_mean_reconstruction",
        "evaluation": {
            "cache": str(args.cache),
            "cache_spec_sha256": sha256_file(args.cache / "cache_spec.json"),
            "split": args.split,
            "outcome": args.outcome,
            "frames_per_episode": args.frames_per_episode,
            "frames": int(teacher_array.shape[0]),
            "episodes": len(evaluated_episode_paths),
            "tasks": sorted(task_teacher_actions),
            "action_scalar_pairs": int(teacher_array.size),
            "samples": [
                {
                    "cache_record": relative_path,
                    "task": record_by_path[relative_path]["task"],
                    "episode_index": int(record_by_path[relative_path]["episode_index"]),
                    "frame_indices": sorted(map(int, frame_indices)),
                }
                for relative_path, frame_indices in sorted(selected_by_record.items())
            ],
            "seed": args.seed,
            "no_new_feature_cache_created": True,
            "elapsed_seconds": time.perf_counter() - started,
        },
        "codec": {
            "checkpoint": str(args.codec_checkpoint),
            "checkpoint_sha256": sha256_file(args.codec_checkpoint),
            "method": codec_config["method"],
            "tokens_per_view": int(codec_config["tokens_per_view"]),
            "token_dim": int(codec_config["token_dim"]),
            "posterior": "mean",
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
            "qwen_merger_features": merger_metrics.report(),
            "qwen_final_non_image_hidden": text_hidden_metrics.report(),
            "qwen_action_token_hidden": action_query_metrics.report(),
            "normalized_actions": action_metrics,
            "physical_actions": physical_metrics,
            "normalized_actions_per_task": per_task,
        },
    }
    atomic_json_dump(report, args.output)
    markdown_path = args.output.with_suffix(".md")
    markdown_path.write_text(_markdown_report(report))
    print(json.dumps(report, indent=2), flush=True)
    print(f"Wrote {args.output} and {markdown_path}", flush=True)


if __name__ == "__main__":
    main()
