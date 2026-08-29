"""Single-GPU smoke test for StarVLA's shared vision-token codecs.

The probe reads one successful and one failed LeRobot episode, extracts frozen
Qwen3-VL merger features from the three RoboTwin cameras, and overfits each
codec for a few steps.  It is intentionally not a policy-training entrypoint:
the goal is to validate the real feature shape, compression contract, gradient
isolation, loss plumbing, runtime and memory before launching a full run.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

# Make direct ``python examples/.../probe.py`` execution independent of an
# editable StarVLA installation.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from starVLA.model.modules.shared_vision_token_codec import (
    PSVAESharedVisionTokenCodec,
    SharedVisionTokenCodec,
)


VIDEO_KEYS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)


def _video_paths(dataset_dir: Path, episode_index: int) -> list[Path]:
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
        raise FileNotFoundError(f"Episode {episode_index} is missing videos: {missing}")
    return paths


def _first_rgb_frame(path: Path, image_size: tuple[int, int]) -> Image.Image:
    with av.open(str(path)) as container:
        frame = next(container.decode(video=0))
    image_height, image_width = image_size
    return frame.to_image().convert("RGB").resize(
        (image_width, image_height), Image.Resampling.BILINEAR
    )


def _load_examples(
    data_root: Path,
    episode_index: int,
    image_size: tuple[int, int],
) -> list[list[Image.Image]]:
    examples = []
    for dataset_name in ("robotwin_success", "robotwin_fail"):
        paths = _video_paths(data_root / dataset_name, episode_index)
        examples.append([_first_rgb_frame(path, image_size) for path in paths])
    return examples


def _build_inputs(processor, examples: list[list[Image.Image]]) -> dict[str, torch.Tensor]:
    messages = []
    outcomes = ("success", "failure")
    for images, outcome in zip(examples, outcomes):
        content = [{"type": "image", "image": image} for image in images]
        content.append(
            {
                "type": "text",
                "text": f"Perform the manipulation task. Trajectory outcome: {outcome}.",
            }
        )
        messages.append([{"role": "user", "content": content}])
    return processor.apply_chat_template(
        messages,
        tokenize=True,
        padding=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )


def _split_image_features(output, native_counts: list[int]) -> list[torch.Tensor]:
    if isinstance(output, tuple) and len(output) == 2 and isinstance(output[0], (tuple, list)):
        return list(output[0])
    if hasattr(output, "pooler_output"):
        output = output.pooler_output
    if isinstance(output, (tuple, list)):
        if len(output) == len(native_counts) and all(torch.is_tensor(item) for item in output):
            return list(output)
        output = output[0]
    if not torch.is_tensor(output):
        raise TypeError(f"Unsupported get_image_features output: {type(output)!r}")
    if int(output.shape[0]) != sum(native_counts):
        raise ValueError(f"Expected {sum(native_counts)} merged tokens, got {output.shape[0]}")
    return list(torch.split(output, native_counts, dim=0))


def _pixel_targets(
    examples: list[list[Image.Image]],
    size: tuple[int, int],
) -> torch.Tensor:
    target_height, target_width = size
    arrays = []
    for sample in examples:
        for image in sample:
            resized = image.resize((target_width, target_height), Image.Resampling.BILINEAR)
            array = np.asarray(resized, dtype=np.float32) / 255.0
            arrays.append(torch.from_numpy(array.copy()).permute(2, 0, 1))
    return torch.stack(arrays)


def _semantic_loss(decoded: list[torch.Tensor], teachers: list[torch.Tensor]) -> tuple[torch.Tensor, dict]:
    reconstruction = torch.cat([item.float() for item in decoded], dim=0)
    target = torch.cat([item.float() for item in teachers], dim=0)
    mse = F.mse_loss(reconstruction, target)
    cosine = 1.0 - F.cosine_similarity(reconstruction, target, dim=-1).mean()
    return mse + cosine, {"semantic_mse": float(mse.detach()), "semantic_cosine": float(cosine.detach())}


def _measure_eval(codec, teachers, pixels=None) -> tuple[float, dict, tuple[int, ...]]:
    codec.eval()
    with torch.no_grad():
        if isinstance(codec, PSVAESharedVisionTokenCodec):
            tokens, _, losses = codec.forward_with_auxiliary_losses(teachers, pixel_targets=pixels)
            total = losses["vision_codec_loss"]
            details = {key: float(value.detach()) for key, value in losses.items()}
        else:
            tokens, decoded = codec(teachers)
            total, details = _semantic_loss(decoded, teachers)
    return float(total), details, tuple(tokens.shape)


def _fit_codec(name: str, codec, teachers, pixels, steps: int, learning_rate: float) -> dict:
    device = teachers[0].device
    codec = codec.to(device=device, dtype=torch.float32)
    pixels = pixels.to(device=device, dtype=torch.float32) if pixels is not None else None
    optimizer = torch.optim.AdamW(codec.parameters(), lr=learning_rate, weight_decay=0.0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    initial, initial_details, token_shape = _measure_eval(codec, teachers, pixels)
    start = time.perf_counter()
    for _ in range(steps):
        codec.train()
        optimizer.zero_grad(set_to_none=True)
        if isinstance(codec, PSVAESharedVisionTokenCodec):
            _, _, losses = codec.forward_with_auxiliary_losses(teachers, pixel_targets=pixels)
            loss = losses["vision_codec_loss"]
        else:
            _, decoded = codec(teachers)
            loss, _ = _semantic_loss(decoded, teachers)
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    final, final_details, _ = _measure_eval(codec, teachers, pixels)
    result = {
        "name": name,
        "parameters": sum(parameter.numel() for parameter in codec.parameters()),
        "shared_token_shape": token_shape,
        "initial_loss": initial,
        "final_loss": final,
        "loss_ratio": final / initial,
        "initial_details": initial_details,
        "final_details": final_details,
        "steps": steps,
        "seconds_per_step": elapsed / max(steps, 1),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }
    del optimizer, codec
    torch.cuda.empty_cache()
    return result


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
    parser.add_argument("--episode-index", type=int, default=350)
    parser.add_argument("--image-height", type=int, default=288)
    parser.add_argument("--image-width", type=int, default=384)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("This probe requires CUDA")
    torch.manual_seed(3047)
    device = torch.device(args.device)

    image_size = (args.image_height, args.image_width)
    examples = _load_examples(args.data_root, args.episode_index, image_size)
    processor = AutoProcessor.from_pretrained(args.model)
    inputs = _build_inputs(processor, examples)

    torch.cuda.reset_peak_memory_stats()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device).eval()
    visual = model.model.visual
    visual.requires_grad_(False)
    frozen_parameters = sum(parameter.numel() for parameter in visual.parameters() if not parameter.requires_grad)
    trainable_parameters = sum(parameter.numel() for parameter in visual.parameters() if parameter.requires_grad)
    model_allocated_gib = torch.cuda.memory_allocated() / 2**30

    pixel_values = inputs["pixel_values"].to(device=device, dtype=torch.bfloat16)
    image_grid_thw = inputs["image_grid_thw"].to(device=device)
    merge = int(model.config.vision_config.spatial_merge_size)
    native_counts = [int(grid.prod().item()) // merge**2 for grid in image_grid_thw]
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.get_image_features(pixel_values, image_grid_thw)
    torch.cuda.synchronize(device)
    feature_seconds = time.perf_counter() - start
    features = [item.detach().float() for item in _split_image_features(output, native_counts)]
    feature_peak_gib = torch.cuda.max_memory_allocated() / 2**30
    input_dim = int(features[0].shape[-1])
    native_shape = tuple(features[0].shape)
    feature_grad_fns = [item.grad_fn is not None for item in features]

    del output, pixel_values, image_grid_thw, inputs, model, visual
    torch.cuda.empty_cache()
    features = [item.to(device) for item in features]
    pixels = _pixel_targets(examples, (96, 128))

    legacy = SharedVisionTokenCodec(input_dim=input_dim, token_dim=256, tokens_per_view=16)
    ps_vae = PSVAESharedVisionTokenCodec(
        input_dim=input_dim,
        token_dim=96,
        tokens_per_view=16,
        native_tokens_per_view=native_shape[0],
        model_dim=384,
        depth=3,
        num_heads=8,
        variational=True,
        sample_posterior=True,
        pixel_decoder=True,
        pixel_output_size=(96, 128),
        pixel_decoder_channels=128,
        semantic_mse_weight=1.0,
        semantic_cosine_weight=1.0,
        kl_weight=1.0e-6,
        pixel_weight=0.1,
    )
    results = [
        _fit_codec("legacy_mlp", legacy, features, None, args.steps, args.learning_rate),
        _fit_codec("ps_vae", ps_vae, features, pixels, args.steps, args.learning_rate),
    ]

    native_scalars = native_shape[0] * native_shape[1]
    report = {
        "model": str(args.model),
        "episode_index": args.episode_index,
        "examples": 2,
        "views_per_example": len(VIDEO_KEYS),
        "native_feature_shape_per_view": native_shape,
        "native_scalars_per_view": native_scalars,
        "vision_encoder_frozen_parameters": frozen_parameters,
        "vision_encoder_trainable_parameters": trainable_parameters,
        "cached_features_have_grad_fn": feature_grad_fns,
        "model_allocated_gib": model_allocated_gib,
        "feature_extraction_peak_allocated_gib": feature_peak_gib,
        "feature_extraction_seconds": feature_seconds,
        "codecs": results,
    }
    for result in report["codecs"]:
        token_shape = result["shared_token_shape"]
        compressed_scalars = token_shape[-2] * token_shape[-1]
        result["scalars_per_view"] = compressed_scalars
        result["compression_ratio"] = native_scalars / compressed_scalars
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
