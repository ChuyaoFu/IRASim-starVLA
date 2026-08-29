"""Shared contracts for the Qwen DeepStack single-latent study."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from common import atomic_json_dump, atomic_torch_save, sha256_file
from starVLA.model.modules.deepstack_vision_token_codec import (
    DEEPSTACK_STUDY_METHODS,
    DEEPSTACK_TAP_NAMES,
    DeepStackSVAEMultiTapCodec,
)


DEEPSTACK_CACHE_VERSION = 2
DEEPSTACK_CHECKPOINT_VERSION = 2


def load_deepstack_cache_index(cache_root: Path) -> dict:
    path = cache_root / "index.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"DeepStack cache index is missing: {path}. "
            "Run extract_qwen_deepstack_teacher_cache.py --finalize-only."
        )
    with open(path, "r") as handle:
        index = json.load(handle)
    if int(index.get("version", -1)) != DEEPSTACK_CACHE_VERSION:
        raise ValueError(f"Unsupported DeepStack cache version: {index.get('version')}")
    return index


def deepstack_records_for_split(cache_root: Path, split: str) -> list[dict]:
    index = load_deepstack_cache_index(cache_root)
    records = [dict(record) for record in index["records"] if record["split"] == split]
    if not records:
        raise ValueError(f"DeepStack cache contains no {split!r} records")
    for record in records:
        record["absolute_path"] = str(cache_root / record["path"])
    return records


def post_merger_grid(cache_spec: dict) -> list[int]:
    time, height, width = map(int, cache_spec["image_grid_thw"])
    native_tokens = int(cache_spec["native_feature_shape"][0])
    pre_merger_tokens = time * height * width
    merge_area = pre_merger_tokens // native_tokens
    merge_size = math.isqrt(merge_area)
    if (
        pre_merger_tokens % native_tokens
        or merge_size**2 != merge_area
        or height % merge_size
        or width % merge_size
    ):
        raise ValueError(
            f"Cannot infer post-merger grid from {cache_spec['image_grid_thw']} "
            f"and native_tokens={native_tokens}"
        )
    grid = [time * (height // merge_size), width // merge_size]
    if math.prod(grid) != native_tokens:
        raise ValueError(f"Inferred grid {grid} does not contain {native_tokens} tokens")
    return grid


def deepstack_codec_config_from_args(args, cache_spec: dict) -> dict:
    native_tokens, input_dim = map(int, cache_spec["native_feature_shape"])
    return {
        "method": args.method,
        "input_dim": input_dim,
        "token_dim": int(args.token_dim),
        "tokens_per_view": native_tokens,
        "grid_size": post_merger_grid(cache_spec),
        "depth": int(args.depth),
        "num_heads": int(args.num_heads),
        "projection_hidden_dim": int(args.projection_hidden_dim),
        "num_taps": len(DEEPSTACK_TAP_NAMES),
        "sample_posterior": True,
        "kl_weight": float(args.kl_weight),
    }


def instantiate_deepstack_codec(config: dict) -> DeepStackSVAEMultiTapCodec:
    if config["method"] not in DEEPSTACK_STUDY_METHODS:
        raise ValueError(f"Unknown method {config['method']!r}")
    return DeepStackSVAEMultiTapCodec(
        method=config["method"],
        input_dim=int(config["input_dim"]),
        token_dim=int(config["token_dim"]),
        tokens_per_view=int(config["tokens_per_view"]),
        grid_size=config["grid_size"],
        depth=int(config["depth"]),
        num_heads=int(config["num_heads"]),
        projection_hidden_dim=int(config["projection_hidden_dim"]),
        num_taps=int(config.get("num_taps", len(DEEPSTACK_TAP_NAMES))),
        sample_posterior=bool(config.get("sample_posterior", True)),
        kl_weight=float(config.get("kl_weight", 1.0e-6)),
    )


def load_deepstack_codec_checkpoint(
    path: Path,
    device: torch.device | str = "cpu",
) -> tuple[DeepStackSVAEMultiTapCodec, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if int(payload.get("version", -1)) != DEEPSTACK_CHECKPOINT_VERSION:
        raise ValueError(f"Unsupported DeepStack checkpoint version in {path}")
    codec = instantiate_deepstack_codec(payload["codec_config"])
    codec.load_state_dict(payload["state_dict"], strict=True)
    return codec.to(device), payload


__all__ = [
    "DEEPSTACK_CACHE_VERSION",
    "DEEPSTACK_CHECKPOINT_VERSION",
    "DEEPSTACK_STUDY_METHODS",
    "DEEPSTACK_TAP_NAMES",
    "atomic_json_dump",
    "atomic_torch_save",
    "deepstack_codec_config_from_args",
    "deepstack_records_for_split",
    "instantiate_deepstack_codec",
    "load_deepstack_cache_index",
    "load_deepstack_codec_checkpoint",
    "post_merger_grid",
    "sha256_file",
]
