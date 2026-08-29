#!/usr/bin/env python3
"""Fail-fast audit for the cam_high-only RoboTwin QwenOFT training run."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path


REQUIRED_MODULES = {
    "accelerate": "accelerate",
    "albumentations": "albumentations==1.4.18",
    "av": "av",
    "cv2": "opencv-python-headless==4.11.0.86",
    "deepspeed": "deepspeed",
    "einops": "einops",
    "numpy": "numpy==1.26.4",
    "numpydantic": "numpydantic==1.6.9",
    "omegaconf": "omegaconf",
    "pandas": "pandas",
    "PIL": "Pillow",
    "pyarrow": "pyarrow",
    "safetensors": "safetensors",
    "scipy": "scipy==1.10.1",
    "torch": "torch",
    "torchvision": "torchvision",
    "transformers": "transformers",
    "wandb": "wandb",
}


def fail(message: str) -> None:
    raise RuntimeError(message)


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--expected-gpus", type=int, default=0)
    parser.add_argument("--expected-train-per-task", type=int, default=45)
    parser.add_argument("--expected-val-per-task", type=int, default=5)
    parser.add_argument("--expected-starvla-root", type=Path, required=True)
    args = parser.parse_args()

    missing = []
    versions = {}
    for module_name, package_name in REQUIRED_MODULES.items():
        try:
            module = importlib.import_module(module_name)
            versions[module_name] = getattr(module, "__version__", "installed")
        except Exception as exc:  # report broken binary imports as missing too
            missing.append((module_name, package_name, f"{type(exc).__name__}: {exc}"))
    if missing:
        details = "\n".join(f"  {m} ({p}): {e}" for m, p, e in missing)
        packages = {package for _, package, _ in missing}
        # Albumentations' unconstrained OpenCV dependency can otherwise pull
        # NumPy 2.x and break the existing scikit-image/pandas wheels.
        if any(module in {"albumentations", "cv2", "numpy", "scipy"} for module, _, _ in missing):
            packages.update(
                {
                    "albumentations==1.4.18",
                    "numpy==1.26.4",
                    "opencv-python-headless==4.11.0.86",
                    "scipy==1.10.1",
                }
            )
        packages_text = " ".join(sorted(packages))
        fail(
            f"Missing or broken Python dependencies:\n{details}\n"
            f"Install into this exact environment with:\n"
            f"  {sys.executable} -m pip install {packages_text}"
        )

    import torch
    from omegaconf import OmegaConf
    from transformers import AutoProcessor

    # Catch repository-level imports that a flat package list can miss before
    # eight distributed workers all fail with the same traceback.
    try:
        starvla_module = importlib.import_module("starVLA")
        importlib.import_module("starVLA.dataloader.lerobot_datasets")
        framework_loader = importlib.import_module("starVLA.model.framework.base_framework")
        if not framework_loader._import_requested_framework("QwenOFT"):
            fail("Target-scoped framework loader did not register QwenOFT")
    except Exception as exc:
        fail(
            "StarVLA QwenOFT/dataloader import failed: "
            f"{type(exc).__name__}: {exc}. Install the missing package from "
            f"{Path.cwd() / 'requirements.txt'} into {sys.executable}."
        )

    expected_starvla_root = args.expected_starvla_root.resolve()
    imported_starvla_root = Path(starvla_module.__file__).resolve().parents[1]
    if imported_starvla_root != expected_starvla_root:
        fail(
            "Imported StarVLA from the wrong codebase: "
            f"expected {expected_starvla_root}, got {imported_starvla_root}"
        )

    cfg_path = args.config.resolve()
    if not cfg_path.is_file():
        fail(f"Config does not exist: {cfg_path}")
    cfg = OmegaConf.load(cfg_path)

    if cfg.framework.name != "QwenOFT":
        fail(f"Expected framework.name=QwenOFT, got {cfg.framework.name!r}")
    if str(cfg.framework.qwenvl.get("attn_implementation", "sdpa")) == "flash_attention_2":
        try:
            importlib.import_module("flash_attn")
        except Exception as exc:
            fail(
                "attn_implementation=flash_attention_2 was requested, but flash-attn "
                f"cannot be imported: {type(exc).__name__}: {exc}"
            )
    shared_cfg = cfg.framework.qwenvl.get("shared_token_space", {}) or {}
    if bool(shared_cfg.get("enabled", False)):
        fail("Teacher run must use native Qwen features; shared_token_space must be disabled")
    expected_mix = "tokenworld_robotwin_success_cam_high"
    if cfg.datasets.vla_data.data_mix != expected_mix:
        fail(f"Expected cam_high success-only data mix, got {cfg.datasets.vla_data.data_mix!r}")
    registry = importlib.import_module("starVLA.dataloader.gr00t_lerobot.registry")
    mixture = list(registry.DATASET_NAMED_MIXTURES.get(expected_mix, []))
    expected_mixture = [("robotwin_success", 1.0, "robotwin50_cam_high")]
    if mixture != expected_mixture:
        fail(f"Unexpected {expected_mix} registry entry: {mixture}")
    data_config = registry.ROBOT_TYPE_CONFIG_MAP["robotwin50_cam_high"]
    selected_video_keys = list(data_config.video_keys)
    if selected_video_keys != ["video.cam_high"]:
        fail(f"cam_high DataConfig selects unexpected views: {selected_video_keys}")
    if list(cfg.datasets.vla_data.obs_image_size) != [288, 384]:
        fail(f"Expected 4:3 [288,384] images, got {list(cfg.datasets.vla_data.obs_image_size)}")
    if int(cfg.framework.action_model.action_dim) != 14:
        fail("RoboTwin action_dim must be 14")
    if int(cfg.framework.action_model.action_horizon) != 50:
        fail("RoboTwin action_horizon must be 50")
    expected_freeze = "qwen_vl_interface.model.model.visual"
    if str(cfg.trainer.freeze_modules) != expected_freeze:
        fail(f"Vision encoder freeze path must be {expected_freeze!r}")
    if cfg.trainer.get("pretrained_checkpoint", None):
        fail("Controlled cam_high training must start from base Qwen, not an action checkpoint")

    model_path = Path(str(cfg.framework.qwenvl.base_vlm))
    if not (model_path / "config.json").is_file():
        fail(f"Local Qwen checkpoint is incomplete: {model_path}")
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    action_ids = processor.tokenizer("🔍", add_special_tokens=False)["input_ids"]
    repeated_ids = processor.tokenizer("🔍" * 50, add_special_tokens=False)["input_ids"]
    if len(action_ids) != 1 or repeated_ids != action_ids * 50:
        fail(f"QwenOFT action marker is not one stable token: one={action_ids}, repeated_len={len(repeated_ids)}")

    data_root = Path(str(cfg.datasets.vla_data.data_root_dir))
    success_root = data_root / "robotwin_success"
    manifest_path = Path(str(cfg.datasets.vla_data.episode_split_manifest))
    if not manifest_path.is_file():
        fail(f"Episode split manifest is missing: {manifest_path}")
    manifest = load_json(manifest_path)
    try:
        success_entry = manifest["datasets"]["robotwin_success"]
    except KeyError as exc:
        fail(f"Manifest has no robotwin_success entry: {exc}")
    if success_entry.get("outcome") != "success":
        fail("robotwin_success manifest entry does not declare outcome=success")

    train_ids: list[int] = []
    val_ids: list[int] = []
    task_summary = {}
    for task_name, split in success_entry["tasks"].items():
        train = [int(x) for x in split["train"]]
        val = [int(x) for x in split["val"]]
        if len(train) != args.expected_train_per_task or len(val) != args.expected_val_per_task:
            fail(
                f"{task_name}: expected {args.expected_train_per_task}/{args.expected_val_per_task} "
                f"train/val episodes, got {len(train)}/{len(val)}"
            )
        if set(train) & set(val):
            fail(f"{task_name}: train/val overlap detected")
        train_ids.extend(train)
        val_ids.extend(val)
        task_summary[task_name] = {"train_episodes": len(train), "val_episodes": len(val)}
    if len(train_ids) != len(set(train_ids)) or len(val_ids) != len(set(val_ids)):
        fail("Duplicate episode ids exist across task splits")
    if set(train_ids) & set(val_ids):
        fail("Global train/validation episode overlap detected")

    info = load_json(success_root / "meta" / "info.json")
    modality_path = success_root / "meta" / "modality.json"
    if not modality_path.is_file():
        fail(
            f"StarVLA modality metadata is missing: {modality_path}. Copy the "
            "benchmark's train_files/modality.json into this dataset meta directory."
        )
    modality = load_json(modality_path)
    expected_selected_view = {
        "cam_high": {"original_key": "observation.images.cam_high"}
    }
    if modality.get("video", {}).get("cam_high") != expected_selected_view["cam_high"]:
        fail(f"modality.json has an invalid cam_high mapping: {modality.get('video', {})}")
    action_shape = info.get("features", {}).get("action", {}).get("shape")
    if action_shape != [14]:
        fail(f"Dataset action feature must have shape [14], got {action_shape}")
    image_features = [key for key, value in info["features"].items() if value.get("dtype") == "video"]
    if len(image_features) != 3:
        fail(f"Expected three RoboTwin camera streams, got {image_features}")
    image_shapes = {key: info["features"][key]["shape"] for key in image_features}
    if any(shape[:2] != [480, 640] for shape in image_shapes.values()):
        fail(f"Unexpected source image shapes: {image_shapes}")

    episode_meta = {int(item["episode_index"]): item for item in load_jsonl(success_root / "meta" / "episodes.jsonl")}
    selected_ids = train_ids + val_ids
    absent_metadata = sorted(set(selected_ids) - set(episode_meta))
    if absent_metadata:
        fail(f"Selected episodes absent from episodes.jsonl: {absent_metadata[:10]}")
    chunk_size = int(info["chunks_size"])
    missing_files = []
    for episode_id in selected_ids:
        chunk = episode_id // chunk_size
        parquet = success_root / info["data_path"].format(episode_chunk=chunk, episode_index=episode_id)
        if not parquet.is_file():
            missing_files.append(str(parquet))
        for video_key in image_features:
            video = success_root / info["video_path"].format(
                episode_chunk=chunk, episode_index=episode_id, video_key=video_key
            )
            if not video.is_file():
                missing_files.append(str(video))
    if missing_files:
        fail(f"Selected data is incomplete; first missing files: {missing_files[:8]}")

    train_frames = sum(int(episode_meta[index]["length"]) for index in train_ids)
    val_frames = sum(int(episode_meta[index]["length"]) for index in val_ids)
    detected_gpus = torch.cuda.device_count()
    if args.expected_gpus and detected_gpus < args.expected_gpus:
        fail(f"Requested {args.expected_gpus} GPU processes but only {detected_gpus} CUDA devices are visible")
    if args.expected_gpus and not torch.distributed.is_nccl_available():
        fail("PyTorch was built without NCCL support")

    result = {
        "status": "ok",
        "python": sys.executable,
        "torch": versions["torch"],
        "transformers": versions["transformers"],
        "cuda": torch.version.cuda,
        "visible_gpus": detected_gpus,
        "model": str(model_path),
        "action_token_id": action_ids[0],
        "source_views": image_shapes,
        "selected_video_keys": selected_video_keys,
        "training_resolution_hw": [288, 384],
        "tasks": task_summary,
        "train_episodes": len(train_ids),
        "val_episodes": len(val_ids),
        "train_frames": train_frames,
        "val_frames": val_frames,
        "global_batch": int(cfg.datasets.vla_data.per_device_batch_size)
        * max(args.expected_gpus, detected_gpus, 1)
        * int(cfg.trainer.gradient_accumulation_steps),
        "vision_frozen": True,
        "shared_token_space": False,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
