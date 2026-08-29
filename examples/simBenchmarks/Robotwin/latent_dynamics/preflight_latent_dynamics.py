"""Node-local preflight for the eight-GPU latent-dynamics study.

The study has no apt dependency.  Optional missing Python packages are
installed as wheels into a shared target directory visible to every node.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


REQUIRED = {
    "torch": None,
    "transformers": "transformers==4.57.0",
    "numpy": "numpy",
    "pandas": "pandas",
    "pyarrow": "pyarrow",
    "PIL": "Pillow",
    "av": "av==12.3.0",
}


def _missing_modules() -> list[str]:
    missing = []
    for module in REQUIRED:
        try:
            importlib.import_module(module)
        except Exception:
            missing.append(module)
    return missing


def _install_missing(missing: list[str], target: Path) -> None:
    if "torch" in missing:
        raise RuntimeError(
            "PyTorch is absent. Activate the shared fastwam environment; the preflight "
            "will not guess and install a CUDA build."
        )
    packages = [REQUIRED[module] for module in missing if REQUIRED[module]]
    if not packages:
        return
    target.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--upgrade",
        "--only-binary=:all:",
        "--target",
        str(target),
        *packages,
    ]
    print("Installing shared wheel-only dependencies:", " ".join(command), flush=True)
    subprocess.run(command, check=True)
    sys.path.insert(0, str(target))
    importlib.invalidate_caches()


def _load_checkpoint_metadata(path: Path) -> dict:
    import torch

    if not path.is_file():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    config = payload.get("codec_config", {})
    return {
        "path": str(path.resolve()),
        "method": config.get("method"),
        "token_dim": config.get("token_dim"),
        "depth": config.get("depth"),
        "epoch": payload.get("epoch"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--e1-checkpoint", type=Path, required=True)
    parser.add_argument("--e2-checkpoint", type=Path, required=True)
    parser.add_argument("--cache-parent", type=Path, required=True)
    parser.add_argument("--deps-dir", type=Path, required=True)
    parser.add_argument("--required-gpus", type=int, default=8)
    parser.add_argument("--minimum-free-gib", type=float, default=35.0)
    parser.add_argument("--install-missing", action="store_true")
    args = parser.parse_args()

    if args.deps_dir.is_dir():
        sys.path.insert(0, str(args.deps_dir))
    missing = _missing_modules()
    if missing and args.install_missing:
        _install_missing(missing, args.deps_dir)
        missing = _missing_modules()
    if missing:
        raise RuntimeError(
            f"Missing Python modules: {missing}. Re-run with --install-missing; apt-get is not used."
        )

    import av
    import numpy
    import pandas
    import pyarrow
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not visible in this node/container")
    device_count = torch.cuda.device_count()
    if device_count < args.required_gpus:
        raise RuntimeError(f"Requested {args.required_gpus} GPUs but PyTorch sees {device_count}")
    if args.required_gpus > 1 and not torch.distributed.is_nccl_available():
        raise RuntimeError("The shared Python environment does not expose NCCL")
    if not (args.model / "config.json").is_file():
        raise FileNotFoundError(f"Qwen checkpoint is incomplete: {args.model}")
    manifest = args.data_root / "tokenworld_episode_split.json"
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    teacher_spec_path = args.teacher_cache / "cache_spec.json"
    teacher_index_path = args.teacher_cache / "index.json"
    if not teacher_spec_path.is_file() or not teacher_index_path.is_file():
        raise FileNotFoundError(f"Full DeepStack teacher cache is incomplete: {args.teacher_cache}")
    with open(teacher_spec_path, "r") as handle:
        teacher_spec = json.load(handle)
    with open(teacher_index_path, "r") as handle:
        teacher_index = json.load(handle)
    if list(teacher_spec.get("image_size", [])) != [288, 384]:
        raise ValueError(f"Expected 384x288 teacher inputs, got {teacher_spec.get('image_size')}")
    validation_records = [row for row in teacher_index["records"] if row["split"] == "val"]
    if len(validation_records) != 40:
        raise ValueError(f"Expected the fixed 40-episode validation split, got {len(validation_records)}")
    e1 = _load_checkpoint_metadata(args.e1_checkpoint)
    e2 = _load_checkpoint_metadata(args.e2_checkpoint)
    if e1["method"] != "e1_multi_latent_oracle":
        raise ValueError(f"Wrong E1 checkpoint: {e1}")
    if e2["method"] != "e2_final_single_latent":
        raise ValueError(f"Wrong E2 checkpoint: {e2}")
    if e1["token_dim"] != 96 or e2["token_dim"] != 96:
        raise ValueError(f"This study expects 96-D compressed tokens: E1={e1}, E2={e2}")

    args.cache_parent.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(args.cache_parent)
    free_gib = disk.free / 2**30
    if free_gib < args.minimum_free_gib:
        raise RuntimeError(
            f"Only {free_gib:.2f} GiB free at {args.cache_parent}; "
            f"at least {args.minimum_free_gib:.2f} GiB is required"
        )
    report = {
        "python": sys.executable,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "pyarrow": pyarrow.__version__,
        "av": av.__version__,
        "cuda_device_count": device_count,
        "gpus": [
            {
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "memory_gib": round(torch.cuda.get_device_properties(index).total_memory / 2**30, 2),
            }
            for index in range(device_count)
        ],
        "nccl_available": torch.distributed.is_nccl_available(),
        "model": str(args.model.resolve()),
        "manifest": str(manifest.resolve()),
        "teacher_cache": str(args.teacher_cache.resolve()),
        "validation_episodes": len(validation_records),
        "e1_checkpoint": e1,
        "e2_checkpoint": e2,
        "cache_filesystem_free_gib": round(free_gib, 2),
        "deps_dir": str(args.deps_dir.resolve()),
        "ld_library_path": os.environ.get("LD_LIBRARY_PATH", ""),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
