"""Node-local preflight for the codec-fidelity experiment.

No apt package is required. Missing Python wheels can be installed into a
shared target directory so every eight-GPU worker sees the same dependencies.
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
            "PyTorch is absent from the shared conda environment. Refusing to install a CUDA build "
            "implicitly; activate /mnt/dataset/wfm-envs/chuyao/envs/fastwam or set PYTHON_BIN."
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
    print("Installing missing wheel-only dependencies:", " ".join(command), flush=True)
    subprocess.run(command, check=True)
    sys.path.insert(0, str(target))
    importlib.invalidate_caches()


def _representative_video(data_root: Path) -> Path:
    dataset_dir = data_root / "robotwin_success"
    with open(dataset_dir / "meta/info.json", "r") as handle:
        info = json.load(handle)
    episode_index = 0
    fields = {
        "episode_index": episode_index,
        "episode_chunk": episode_index // int(info["chunks_size"]),
        "video_key": "observation.images.cam_high",
    }
    return dataset_dir / str(info["video_path"]).format(**fields)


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
    parser.add_argument(
        "--deps-dir",
        type=Path,
        default=Path("/mnt/dataset/wfm-chuyao/TokenWorld/.codec_fidelity_deps"),
    )
    parser.add_argument("--install-missing", action="store_true")
    parser.add_argument("--required-gpus", type=int, default=1)
    parser.add_argument("--skip-video-check", action="store_true")
    args = parser.parse_args()

    if args.deps_dir.is_dir():
        sys.path.insert(0, str(args.deps_dir))
    missing = _missing_modules()
    if missing and args.install_missing:
        _install_missing(missing, args.deps_dir)
        missing = _missing_modules()
    if missing:
        raise RuntimeError(
            f"Missing Python modules: {missing}. Re-run with --install-missing; no apt-get is needed."
        )

    import av
    import numpy
    import torch
    import transformers
    from PIL import Image

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not visible in this node/container")
    device_count = torch.cuda.device_count()
    if device_count < args.required_gpus:
        raise RuntimeError(f"Requested {args.required_gpus} GPUs but PyTorch sees {device_count}")
    if not (args.model / "config.json").is_file():
        raise FileNotFoundError(f"Qwen checkpoint is incomplete: {args.model}")
    manifest = args.data_root / "tokenworld_episode_split.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Episode split manifest is missing: {manifest}")

    video_path = None
    if not args.skip_video_check:
        video_path = _representative_video(args.data_root)
        if not video_path.is_file():
            raise FileNotFoundError(f"Representative RoboTwin video is missing: {video_path}")
        with av.open(str(video_path)) as container:
            frame = next(container.decode(video=0))
            image = frame.to_image()
        if not isinstance(image, Image.Image):
            raise TypeError(f"PyAV returned an unexpected image type: {type(image)!r}")

    disk = shutil.disk_usage(args.data_root)
    report = {
        "python": sys.executable,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": numpy.__version__,
        "av": av.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": device_count,
        "gpus": [
            {
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "memory_gib": round(torch.cuda.get_device_properties(index).total_memory / 2**30, 2),
            }
            for index in range(device_count)
        ],
        "distributed_available": torch.distributed.is_available(),
        "nccl_available": torch.distributed.is_nccl_available(),
        "model": str(args.model),
        "manifest": str(manifest),
        "representative_video": str(video_path) if video_path else None,
        "data_filesystem_free_gib": round(disk.free / 2**30, 2),
        "deps_dir": str(args.deps_dir),
        "ld_library_path": os.environ.get("LD_LIBRARY_PATH", ""),
    }
    print(json.dumps(report, indent=2))
    if not report["nccl_available"] and args.required_gpus > 1:
        raise RuntimeError("Multi-GPU codec training requires the NCCL runtime from the shared conda environment")


if __name__ == "__main__":
    main()
