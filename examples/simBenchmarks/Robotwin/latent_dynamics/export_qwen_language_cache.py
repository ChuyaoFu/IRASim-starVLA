"""Cache native Qwen token IDs and frozen token embeddings for task language."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[3]
for _path in (_ROOT, _HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from irasim_vlm_dynamics_common import (  # noqa: E402
    QWEN_LANGUAGE_CACHE_VERSION,
    atomic_torch_save,
    sha256_file,
)


def _task_texts(task_names: list[str], descriptions_path: Path | None) -> list[str]:
    descriptions = {}
    if descriptions_path is not None:
        with open(descriptions_path, "r") as handle:
            descriptions = json.load(handle)
    missing = [name for name in task_names if descriptions and name not in descriptions]
    if missing:
        raise ValueError(f"Task-description file is missing: {missing[:5]}")
    return [str(descriptions.get(name, name.replace("_", " "))) for name in task_names]


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("/mnt/dataset/wfm-chuyao/TokenWorld/models/Qwen3-VL-4B-Instruct"),
    )
    parser.add_argument("--sequence-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task-descriptions", type=Path, default=None)
    parser.add_argument("--max-length", type=int, default=64)
    args = parser.parse_args()
    if args.max_length < 1:
        raise ValueError("--max-length must be positive")
    with open(args.sequence_cache / "cache_spec.json", "r") as handle:
        cache_spec = json.load(handle)
    task_names = list(cache_spec["task_names"])
    task_texts = _task_texts(task_names, args.task_descriptions)

    processor = AutoProcessor.from_pretrained(args.model)
    tokenizer = processor.tokenizer
    tokens = tokenizer(
        task_texts,
        padding=True,
        truncation=True,
        max_length=args.max_length,
        return_tensors="pt",
        add_special_tokens=True,
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).eval()
    embedding = model.get_input_embeddings()
    token_features = embedding(tokens["input_ids"]).detach().to(
        device="cpu", dtype=torch.bfloat16
    )
    payload = {
        "version": QWEN_LANGUAGE_CACHE_VERSION,
        "model": str(args.model.resolve()),
        "model_config_sha256": sha256_file(args.model / "config.json"),
        "tokenizer_class": type(tokenizer).__name__,
        "task_names": task_names,
        "task_texts": task_texts,
        "input_ids": tokens["input_ids"].cpu(),
        "attention_mask": tokens["attention_mask"].bool().cpu(),
        "token_features": token_features,
        "feature_dim": int(token_features.shape[-1]),
        "feature_contract": "frozen_qwen_native_input_token_embeddings",
    }
    atomic_torch_save(payload, args.output.resolve())
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "tasks": len(task_names),
                "tokens": int(token_features.shape[1]),
                "feature_dim": int(token_features.shape[-1]),
                "tokenizer": type(tokenizer).__name__,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
