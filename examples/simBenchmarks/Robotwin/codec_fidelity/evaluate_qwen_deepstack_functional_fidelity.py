"""Evaluate reconstructed final+DeepStack features through frozen Qwen."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[3]
for _path in (_ROOT, _HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from common import distributed_info, evenly_spaced_indices, sha256_file  # noqa: E402
from deepstack_common import (  # noqa: E402
    atomic_json_dump,
    load_deepstack_cache_index,
    load_deepstack_codec_checkpoint,
)
from deepstack_qwen_utils import (  # noqa: E402
    build_qwen_template,
    injected_qwen_signature,
    robot_prompt,
)


def _selected_frames(
    index: dict,
    split: str,
    frames_per_episode: int,
    max_frames: int,
    seed: int,
):
    selected = []
    for record in index["records"]:
        if record["split"] != split:
            continue
        positions = evenly_spaced_indices(int(record["num_frames"]), frames_per_episode)
        selected.extend((record, position) for position in positions)
    random.Random(seed).shuffle(selected)
    return selected[:max_frames] if max_frames > 0 else selected


def _quantiles(rows: list[dict], key: str) -> dict:
    values = torch.tensor([float(row[key]) for row in rows], dtype=torch.float64)
    return {
        "mean": float(values.mean()),
        "p50": float(torch.quantile(values, 0.50)),
        "p90": float(torch.quantile(values, 0.90)),
        "p95": float(torch.quantile(values, 0.95)),
        "p99": float(torch.quantile(values, 0.99)),
        "max": float(values.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("/mnt/dataset/wfm-chuyao/TokenWorld/models/Qwen3-VL-4B-Instruct"),
    )
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--frames-per-episode", type=int, default=10)
    parser.add_argument("--max-frames", type=int, default=400)
    parser.add_argument("--seed", type=int, default=3047)
    args = parser.parse_args()

    rank, world_size, local_rank = distributed_info()
    if not torch.cuda.is_available():
        raise RuntimeError("Full Qwen DeepStack functional evaluation requires CUDA")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world_size > 1:
        dist.init_process_group(backend="nccl")

    args.cache = args.cache.resolve()
    args.checkpoint = args.checkpoint.resolve()
    args.output = args.output.resolve()
    index = load_deepstack_cache_index(args.cache)
    with open(args.cache / "cache_spec.json", "r") as handle:
        cache_spec = json.load(handle)
    if sha256_file(args.model / "config.json") != cache_spec["model_config_sha256"]:
        raise ValueError("Functional evaluator model does not match the DeepStack cache")
    codec, checkpoint = load_deepstack_codec_checkpoint(args.checkpoint, device=device)
    expected_cache_sha = checkpoint.get("cache_spec_sha256")
    if expected_cache_sha and expected_cache_sha != sha256_file(args.cache / "cache_spec.json"):
        raise ValueError("Codec checkpoint was trained on a different DeepStack cache")
    codec.eval()

    all_selected = _selected_frames(
        index,
        args.split,
        args.frames_per_episode,
        args.max_frames,
        args.seed,
    )
    selected = all_selected[rank::world_size]
    grouped = defaultdict(list)
    records = {}
    for record, position in selected:
        grouped[record["path"]].append(position)
        records[record["path"]] = record

    processor = AutoProcessor.from_pretrained(args.model)
    processor.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    ).to(device).eval()
    height, width = map(int, cache_spec["image_size"])
    dummy_images = [Image.new("RGB", (width, height)) for _ in cache_spec["video_keys"]]
    expected_grid = list(map(int, cache_spec["image_grid_thw"]))
    template_cache = {}
    # hidden SSE/energy/cos sum/count, logits cos sum/count, KL sum/count,
    # top1 matches/examples
    metrics = torch.zeros(10, dtype=torch.float64, device=device)
    local_rows = []
    started = time.perf_counter()

    for relative_path, positions in grouped.items():
        record = records[relative_path]
        payload = torch.load(args.cache / relative_path, map_location="cpu", weights_only=True)
        key = (record["task"], record["outcome"])
        if key not in template_cache:
            template = build_qwen_template(
                processor,
                dummy_images,
                robot_prompt(*key),
            )
            grids = template["image_grid_thw"].tolist()
            if grids != [expected_grid] * len(dummy_images):
                raise ValueError(f"Functional template grid mismatch: {grids}")
            template_cache[key] = template
        template = template_cache[key]

        for position in positions:
            teacher = payload["features"][position].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                latents = codec.encode(teacher)
                reconstructed = codec.decode(latents)
            teacher_hidden, teacher_logits = injected_qwen_signature(
                model,
                template,
                teacher,
                device,
            )
            reconstruction_hidden, reconstruction_logits = injected_qwen_signature(
                model,
                template,
                reconstructed,
                device,
            )
            hidden_error = reconstruction_hidden.double() - teacher_hidden.double()
            hidden_sse = hidden_error.square().sum()
            hidden_energy = teacher_hidden.double().square().sum()
            hidden_nmse = hidden_sse / hidden_energy.clamp_min(1.0e-12)
            hidden_cosine = F.cosine_similarity(
                reconstruction_hidden,
                teacher_hidden,
                dim=-1,
            )
            logits_cosine = F.cosine_similarity(
                reconstruction_logits,
                teacher_logits,
                dim=-1,
            )
            kl = F.kl_div(
                F.log_softmax(reconstruction_logits, dim=-1),
                F.softmax(teacher_logits, dim=-1),
                reduction="batchmean",
            )
            top1 = reconstruction_logits.argmax(-1).eq(teacher_logits.argmax(-1))
            metrics[0] += hidden_sse
            metrics[1] += hidden_energy
            metrics[2] += hidden_cosine.double().sum()
            metrics[3] += hidden_cosine.numel()
            metrics[4] += logits_cosine.double().sum()
            metrics[5] += logits_cosine.numel()
            metrics[6] += kl.double()
            metrics[7] += 1
            metrics[8] += top1.sum()
            metrics[9] += teacher_logits.shape[0]
            local_rows.append(
                {
                    "dataset": record["dataset"],
                    "task": record["task"],
                    "outcome": record["outcome"],
                    "episode_index": int(record["episode_index"]),
                    "cached_frame_position": int(position),
                    "hidden_nmse": float(hidden_nmse),
                    "hidden_cosine": float(hidden_cosine.mean()),
                    "logits_cosine": float(logits_cosine.mean()),
                    "logits_kl": float(kl),
                    "top1_agreement": float(top1.float().mean()),
                }
            )

    if dist.is_initialized():
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
        gathered = [None for _ in range(world_size)] if rank == 0 else None
        dist.gather_object(local_rows, gathered, dst=0)
        rows = [row for part in gathered for row in part] if rank == 0 else []
    else:
        rows = local_rows

    if rank == 0:
        values = metrics.cpu()
        grouped_rows = defaultdict(list)
        for row in rows:
            grouped_rows[f"{row['task']}::{row['outcome']}"].append(row)
        report = {
            "version": 2,
            "method": checkpoint["codec_config"]["method"],
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": sha256_file(args.checkpoint),
            "cache": str(args.cache),
            "split": args.split,
            "requested_examples": len(all_selected),
            "evaluated_examples": int(values[9]),
            "qwen_text_hidden_nmse": float(values[0] / values[1].clamp_min(1.0e-12)),
            "qwen_text_hidden_cosine": float(values[2] / values[3].clamp_min(1.0)),
            "qwen_final_logits_cosine": float(values[4] / values[5].clamp_min(1.0)),
            "qwen_final_logits_kl_teacher_to_reconstruction": float(
                values[6] / values[7].clamp_min(1.0)
            ),
            "qwen_final_top1_agreement": float(values[8] / values[9].clamp_min(1.0)),
            "tail_metrics": {
                key: _quantiles(rows, key)
                for key in ("hidden_nmse", "hidden_cosine", "logits_cosine", "logits_kl")
            },
            "per_task_outcome": {
                group: {
                    "examples": len(group_rows),
                    **{
                        key: sum(float(row[key]) for row in group_rows) / len(group_rows)
                        for key in (
                            "hidden_nmse",
                            "hidden_cosine",
                            "logits_cosine",
                            "logits_kl",
                            "top1_agreement",
                        )
                    },
                }
                for group, group_rows in sorted(grouped_rows.items())
            },
            "world_size": world_size,
            "elapsed_seconds": time.perf_counter() - started,
        }
        atomic_json_dump(report, args.output)
        print(json.dumps(report, indent=2), flush=True)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
