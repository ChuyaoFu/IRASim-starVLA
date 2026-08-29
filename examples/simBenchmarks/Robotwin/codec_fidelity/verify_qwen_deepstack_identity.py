"""Verify cached final+DeepStack injection against vanilla RGB Qwen."""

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
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[3]
for _path in (_ROOT, _HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from common import (  # noqa: E402
    atomic_json_dump,
    distributed_info,
    evenly_spaced_indices,
    resolve_video_paths,
    sha256_file,
)
from deepstack_common import load_deepstack_cache_index  # noqa: E402
from deepstack_qwen_utils import (  # noqa: E402
    build_qwen_template,
    fresh_qwen_feature_bundle,
    injected_qwen_signature,
    raw_qwen_signature,
    robot_prompt,
)
from extract_qwen_deepstack_teacher_cache import _decode_selected_frames  # noqa: E402


def _selected(index: dict, frames_per_episode: int, max_frames: int, seed: int):
    selected = []
    for record in index["records"]:
        if record["split"] != "val":
            continue
        positions = evenly_spaced_indices(int(record["num_frames"]), frames_per_episode)
        selected.extend((record, position) for position in positions)
    random.Random(seed).shuffle(selected)
    return selected[:max_frames] if max_frames > 0 else selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("/mnt/dataset/wfm-chuyao/TokenWorld/models/Qwen3-VL-4B-Instruct"),
    )
    parser.add_argument("--frames-per-episode", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--seed", type=int, default=3047)
    parser.add_argument("--min-exact-hidden-cosine", type=float, default=0.999999)
    parser.add_argument("--min-exact-logits-cosine", type=float, default=0.999999)
    parser.add_argument("--max-exact-logits-kl", type=float, default=1.0e-7)
    parser.add_argument("--min-cache-hidden-cosine", type=float, default=0.999)
    parser.add_argument("--min-cache-logits-cosine", type=float, default=0.999)
    parser.add_argument("--max-cache-logits-kl", type=float, default=1.0e-3)
    parser.add_argument("--min-cache-top1-agreement", type=float, default=0.99)
    args = parser.parse_args()

    rank, world_size, local_rank = distributed_info()
    if not torch.cuda.is_available():
        raise RuntimeError("Qwen DeepStack identity verification requires CUDA")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world_size > 1:
        dist.init_process_group(backend="nccl")

    args.cache = args.cache.resolve()
    args.output = args.output.resolve()
    index = load_deepstack_cache_index(args.cache)
    with open(args.cache / "cache_spec.json", "r") as handle:
        cache_spec = json.load(handle)
    model_config_path = args.model / "config.json"
    if sha256_file(model_config_path) != cache_spec["model_config_sha256"]:
        raise ValueError("Identity model does not match the cached Qwen teacher")

    all_selected = _selected(index, args.frames_per_episode, args.max_frames, args.seed)
    assigned = all_selected[rank::world_size]
    grouped = defaultdict(list)
    records = {}
    for record, position in assigned:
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
    image_size = tuple(map(int, cache_spec["image_size"]))
    expected_grid = list(map(int, cache_spec["image_grid_thw"]))
    # Exact/current-batch and offline-cache signatures each use:
    # hidden SSE/energy/cos sum/count, logits cos sum/count, KL sum/count,
    # top1 matches/examples.  Four per-tap cache-consistency blocks then use
    # feature SSE/energy/cos sum/count.
    metrics = torch.zeros(36, dtype=torch.float64, device=device)
    started = time.perf_counter()

    def update_signature(offset, reference_hidden, reference_logits, candidate_hidden, candidate_logits):
        hidden_error = candidate_hidden.double() - reference_hidden.double()
        metrics[offset + 0] += hidden_error.square().sum()
        metrics[offset + 1] += reference_hidden.double().square().sum()
        hidden_cosine = F.cosine_similarity(candidate_hidden, reference_hidden, dim=-1)
        metrics[offset + 2] += hidden_cosine.double().sum()
        metrics[offset + 3] += hidden_cosine.numel()
        logits_cosine = F.cosine_similarity(candidate_logits, reference_logits, dim=-1)
        metrics[offset + 4] += logits_cosine.double().sum()
        metrics[offset + 5] += logits_cosine.numel()
        kl = F.kl_div(
            F.log_softmax(candidate_logits, dim=-1),
            F.softmax(reference_logits, dim=-1),
            reduction="batchmean",
        )
        metrics[offset + 6] += kl.double()
        metrics[offset + 7] += 1
        metrics[offset + 8] += candidate_logits.argmax(-1).eq(reference_logits.argmax(-1)).sum()
        metrics[offset + 9] += reference_logits.shape[0]

    for relative_path, positions in grouped.items():
        record = records[relative_path]
        payload = torch.load(args.cache / relative_path, map_location="cpu", weights_only=True)
        metadata_path = args.cache / record["metadata_path"]
        with open(metadata_path, "r") as handle:
            metadata = json.load(handle)
        ordered_positions = sorted(positions)
        original_indices = [int(metadata["frame_indices"][position]) for position in ordered_positions]
        frames = _decode_selected_frames(
            resolve_video_paths(Path(cache_spec["data_root"]), record),
            original_indices,
            image_size,
        )
        for frame_images, cached_position in zip(frames, ordered_positions):
            template = build_qwen_template(
                processor,
                frame_images,
                robot_prompt(record["task"], record["outcome"]),
            )
            grids = template["image_grid_thw"].tolist()
            if grids != [expected_grid] * len(frame_images):
                raise ValueError(f"Identity template grid mismatch: {grids}")
            bundle = payload["features"][cached_position].to(device)
            raw_hidden, raw_logits = raw_qwen_signature(model, template, device)
            fresh_bundle = fresh_qwen_feature_bundle(model, template, device)
            exact_hidden, exact_logits = injected_qwen_signature(
                model,
                template,
                fresh_bundle,
                device,
            )
            cached_hidden, cached_logits = injected_qwen_signature(
                model,
                template,
                bundle,
                device,
            )
            update_signature(0, raw_hidden, raw_logits, exact_hidden, exact_logits)
            update_signature(10, raw_hidden, raw_logits, cached_hidden, cached_logits)
            for tap_index in range(4):
                fresh = fresh_bundle[:, tap_index].double()
                cached = bundle[:, tap_index].double()
                base = 20 + 4 * tap_index
                metrics[base + 0] += (cached - fresh).square().sum()
                metrics[base + 1] += fresh.square().sum()
                cosine = F.cosine_similarity(cached, fresh, dim=-1)
                metrics[base + 2] += cosine.sum()
                metrics[base + 3] += cosine.numel()

    if dist.is_initialized():
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
    failed = torch.zeros(1, dtype=torch.int32, device=device)
    if rank == 0:
        values = metrics.cpu()
        def signature_report(offset):
            return {
                "qwen_text_hidden_nmse": float(values[offset + 0] / values[offset + 1].clamp_min(1.0e-12)),
                "qwen_text_hidden_cosine": float(values[offset + 2] / values[offset + 3].clamp_min(1.0)),
                "qwen_final_logits_cosine": float(values[offset + 4] / values[offset + 5].clamp_min(1.0)),
                "qwen_final_logits_kl": float(values[offset + 6] / values[offset + 7].clamp_min(1.0)),
                "qwen_final_top1_agreement": float(values[offset + 8] / values[offset + 9].clamp_min(1.0)),
            }

        exact = signature_report(0)
        cached = signature_report(10)
        cache_feature_consistency = {}
        for tap_index, tap_name in enumerate(cache_spec["tap_names"]):
            base = 20 + 4 * tap_index
            cache_feature_consistency[tap_name] = {
                "feature_nmse": float(values[base + 0] / values[base + 1].clamp_min(1.0e-12)),
                "feature_cosine": float(values[base + 2] / values[base + 3].clamp_min(1.0)),
            }
        report = {
            "version": 2,
            "comparison": "vanilla_rgb_vs_exact_and_cached_full_deepstack_injection",
            "cache": str(args.cache),
            "model": str(args.model),
            "evaluated_examples": int(values[9]),
            "exact_current_batch_injection": exact,
            "offline_cache_injection": cached,
            "offline_cache_feature_consistency": cache_feature_consistency,
            "world_size": world_size,
            "elapsed_seconds": time.perf_counter() - started,
            "thresholds": {
                "min_exact_hidden_cosine": args.min_exact_hidden_cosine,
                "min_exact_logits_cosine": args.min_exact_logits_cosine,
                "max_exact_logits_kl": args.max_exact_logits_kl,
                "min_cache_hidden_cosine": args.min_cache_hidden_cosine,
                "min_cache_logits_cosine": args.min_cache_logits_cosine,
                "max_cache_logits_kl": args.max_cache_logits_kl,
                "min_cache_top1_agreement": args.min_cache_top1_agreement,
            },
        }
        passed = (
            exact["qwen_text_hidden_cosine"] >= args.min_exact_hidden_cosine
            and exact["qwen_final_logits_cosine"] >= args.min_exact_logits_cosine
            and exact["qwen_final_logits_kl"] <= args.max_exact_logits_kl
            and exact["qwen_final_top1_agreement"] == 1.0
            and cached["qwen_text_hidden_cosine"] >= args.min_cache_hidden_cosine
            and cached["qwen_final_logits_cosine"] >= args.min_cache_logits_cosine
            and cached["qwen_final_logits_kl"] <= args.max_cache_logits_kl
            and cached["qwen_final_top1_agreement"] >= args.min_cache_top1_agreement
        )
        report["passed"] = passed
        atomic_json_dump(report, args.output)
        print(json.dumps(report, indent=2), flush=True)
        failed[0] = 0 if passed else 1
    if dist.is_initialized():
        dist.broadcast(failed, src=0)
        dist.destroy_process_group()
    if int(failed.item()):
        raise RuntimeError("Full Qwen DeepStack identity parity failed; refusing codec training")


if __name__ == "__main__":
    main()
