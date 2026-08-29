"""Measure whether reconstructed merger features preserve frozen-Qwen behavior."""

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

from common import (  # noqa: E402
    atomic_json_dump,
    distributed_info,
    evenly_spaced_indices,
    load_codec_checkpoint,
    load_cache_index,
    sha256_file,
)


def _selected_frames(index: dict, split: str, frames_per_episode: int, max_frames: int, seed: int):
    selected = []
    for record in index["records"]:
        if record["split"] != split:
            continue
        frame_indices = evenly_spaced_indices(int(record["num_frames"]), frames_per_episode)
        selected.extend((record, frame_index) for frame_index in frame_indices)
    random.Random(seed).shuffle(selected)
    return selected[:max_frames] if max_frames > 0 else selected


def _prompt(task: str, outcome: str) -> str:
    readable_task = task.replace("_", " ")
    return f"Perform the robot manipulation task: {readable_task}. Trajectory outcome: {outcome}."


def _build_template(processor, num_views: int, image_size: tuple[int, int], instruction: str) -> dict:
    height, width = image_size
    dummy = Image.new("RGB", (width, height))
    content = [{"type": "image", "image": dummy} for _ in range(num_views)]
    content.append({"type": "text", "text": instruction})
    messages = [[{"role": "user", "content": content}]]
    return processor.apply_chat_template(
        messages,
        tokenize=True,
        padding=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )


def _injected_inputs(model, template: dict, features: torch.Tensor, device: torch.device) -> tuple[dict, torch.Tensor]:
    input_ids = template["input_ids"].to(device)
    attention_mask = template["attention_mask"].to(device)
    image_grid_thw = template["image_grid_thw"].to(device)
    inputs_embeds = model.get_input_embeddings()(input_ids)
    flat_features = features.reshape(-1, features.shape[-1]).to(
        device=device, dtype=inputs_embeds.dtype
    )
    image_mask, _ = model.model.get_placeholder_mask(
        input_ids,
        inputs_embeds=inputs_embeds,
        image_features=flat_features,
    )
    inputs_embeds = inputs_embeds.masked_scatter(image_mask, flat_features)
    try:
        position_ids, _ = model.model.get_rope_index(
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
        "output_hidden_states": True,
        "return_dict": True,
    }
    if position_ids is not None:
        forward_inputs["position_ids"] = position_ids
    image_token_id = int(model.config.image_token_id)
    text_mask = attention_mask.bool() & input_ids.ne(image_token_id)
    return forward_inputs, text_mask


@torch.inference_mode()
def _qwen_signature(model, template: dict, features: torch.Tensor, device: torch.device):
    forward_inputs, text_mask = _injected_inputs(model, template, features, device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(**forward_inputs)
    hidden = output.hidden_states[-1][text_mask].float()
    final_logits = output.logits[:, -1, :].float()
    return hidden, final_logits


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
    parser.add_argument("--frames-per-episode", type=int, default=2)
    parser.add_argument("--max-frames", type=int, default=512)
    parser.add_argument("--seed", type=int, default=3047)
    args = parser.parse_args()

    rank, world_size, local_rank = distributed_info()
    if not torch.cuda.is_available():
        raise RuntimeError("Functional Qwen fidelity evaluation requires CUDA")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world_size > 1:
        dist.init_process_group(backend="nccl")

    args.cache = args.cache.resolve()
    args.checkpoint = args.checkpoint.resolve()
    args.output = args.output.resolve()
    index = load_cache_index(args.cache)
    with open(args.cache / "cache_spec.json", "r") as handle:
        cache_spec = json.load(handle)
    model_config_path = args.model / "config.json"
    if model_config_path.is_file() and cache_spec.get("model_config_sha256"):
        if sha256_file(model_config_path) != cache_spec["model_config_sha256"]:
            raise ValueError("Functional evaluator model does not match the cached Qwen teacher model")
    codec, checkpoint = load_codec_checkpoint(args.checkpoint, device=device)
    expected_cache_sha = checkpoint.get("cache_spec_sha256")
    actual_cache_sha = sha256_file(args.cache / "cache_spec.json")
    if expected_cache_sha and expected_cache_sha != actual_cache_sha:
        raise ValueError("Codec checkpoint was trained on a different teacher-cache contract")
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
    record_by_path = {}
    for record, frame_index in selected:
        grouped[record["path"]].append(frame_index)
        record_by_path[record["path"]] = record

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
    template_cache = {}
    # hidden SSE, hidden energy, cosine sum/rows, final cosine sum/rows,
    # KL sum/rows, top1 matches, examples
    metrics = torch.zeros(10, dtype=torch.float64, device=device)
    started = time.perf_counter()

    for relative_path, frame_indices in grouped.items():
        record = record_by_path[relative_path]
        payload = torch.load(args.cache / relative_path, map_location="cpu", weights_only=True)
        key = (record["task"], record["outcome"])
        if key not in template_cache:
            template = _build_template(
                processor,
                num_views=int(payload["features"].shape[1]),
                image_size=image_size,
                instruction=_prompt(*key),
            )
            grids = template["image_grid_thw"].tolist()
            if grids != [expected_grid] * int(payload["features"].shape[1]):
                raise ValueError(f"Functional template grid mismatch: expected {expected_grid}, got {grids}")
            template_cache[key] = template
        template = template_cache[key]

        for frame_index in frame_indices:
            teacher = payload["features"][frame_index].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tokens = codec.encode(list(teacher.unbind(0)))
                reconstructed = torch.stack(
                    codec.decode(tokens, [teacher.shape[1]] * teacher.shape[0]),
                    dim=0,
                )
            teacher_hidden, teacher_logits = _qwen_signature(model, template, teacher, device)
            reconstructed_hidden, reconstructed_logits = _qwen_signature(
                model, template, reconstructed, device
            )
            hidden_error = reconstructed_hidden.double() - teacher_hidden.double()
            metrics[0] += hidden_error.square().sum()
            metrics[1] += teacher_hidden.double().square().sum()
            hidden_cosine = F.cosine_similarity(reconstructed_hidden, teacher_hidden, dim=-1)
            metrics[2] += hidden_cosine.double().sum()
            metrics[3] += hidden_cosine.numel()
            final_cosine = F.cosine_similarity(reconstructed_logits, teacher_logits, dim=-1)
            metrics[4] += final_cosine.double().sum()
            metrics[5] += final_cosine.numel()
            teacher_probability = F.softmax(teacher_logits, dim=-1)
            kl = F.kl_div(
                F.log_softmax(reconstructed_logits, dim=-1),
                teacher_probability,
                reduction="batchmean",
            )
            metrics[6] += kl.double()
            metrics[7] += 1
            metrics[8] += teacher_logits.argmax(dim=-1).eq(reconstructed_logits.argmax(dim=-1)).sum()
            metrics[9] += teacher_logits.shape[0]

    if dist.is_initialized():
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
    if rank == 0:
        values = metrics.cpu()
        report = {
            "version": 1,
            "method": checkpoint["codec_config"]["method"],
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": sha256_file(args.checkpoint),
            "cache": str(args.cache),
            "split": args.split,
            "requested_examples": len(all_selected),
            "evaluated_examples": int(values[9]),
            "qwen_text_hidden_nmse": float(values[0] / values[1].clamp_min(1.0e-12)),
            "qwen_text_hidden_relative_rmse": float(
                torch.sqrt(values[0] / values[1].clamp_min(1.0e-12))
            ),
            "qwen_text_hidden_cosine": float(values[2] / values[3].clamp_min(1.0)),
            "qwen_final_logits_cosine": float(values[4] / values[5].clamp_min(1.0)),
            "qwen_final_logits_kl_teacher_to_reconstruction": float(values[6] / values[7].clamp_min(1.0)),
            "qwen_final_top1_agreement": float(values[8] / values[9].clamp_min(1.0)),
            "world_size": world_size,
            "elapsed_seconds": time.perf_counter() - started,
        }
        atomic_json_dump(report, args.output)
        print(json.dumps(report, indent=2), flush=True)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
