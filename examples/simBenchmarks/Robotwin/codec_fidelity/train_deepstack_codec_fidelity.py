"""Train E1-E4 Qwen DeepStack S-VAE fidelity variants with DDP."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[3]
for _path in (_ROOT, _HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from common import (  # noqa: E402
    chunked_indices,
    distributed_info,
    padded_rank_records,
    sha256_file,
)
from deepstack_common import (  # noqa: E402
    DEEPSTACK_CHECKPOINT_VERSION,
    DEEPSTACK_STUDY_METHODS,
    DEEPSTACK_TAP_NAMES,
    atomic_json_dump,
    atomic_torch_save,
    deepstack_codec_config_from_args,
    deepstack_records_for_split,
    instantiate_deepstack_codec,
    load_deepstack_cache_index,
)


class DeepStackObjective(nn.Module):
    def __init__(self, codec: nn.Module) -> None:
        super().__init__()
        self.codec = codec

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        _, _, losses = self.codec.forward_with_losses(features)
        return losses


class DeepStackFidelityMetrics:
    def __init__(
        self,
        feature_dim: int,
        latent_dim: int,
        num_taps: int,
        device: torch.device,
    ) -> None:
        self.device = device
        self.num_taps = int(num_taps)
        # Per tap: SSE, teacher energy, cosine sum, cosine count, values, rows.
        self.tap_scalars = torch.zeros(
            self.num_taps,
            6,
            dtype=torch.float64,
            device=device,
        )
        self.teacher_sum = torch.zeros(
            self.num_taps,
            feature_dim,
            dtype=torch.float64,
            device=device,
        )
        self.teacher_square_sum = torch.zeros_like(self.teacher_sum)
        self.latent_sum = torch.zeros(latent_dim, dtype=torch.float64, device=device)
        self.latent_outer = torch.zeros(
            latent_dim,
            latent_dim,
            dtype=torch.float64,
            device=device,
        )
        # latent rows, posterior KL total, posterior streams, posterior values,
        # posterior standard-deviation sum.
        self.latent_scalars = torch.zeros(5, dtype=torch.float64, device=device)

    @torch.no_grad()
    def update(
        self,
        teacher: torch.Tensor,
        reconstruction: torch.Tensor,
        latents: torch.Tensor,
        posterior_mean: torch.Tensor,
        posterior_logvar: torch.Tensor,
    ) -> None:
        teacher = teacher.double()
        reconstruction = reconstruction.double()
        for tap_index in range(self.num_taps):
            target = teacher[:, tap_index]
            prediction = reconstruction[:, tap_index]
            error = prediction - target
            flat_target = target.reshape(-1, target.shape[-1])
            flat_prediction = prediction.reshape(-1, prediction.shape[-1])
            cosine = F.cosine_similarity(flat_prediction, flat_target, dim=-1)
            self.tap_scalars[tap_index, 0] += error.square().sum()
            self.tap_scalars[tap_index, 1] += target.square().sum()
            self.tap_scalars[tap_index, 2] += cosine.sum()
            self.tap_scalars[tap_index, 3] += cosine.numel()
            self.tap_scalars[tap_index, 4] += target.numel()
            self.tap_scalars[tap_index, 5] += flat_target.shape[0]
            self.teacher_sum[tap_index] += flat_target.sum(dim=0)
            self.teacher_square_sum[tap_index] += flat_target.square().sum(dim=0)

        flat_latents = latents.double().reshape(-1, latents.shape[-1])
        self.latent_sum += flat_latents.sum(dim=0)
        self.latent_outer += flat_latents.T @ flat_latents
        self.latent_scalars[0] += flat_latents.shape[0]

        mean = posterior_mean.double()
        logvar = posterior_logvar.double()
        kl_elements = -0.5 * (1.0 + logvar - mean.square() - logvar.exp())
        posterior_streams = mean.shape[0] * (mean.shape[1] if mean.ndim == 4 else 1)
        self.latent_scalars[1] += kl_elements.sum()
        self.latent_scalars[2] += posterior_streams
        self.latent_scalars[3] += mean.numel()
        self.latent_scalars[4] += torch.exp(0.5 * logvar).sum()

    def reduce(self) -> None:
        if dist.is_initialized():
            for tensor in (
                self.tap_scalars,
                self.teacher_sum,
                self.teacher_square_sum,
                self.latent_sum,
                self.latent_outer,
                self.latent_scalars,
            ):
                dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

    @staticmethod
    def _tap_result(
        scalars: torch.Tensor,
        teacher_sum: torch.Tensor,
        teacher_square_sum: torch.Tensor,
    ) -> dict:
        sse = float(scalars[0])
        energy = float(scalars[1])
        rows = max(float(scalars[5]), 1.0)
        centered_energy = float((teacher_square_sum - teacher_sum.square() / rows).sum())
        return {
            "feature_mse": sse / max(float(scalars[4]), 1.0),
            "feature_nmse": sse / max(energy, 1.0e-12),
            "feature_relative_rmse": math.sqrt(sse / max(energy, 1.0e-12)),
            "feature_cosine": float(scalars[2]) / max(float(scalars[3]), 1.0),
            "feature_r2": 1.0 - sse / max(centered_energy, 1.0e-12),
            "feature_rows": int(scalars[5]),
        }

    def compute(self) -> dict:
        self.reduce()
        tap_scalars = self.tap_scalars.cpu()
        teacher_sum = self.teacher_sum.cpu()
        teacher_square_sum = self.teacher_square_sum.cpu()
        per_tap = {
            tap_name: self._tap_result(
                tap_scalars[tap_index],
                teacher_sum[tap_index],
                teacher_square_sum[tap_index],
            )
            for tap_index, tap_name in enumerate(DEEPSTACK_TAP_NAMES)
        }
        total_scalars = tap_scalars.sum(dim=0)
        overall = self._tap_result(
            total_scalars,
            teacher_sum.sum(dim=0),
            teacher_square_sum.sum(dim=0),
        )

        latent_rows = max(float(self.latent_scalars[0].cpu()), 1.0)
        latent_mean = self.latent_sum / latent_rows
        covariance = self.latent_outer / latent_rows - torch.outer(latent_mean, latent_mean)
        eigenvalues = torch.linalg.eigvalsh(covariance.cpu()).clamp_min(0.0)
        eigen_sum = float(eigenvalues.sum())
        if eigen_sum > 0:
            probabilities = eigenvalues / eigen_sum
            positive = probabilities > 0
            effective_rank = float(
                torch.exp(-(probabilities[positive] * probabilities[positive].log()).sum())
            )
        else:
            effective_rank = 0.0
        latent_scalars = self.latent_scalars.cpu()
        result = {
            **overall,
            "per_tap": per_tap,
            "latent_mean": float(latent_mean.mean().cpu()),
            "latent_std_mean": float(
                torch.sqrt(torch.diag(covariance).clamp_min(0.0)).mean().cpu()
            ),
            "latent_effective_rank": effective_rank,
            "posterior_kl_sum_per_latent": float(latent_scalars[1])
            / max(float(latent_scalars[2]), 1.0),
            "posterior_kl_per_dimension": float(latent_scalars[1])
            / max(float(latent_scalars[3]), 1.0),
            "posterior_std_mean": float(latent_scalars[4])
            / max(float(latent_scalars[3]), 1.0),
        }
        return result


def _load_features(record: dict) -> torch.Tensor:
    payload = torch.load(record["absolute_path"], map_location="cpu", weights_only=True)
    return payload["features"].flatten(0, 1)


@torch.no_grad()
def evaluate(
    codec: nn.Module,
    records: list[dict],
    device: torch.device,
    batch_size: int,
    feature_dim: int,
    latent_dim: int,
) -> dict:
    codec.eval()
    metrics = DeepStackFidelityMetrics(
        feature_dim,
        latent_dim,
        len(DEEPSTACK_TAP_NAMES),
        device,
    )
    for record in records:
        features = _load_features(record)
        for indices in chunked_indices(len(features), batch_size):
            teacher = features[indices].to(device=device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                latents, mean, logvar = codec.encode_with_posterior(
                    teacher,
                    sample_posterior=False,
                )
                decoded = codec.decode(latents)
            metrics.update(teacher, decoded, latents, mean, logvar)
    result = metrics.compute()
    codec.train()
    return result


def _checkpoint_payload(
    codec: nn.Module,
    codec_config: dict,
    cache_root: Path,
    args,
    epoch: int,
    global_step: int,
    validation: dict,
) -> dict:
    return {
        "version": DEEPSTACK_CHECKPOINT_VERSION,
        "codec_config": codec_config,
        "state_dict": {key: value.detach().cpu() for key, value in codec.state_dict().items()},
        "cache": str(cache_root),
        "cache_spec_sha256": sha256_file(cache_root / "cache_spec.json"),
        "training": {
            "seed": args.seed,
            "epochs": args.epochs,
            "epoch": epoch,
            "global_step": global_step,
            "learning_rate": args.learning_rate,
            "batch_size_per_gpu": args.batch_size,
            "world_size": int(os.environ.get("WORLD_SIZE", "1")),
        },
        "validation": validation,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=DEEPSTACK_STUDY_METHODS, required=True)
    parser.add_argument("--seed", type=int, default=3047)
    parser.add_argument("--token-dim", type=int, default=96)
    parser.add_argument("--projection-hidden-dim", type=int, default=1024)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--kl-weight", type=float, default=1.0e-6)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args()

    rank, world_size, local_rank = distributed_info()
    if not torch.cuda.is_available():
        raise RuntimeError("DeepStack codec fidelity training requires CUDA")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world_size > 1:
        dist.init_process_group(backend="nccl")
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)

    args.cache = args.cache.resolve()
    args.output = args.output.resolve()
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
    index = load_deepstack_cache_index(args.cache)
    with open(args.cache / "cache_spec.json", "r") as handle:
        cache_spec = json.load(handle)
    codec_config = deepstack_codec_config_from_args(args, cache_spec)
    codec = instantiate_deepstack_codec(codec_config).to(device)
    objective = DeepStackObjective(codec).to(device)
    distributed_model: nn.Module = objective
    if world_size > 1:
        distributed_model = DistributedDataParallel(
            objective,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
        )

    optimizer = torch.optim.AdamW(
        objective.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        fused=True,
    )
    train_records = deepstack_records_for_split(args.cache, "train")
    val_records = deepstack_records_for_split(args.cache, "val")[rank::world_size]
    train_frame_counts = {int(record["num_frames"]) for record in train_records}
    if len(train_frame_counts) != 1:
        raise ValueError(f"Train shards must have fixed frame counts, got {train_frame_counts}")
    padded_count = int(math.ceil(len(train_records) / world_size) * world_size)
    records_per_rank = padded_count // world_size
    views_per_record = next(iter(train_frame_counts)) * len(cache_spec["video_keys"])
    steps_per_record = int(math.ceil(views_per_record / args.batch_size))
    total_steps = args.epochs * records_per_rank * steps_per_record
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(total_steps, 1),
    )

    feature_dim = int(codec_config["input_dim"])
    latent_dim = int(codec_config["token_dim"])
    latent_count = int(codec.latent_count)
    source_values = len(DEEPSTACK_TAP_NAMES) * int(codec_config["tokens_per_view"]) * feature_dim
    latent_values = latent_count * int(codec_config["tokens_per_view"]) * latent_dim
    bundle_compression_ratio = source_values / latent_values
    history = []
    best_nmse = float("inf")
    global_step = 0
    started = time.perf_counter()
    if rank == 0:
        print(
            json.dumps(
                {
                    "method": args.method,
                    "parameters": sum(parameter.numel() for parameter in codec.parameters()),
                    "world_size": world_size,
                    "train_records": len(train_records),
                    "val_records": len(index["records"]) - len(train_records),
                    "latent_count": latent_count,
                    "latent_shape": [latent_count, codec.tokens_per_view, codec.token_dim],
                    "bundle_compression_ratio": bundle_compression_ratio,
                    "steps_per_epoch_per_rank": records_per_rank * steps_per_record,
                    "total_steps": total_steps,
                },
                indent=2,
            ),
            flush=True,
        )

    for epoch in range(1, args.epochs + 1):
        objective.train()
        rank_records = padded_rank_records(train_records, rank, world_size, args.seed + epoch)
        for record_number, record in enumerate(rank_records):
            features = _load_features(record)
            for indices in chunked_indices(
                len(features),
                args.batch_size,
                seed=args.seed + epoch * 100000 + record_number,
            ):
                teacher = features[indices].to(device=device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    losses = distributed_model(teacher)
                    loss = losses["vision_codec_loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(objective.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                global_step += 1
                if rank == 0 and global_step % args.log_every == 0:
                    tap_text = " ".join(
                        f"{name}_mse={float(losses[f'{name}_mse_loss'].detach()):.5f}"
                        for name in DEEPSTACK_TAP_NAMES
                    )
                    print(
                        f"step={global_step}/{total_steps} epoch={epoch} "
                        f"loss={float(loss.detach()):.6f} "
                        f"semantic_mse={float(losses['vision_semantic_mse_loss'].detach()):.6f} "
                        f"cosine={float(losses['vision_semantic_cosine_loss'].detach()):.6f} "
                        f"kl={float(losses['vision_kl_loss'].detach()):.3f} "
                        f"weighted_kl={float(codec.kl_weight * losses['vision_kl_loss'].detach()):.6f} "
                        f"{tap_text}",
                        flush=True,
                    )

        if epoch == args.epochs or epoch % args.val_every == 0:
            validation = evaluate(
                codec,
                val_records,
                device,
                args.eval_batch_size,
                feature_dim,
                latent_dim,
            )
            validation.update(
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "latent_count": latent_count,
                    "bundle_compression_ratio": bundle_compression_ratio,
                    "teacher_bundle_shape": [
                        len(DEEPSTACK_TAP_NAMES),
                        codec.tokens_per_view,
                        feature_dim,
                    ],
                    "latent_shape": [latent_count, codec.tokens_per_view, latent_dim],
                }
            )
            history.append(validation)
            if rank == 0:
                print("validation=" + json.dumps(validation, sort_keys=True), flush=True)
                payload = _checkpoint_payload(
                    codec,
                    codec_config,
                    args.cache,
                    args,
                    epoch,
                    global_step,
                    validation,
                )
                atomic_torch_save(payload, args.output / "last.pt")
                if validation["feature_nmse"] < best_nmse:
                    best_nmse = validation["feature_nmse"]
                    atomic_torch_save(payload, args.output / "best.pt")
            if dist.is_initialized():
                dist.barrier()

    peak_memory = torch.tensor(
        [
            torch.cuda.max_memory_allocated(device) / 2**30,
            torch.cuda.max_memory_reserved(device) / 2**30,
        ],
        dtype=torch.float64,
        device=device,
    )
    if dist.is_initialized():
        dist.all_reduce(peak_memory, op=dist.ReduceOp.MAX)
    peak_allocated_gib, peak_reserved_gib = map(float, peak_memory.cpu())
    if rank == 0:
        report = {
            "version": DEEPSTACK_CHECKPOINT_VERSION,
            "method": args.method,
            "seed": args.seed,
            "codec_config": codec_config,
            "cache": str(args.cache),
            "cache_totals": index["totals"],
            "latent_count": latent_count,
            "bundle_compression_ratio": bundle_compression_ratio,
            "parameters": sum(parameter.numel() for parameter in codec.parameters()),
            "world_size": world_size,
            "total_steps": global_step,
            "elapsed_seconds": time.perf_counter() - started,
            "peak_memory_allocated_gib": peak_allocated_gib,
            "peak_memory_reserved_gib": peak_reserved_gib,
            "best_feature_nmse": best_nmse,
            "history": history,
        }
        atomic_json_dump(report, args.output / "metrics.json")
        print(json.dumps(report, indent=2), flush=True)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
