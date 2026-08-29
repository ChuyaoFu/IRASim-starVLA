"""Train and validate one shared Qwen vision-token codec on frozen features."""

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
    LEARNED_CODEC_METHODS,
    atomic_json_dump,
    atomic_torch_save,
    chunked_indices,
    codec_config_from_args,
    distributed_info,
    instantiate_codec,
    load_cache_index,
    padded_rank_records,
    records_for_split,
    sha256_file,
)
from starVLA.model.modules.shared_vision_token_codec import (  # noqa: E402
    PSVAESharedVisionTokenCodec,
    SymmetricQwenVisionTokenCodec,
)


class CodecObjective(nn.Module):
    def __init__(self, codec: nn.Module) -> None:
        super().__init__()
        self.codec = codec

    def forward(
        self,
        features: torch.Tensor,
        pixels: torch.Tensor | None,
        detach_pixel_latent: bool,
    ) -> dict[str, torch.Tensor]:
        teachers = list(features.unbind(0))
        if isinstance(
            self.codec,
            (PSVAESharedVisionTokenCodec, SymmetricQwenVisionTokenCodec),
        ):
            _, _, losses = self.codec.forward_with_auxiliary_losses(
                teachers,
                pixel_targets=pixels,
                detach_pixel_latent=detach_pixel_latent,
            )
            return losses
        _, decoded = self.codec(teachers)
        reconstruction = torch.stack(decoded, dim=0).float()
        target = features.detach().float()
        mse = F.mse_loss(reconstruction, target)
        cosine = 1.0 - F.cosine_similarity(reconstruction, target, dim=-1).mean()
        return {
            "vision_semantic_mse_loss": mse,
            "vision_semantic_cosine_loss": cosine,
            "vision_kl_loss": mse.new_zeros(()),
            "vision_pixel_loss": mse.new_zeros(()),
            "vision_codec_loss": mse + cosine,
        }


class FidelityMetrics:
    def __init__(self, feature_dim: int, latent_dim: int, device: torch.device) -> None:
        self.device = device
        # feature SSE, feature energy, cosine sum, cosine rows, values,
        # feature rows, pixel L1, pixel SSE, pixel values, latent rows,
        # posterior KL sum, posterior views, posterior values, posterior std sum
        self.scalars = torch.zeros(14, dtype=torch.float64, device=device)
        self.teacher_sum = torch.zeros(feature_dim, dtype=torch.float64, device=device)
        self.teacher_square_sum = torch.zeros(feature_dim, dtype=torch.float64, device=device)
        self.latent_sum = torch.zeros(latent_dim, dtype=torch.float64, device=device)
        self.latent_outer = torch.zeros(latent_dim, latent_dim, dtype=torch.float64, device=device)

    @torch.no_grad()
    def update(
        self,
        teacher: torch.Tensor,
        reconstruction: torch.Tensor,
        latents: torch.Tensor,
        pixel_target: torch.Tensor | None = None,
        pixel_prediction: torch.Tensor | None = None,
        posterior_mean: torch.Tensor | None = None,
        posterior_logvar: torch.Tensor | None = None,
    ) -> None:
        teacher = teacher.double()
        reconstruction = reconstruction.double()
        error = reconstruction - teacher
        flat_teacher = teacher.reshape(-1, teacher.shape[-1])
        flat_reconstruction = reconstruction.reshape(-1, reconstruction.shape[-1])
        self.scalars[0] += error.square().sum()
        self.scalars[1] += teacher.square().sum()
        cosine = F.cosine_similarity(flat_reconstruction, flat_teacher, dim=-1)
        self.scalars[2] += cosine.sum()
        self.scalars[3] += cosine.numel()
        self.scalars[4] += teacher.numel()
        self.scalars[5] += flat_teacher.shape[0]
        self.teacher_sum += flat_teacher.sum(dim=0)
        self.teacher_square_sum += flat_teacher.square().sum(dim=0)

        flat_latents = latents.double().reshape(-1, latents.shape[-1])
        self.latent_sum += flat_latents.sum(dim=0)
        self.latent_outer += flat_latents.T @ flat_latents
        self.scalars[9] += flat_latents.shape[0]

        if pixel_target is not None and pixel_prediction is not None:
            target = pixel_target.double()
            prediction = pixel_prediction.double()
            pixel_error = prediction - target
            self.scalars[6] += pixel_error.abs().sum()
            self.scalars[7] += pixel_error.square().sum()
            self.scalars[8] += pixel_error.numel()

        if posterior_mean is not None and posterior_logvar is not None:
            mean = posterior_mean.double()
            logvar = posterior_logvar.double()
            kl_elements = -0.5 * (1.0 + logvar - mean.square() - logvar.exp())
            self.scalars[10] += kl_elements.sum()
            self.scalars[11] += mean.shape[0]
            self.scalars[12] += mean.numel()
            self.scalars[13] += torch.exp(0.5 * logvar).sum()

    def reduce(self) -> None:
        if dist.is_initialized():
            for tensor in (self.scalars, self.teacher_sum, self.teacher_square_sum, self.latent_sum, self.latent_outer):
                dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

    def compute(self) -> dict:
        self.reduce()
        values = self.scalars.cpu()
        sse = float(values[0])
        energy = float(values[1])
        feature_rows = max(float(values[5]), 1.0)
        centered_energy = float(
            (
                self.teacher_square_sum
                - self.teacher_sum.square() / feature_rows
            ).sum().cpu()
        )
        latent_rows = max(float(values[9]), 1.0)
        latent_mean = self.latent_sum / latent_rows
        covariance = self.latent_outer / latent_rows - torch.outer(latent_mean, latent_mean)
        eigenvalues = torch.linalg.eigvalsh(covariance.cpu()).clamp_min(0.0)
        eigen_sum = float(eigenvalues.sum())
        if eigen_sum > 0:
            probabilities = eigenvalues / eigen_sum
            positive = probabilities > 0
            effective_rank = float(torch.exp(-(probabilities[positive] * probabilities[positive].log()).sum()))
        else:
            effective_rank = 0.0
        result = {
            "feature_mse": sse / max(float(values[4]), 1.0),
            "feature_nmse": sse / max(energy, 1.0e-12),
            "feature_relative_rmse": math.sqrt(sse / max(energy, 1.0e-12)),
            "feature_cosine": float(values[2]) / max(float(values[3]), 1.0),
            "feature_r2": 1.0 - sse / max(centered_energy, 1.0e-12),
            "feature_rows": int(values[5]),
            "latent_mean": float(latent_mean.mean().cpu()),
            "latent_std_mean": float(torch.sqrt(torch.diag(covariance).clamp_min(0.0)).mean().cpu()),
            "latent_effective_rank": effective_rank,
            "latent_covariance_condition": (
                float(eigenvalues.max() / eigenvalues[eigenvalues > 1.0e-12].min())
                if bool((eigenvalues > 1.0e-12).any())
                else None
            ),
        }
        if float(values[8]) > 0:
            pixel_mse = float(values[7]) / float(values[8])
            result.update(
                {
                    "pixel_l1": float(values[6]) / float(values[8]),
                    "pixel_mse": pixel_mse,
                    "pixel_psnr": -10.0 * math.log10(max(pixel_mse, 1.0e-12)),
                }
            )
        if float(values[12]) > 0:
            result.update(
                {
                    "posterior_kl_sum_per_view": float(values[10]) / float(values[11]),
                    "posterior_kl_per_dimension": float(values[10]) / float(values[12]),
                    "posterior_std_mean": float(values[13]) / float(values[12]),
                }
            )
        return result


def _load_record(
    record: dict,
    include_pixels: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    payload = torch.load(record["absolute_path"], map_location="cpu", weights_only=True)
    features = payload["features"].flatten(0, 1)
    pixels = payload["pixels"].flatten(0, 1) if include_pixels else None
    return features, pixels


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
    metrics = FidelityMetrics(feature_dim, latent_dim, device)
    evaluate_pixels = (
        isinstance(codec, PSVAESharedVisionTokenCodec)
        and codec.pixel_decoder_enabled
    )
    for record_index, record in enumerate(records):
        features, pixels = _load_record(record, include_pixels=evaluate_pixels)
        for indices in chunked_indices(len(features), batch_size):
            teacher = features[indices].to(device=device, non_blocking=True)
            pixel_target = (
                pixels[indices]
                .to(device=device, dtype=torch.float32, non_blocking=True)
                .div_(255.0)
                if pixels is not None
                else None
            )
            teachers = list(teacher.unbind(0))
            posterior_mean = None
            posterior_logvar = None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if isinstance(
                    codec,
                    (PSVAESharedVisionTokenCodec, SymmetricQwenVisionTokenCodec),
                ):
                    tokens, posterior_mean, posterior_logvar = codec.encode_with_posterior(
                        teachers,
                        sample_posterior=False,
                    )
                else:
                    tokens = codec.encode(teachers)
                decoded = torch.stack(
                    codec.decode(tokens, [teacher.shape[1]] * len(teacher)),
                    dim=0,
                )
                pixel_prediction = None
                if isinstance(codec, PSVAESharedVisionTokenCodec) and codec.pixel_decoder_enabled:
                    pixel_prediction = codec.reconstruct_pixels(tokens)
            metrics.update(
                teacher,
                decoded,
                tokens,
                pixel_target,
                pixel_prediction,
                posterior_mean,
                posterior_logvar,
            )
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
        "version": 1,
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
            "semantic_pretrain_fraction": args.semantic_pretrain_fraction,
            "world_size": int(os.environ.get("WORLD_SIZE", "1")),
        },
        "validation": validation,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=LEARNED_CODEC_METHODS, required=True)
    parser.add_argument("--seed", type=int, default=3047)
    parser.add_argument(
        "--tokens-per-view",
        type=int,
        default=None,
        help="Defaults to 108/native for symmetric_qwen and 16 for legacy methods",
    )
    parser.add_argument(
        "--latent-grid-size",
        type=int,
        nargs=2,
        metavar=("HEIGHT", "WIDTH"),
        default=None,
        help=(
            "Symmetric-Qwen bottleneck grid. Defaults to the native post-merger "
            "grid; its area must match --tokens-per-view when both are supplied."
        ),
    )
    parser.add_argument("--token-dim", type=int, default=96)
    parser.add_argument("--model-dim", type=int, default=384)
    parser.add_argument("--projection-hidden-dim", type=int, default=1024)
    parser.add_argument(
        "--kl-weight",
        type=float,
        default=1.0e-6,
        help="S-VAE KL coefficient; 1e-6 follows the referenced LDM configuration",
    )
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument(
        "--num-heads",
        type=int,
        default=None,
        help="Defaults to 16 for symmetric_qwen and 8 for legacy Transformer methods",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8, help="Per-GPU view batch size")
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--semantic-pretrain-fraction", type=float, default=0.5)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args()

    rank, world_size, local_rank = distributed_info()
    if not torch.cuda.is_available():
        raise RuntimeError("Codec fidelity training requires CUDA")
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
    index = load_cache_index(args.cache)
    with open(args.cache / "cache_spec.json", "r") as handle:
        cache_spec = json.load(handle)
    if args.num_heads is None:
        args.num_heads = 16 if args.method == "symmetric_qwen" else 8
    codec_config = codec_config_from_args(args, cache_spec)
    codec = instantiate_codec(codec_config).to(device)
    objective = CodecObjective(codec).to(device)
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
    train_records = records_for_split(args.cache, "train")
    val_records = records_for_split(args.cache, "val")[rank::world_size]
    train_frame_counts = {int(record["num_frames"]) for record in train_records}
    if world_size > 1 and len(train_frame_counts) != 1:
        raise ValueError(
            "DDP training requires a fixed number of cached train frames per episode; "
            f"observed {sorted(train_frame_counts)}"
        )
    padded_count = int(math.ceil(len(train_records) / world_size) * world_size)
    records_per_rank = padded_count // world_size
    views_per_record = next(iter(train_frame_counts)) * len(cache_spec["video_keys"])
    steps_per_record = int(math.ceil(views_per_record / args.batch_size))
    total_steps = args.epochs * records_per_rank * steps_per_record
    trains_pixels = (
        isinstance(codec, PSVAESharedVisionTokenCodec)
        and codec.pixel_decoder_enabled
    )
    uses_kl = bool(getattr(codec, "variational", False))
    semantic_pretrain_steps = (
        int(total_steps * args.semantic_pretrain_fraction)
        if trains_pixels
        else 0
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1))

    feature_dim = int(codec_config["input_dim"])
    latent_dim = int(codec_config["token_dim"])
    compression_ratio = (
        int(codec_config["native_tokens"]) * feature_dim
        / (int(codec_config["tokens_per_view"]) * latent_dim)
    )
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
                    "steps_per_epoch_per_rank": records_per_rank * steps_per_record,
                    "total_steps": total_steps,
                    "semantic_pretrain_steps": semantic_pretrain_steps,
                    "compression_ratio": compression_ratio,
                },
                indent=2,
            ),
            flush=True,
        )

    for epoch in range(1, args.epochs + 1):
        objective.train()
        rank_records = padded_rank_records(train_records, rank, world_size, args.seed + epoch)
        for record_number, record in enumerate(rank_records):
            features, pixels = _load_record(record, include_pixels=trains_pixels)
            for indices in chunked_indices(
                len(features),
                args.batch_size,
                seed=args.seed + epoch * 100000 + record_number,
            ):
                teacher = features[indices].to(device=device, non_blocking=True)
                pixel_target = (
                    pixels[indices]
                    .to(device=device, dtype=torch.float32, non_blocking=True)
                    .div_(255.0)
                    if pixels is not None
                    else None
                )
                detach_pixel = trains_pixels and global_step < semantic_pretrain_steps
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    losses = distributed_model(teacher, pixel_target, detach_pixel)
                    loss = losses["vision_codec_loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(objective.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                global_step += 1
                if rank == 0 and global_step % args.log_every == 0:
                    message = (
                        f"step={global_step}/{total_steps} epoch={epoch} "
                        f"loss={float(loss.detach()):.6f} "
                        f"semantic_mse={float(losses['vision_semantic_mse_loss'].detach()):.6f} "
                        f"cosine={float(losses['vision_semantic_cosine_loss'].detach()):.6f}"
                    )
                    if uses_kl:
                        message += (
                            f" kl={float(losses['vision_kl_loss'].detach()):.6f}"
                            f" weighted_kl="
                            f"{float(codec.kl_weight * losses['vision_kl_loss'].detach()):.6f}"
                        )
                    if trains_pixels:
                        message += (
                            f" pixel={float(losses['vision_pixel_loss'].detach()):.6f} "
                            f"detach_pixel={detach_pixel}"
                        )
                    print(
                        message,
                        flush=True,
                    )

        should_validate = epoch == args.epochs or epoch % args.val_every == 0
        if should_validate:
            validation = evaluate(codec, val_records, device, args.eval_batch_size, feature_dim, latent_dim)
            validation.update(
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "compression_ratio": compression_ratio,
                    "native_shape": [codec_config["native_tokens"], feature_dim],
                    "compressed_shape": [codec_config["tokens_per_view"], latent_dim],
                    "identity_upper_bound": {
                        "feature_nmse": 0.0,
                        "feature_cosine": 1.0,
                        "feature_r2": 1.0,
                    },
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

    if rank == 0:
        report = {
            "version": 1,
            "method": args.method,
            "seed": args.seed,
            "codec_config": codec_config,
            "cache": str(args.cache),
            "cache_totals": index["totals"],
            "compression_ratio": compression_ratio,
            "parameters": sum(parameter.numel() for parameter in codec.parameters()),
            "world_size": world_size,
            "total_steps": global_step,
            "elapsed_seconds": time.perf_counter() - started,
            "best_feature_nmse": best_nmse,
            "history": history,
        }
        atomic_json_dump(report, args.output / "metrics.json")
        print(json.dumps(report, indent=2), flush=True)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
