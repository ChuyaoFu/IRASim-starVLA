"""DDP training for matched-size deterministic and bidirectional-flow models."""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[3]
for _path in (_ROOT, _HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from windowed_latent_dynamics_common import (  # noqa: E402
    EpisodeWindowStore,
    WINDOWED_DYNAMICS_CHECKPOINT_VERSION,
    WINDOWED_TRAINING_METHODS,
    WanVelocityFlow,
    atomic_json_dump,
    atomic_torch_save,
    distributed_info,
    instantiate_windowed_model,
    load_sequence_index,
    load_sequence_stats,
    normalize_window_batch,
    records_for_split,
    sha256_file,
    windowed_model_config,
)


def _ema_update(
    ema: torch.nn.Module,
    model: torch.nn.Module,
    decay: float,
    update: int,
    warmup_steps: int,
) -> float:
    """Update EMA without retaining random initialization in short runs.

    During warmup EMA is an exact copy of the online model.  This matters for
    the large-batch oracle study: with 690 updates and decay=0.999, a vanilla
    EMA would otherwise retain roughly half of its initial random weights.
    """
    effective_decay = 0.0 if update <= warmup_steps else float(decay)
    with torch.no_grad():
        for ema_parameter, parameter in zip(ema.parameters(), model.parameters()):
            ema_parameter.lerp_(parameter.detach(), 1.0 - effective_decay)
        for ema_buffer, buffer in zip(ema.buffers(), model.buffers()):
            ema_buffer.copy_(buffer)
    return effective_decay


def _learning_rate_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    """Linear warmup followed by cosine decay, expressed in optimizer steps."""
    if total_steps < 1:
        raise ValueError("total_steps must be positive")
    warmup_steps = min(max(int(warmup_steps), 0), max(total_steps - 1, 0))
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    decay_steps = max(total_steps - warmup_steps, 1)
    progress = min(max((step - warmup_steps) / decay_steps, 0.0), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def _stable_run_config(args: argparse.Namespace) -> dict:
    return {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    }


def _sample_episode_balanced_references(
    references: torch.Tensor,
    windows_per_episode: int,
    generator: torch.Generator,
) -> torch.Tensor:
    if windows_per_episode <= 0:
        selected = references
    else:
        parts = []
        for episode_index in references[:, 0].unique(sorted=True).tolist():
            candidates = references[references[:, 0] == episode_index]
            order = torch.randperm(len(candidates), generator=generator)
            parts.append(candidates[order[: min(windows_per_episode, len(candidates))]])
        selected = torch.cat(parts, dim=0)
    return selected[torch.randperm(len(selected), generator=generator)]


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    store: EpisodeWindowStore,
    stats: dict,
    latent_method: str,
    normalize_latents: bool,
    training_method: str,
    flow: WanVelocityFlow,
    batch_size: int,
    device: torch.device,
    max_windows: int,
) -> dict:
    model.eval()
    references = store.references[:max_windows] if max_windows > 0 else store.references
    # objective SSE/count, clean SSE/energy, cosine sum/count
    metrics = torch.zeros(7, dtype=torch.float64, device=device)
    metrics[6] = len(references)
    generator = torch.Generator(device=device).manual_seed(9173)
    for start in range(0, len(references), batch_size):
        refs = references[start : start + batch_size]
        batch = normalize_window_batch(
            store.batch(refs, device), stats, latent_method, normalize_latents
        )
        if training_method == "deterministic":
            sigma = torch.zeros(len(refs), device=device, dtype=batch["future"].dtype)
            model_input = torch.zeros_like(batch["future"])
            objective_target = batch["future"]
        else:
            sigma = flow.sample_sigma(
                len(refs), device, batch["future"].dtype, generator=generator
            )
            noise = torch.randn(
                batch["future"].shape,
                device=device,
                dtype=batch["future"].dtype,
                generator=generator,
            )
            model_input = flow.add_noise(batch["future"], noise, sigma)
            objective_target = flow.training_target(batch["future"], noise)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            objective_prediction = model(
                model_input,
                batch["history"],
                sigma,
                batch["action"],
                batch["state"],
                batch["task_id"],
            )
        if training_method == "deterministic":
            clean_prediction = objective_prediction
        else:
            aligned_sigma = sigma.reshape(len(sigma), 1, 1, 1, 1, 1)
            clean_prediction = model_input - aligned_sigma * objective_prediction
        objective_error = objective_prediction.double() - objective_target.double()
        clean_error = clean_prediction.double() - batch["future"].double()
        metrics[0] += objective_error.square().sum()
        metrics[1] += objective_error.numel()
        metrics[2] += clean_error.square().sum()
        metrics[3] += batch["future"].double().square().sum()
        cosine = F.cosine_similarity(
            clean_prediction.float(), batch["future"].float(), dim=-1
        )
        metrics[4] += cosine.double().sum()
        metrics[5] += cosine.numel()
    if dist.is_initialized():
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
    metrics = metrics.cpu()
    return {
        "objective_mse": float(metrics[0] / metrics[1].clamp_min(1.0)),
        "clean_nmse_at_random_noise": float(metrics[2] / metrics[3].clamp_min(1.0e-12)),
        "clean_cosine_at_random_noise": float(metrics[4] / metrics[5].clamp_min(1.0)),
        "windows": int(metrics[6]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--latent-method", default="e2_final_single_latent")
    parser.add_argument("--training-method", choices=WINDOWED_TRAINING_METHODS, required=True)
    parser.add_argument("--seed", type=int, default=3047)
    parser.add_argument("--normalize-latents", type=int, choices=(0, 1), default=1)
    parser.add_argument("--history-length", type=int, default=1)
    parser.add_argument("--prediction-horizon", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--patch-size", type=int, default=2)
    parser.add_argument("--gradient-checkpointing", type=int, choices=(0, 1), default=0)
    parser.add_argument("--flow-shift", type=float, default=5.0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument(
        "--max-train-steps",
        type=int,
        default=0,
        help="Positive values override --epochs and make the budget batch-size invariant.",
    )
    parser.add_argument("--min-train-steps", type=int, default=0)
    parser.add_argument("--early-stopping-patience", type=int, default=0)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.0)
    parser.add_argument("--windows-per-episode", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--ema-warmup-steps", type=int, default=100)
    parser.add_argument("--warmup-steps", type=int, default=250)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument(
        "--val-every-steps",
        type=int,
        default=0,
        help="When positive, validate by optimizer step and ignore --val-every.",
    )
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--max-val-windows-per-rank", type=int, default=0)
    parser.add_argument("--max-episodes-per-split", type=int, default=0)
    args = parser.parse_args()

    if args.epochs < 1:
        raise ValueError("--epochs must be positive")
    if args.max_train_steps < 0:
        raise ValueError("--max-train-steps cannot be negative")
    if args.min_train_steps < 0:
        raise ValueError("--min-train-steps cannot be negative")
    if args.early_stopping_patience < 0 or args.early_stopping_min_delta < 0:
        raise ValueError("early-stopping arguments cannot be negative")
    if args.warmup_steps < 0 or args.ema_warmup_steps < 0:
        raise ValueError("warmup steps cannot be negative")
    if not 0.0 <= args.ema_decay < 1.0:
        raise ValueError("--ema-decay must be in [0, 1)")

    rank, world_size, local_rank = distributed_info()
    if not torch.cuda.is_available():
        raise RuntimeError("Windowed latent dynamics training requires CUDA")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world_size > 1:
        dist.init_process_group("nccl")
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)
    args.cache = args.cache.resolve()
    args.output = args.output.resolve()
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)

    index = load_sequence_index(args.cache)
    stats = load_sequence_stats(args.cache)
    with open(args.cache / "cache_spec.json", "r") as handle:
        cache_spec = json.load(handle)
    latent_spec = cache_spec["latent_specs"][args.latent_method]
    latent_count = int(latent_spec["latent_count"])
    latent_dim = int(latent_spec["latent_dim"])
    if latent_count != 1 or latent_dim != 96:
        raise ValueError(
            "The first conditional-bidirectional study is fixed to the E2 1x96 latent; "
            f"got latent_count={latent_count}, latent_dim={latent_dim}"
        )
    train_records = records_for_split(args.cache, "train")
    val_records = records_for_split(args.cache, "val")
    if args.max_episodes_per_split > 0:
        train_records = train_records[: args.max_episodes_per_split]
        val_records = val_records[: args.max_episodes_per_split]
    if len(train_records) < world_size or len(val_records) < world_size:
        raise ValueError(
            "Each DDP rank needs at least one train and validation episode; "
            f"got train={len(train_records)}, val={len(val_records)}, world_size={world_size}"
        )
    train_records = train_records[rank::world_size]
    val_records = val_records[rank::world_size]
    train_store = EpisodeWindowStore(
        train_records,
        args.latent_method,
        args.history_length,
        args.prediction_horizon,
    )
    val_store = EpisodeWindowStore(
        val_records,
        args.latent_method,
        args.history_length,
        args.prediction_horizon,
    )

    model_config = windowed_model_config(
        value_dim=latent_dim,
        num_tasks=len(cache_spec["task_names"]),
        history_length=args.history_length,
        prediction_horizon=args.prediction_horizon,
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        patch_size=args.patch_size,
        gradient_checkpointing=bool(args.gradient_checkpointing),
        num_views=int(latent_spec["shape_per_frame"][0]),
    )
    model = instantiate_windowed_model(model_config).to(device)
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        fused=True,
    )
    local_windows_per_epoch = (
        len(train_store)
        if args.windows_per_episode <= 0
        else sum(
            min(
                args.windows_per_episode,
                int((train_store.references[:, 0] == episode).sum()),
            )
            for episode in train_store.references[:, 0].unique().tolist()
        )
    )
    local_steps = math.ceil(local_windows_per_epoch / args.batch_size)
    maximum_steps = torch.tensor([local_steps], dtype=torch.long, device=device)
    if dist.is_initialized():
        dist.all_reduce(maximum_steps, op=dist.ReduceOp.MAX)
    steps_per_epoch = int(maximum_steps.item())
    target_train_steps = (
        args.max_train_steps
        if args.max_train_steps > 0
        else args.epochs * steps_per_epoch
    )
    if args.min_train_steps > target_train_steps:
        raise ValueError("--min-train-steps cannot exceed the total training budget")
    planned_epochs = math.ceil(target_train_steps / steps_per_epoch)
    learning_rate_scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: _learning_rate_multiplier(
            step, target_train_steps, args.warmup_steps
        ),
    )
    flow = WanVelocityFlow(args.flow_shift)
    distributed_model: torch.nn.Module = model
    if world_size > 1:
        distributed_model = DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
        )

    run_config = _stable_run_config(args)
    start_epoch = 1
    global_step = 0
    best_clean_nmse = float("inf")
    best_preferred_state_dict = None
    early_stopping_best_nmse = float("inf")
    validations_without_improvement = 0
    history = []
    last_path = args.output / "last.pt"
    if last_path.is_file():
        resume = torch.load(last_path, map_location="cpu", weights_only=True)
        if resume.get("run_config") == run_config:
            model.load_state_dict(resume["state_dict"])
            ema.load_state_dict(resume["ema_state_dict"])
            optimizer.load_state_dict(resume["optimizer_state_dict"])
            learning_rate_scheduler.load_state_dict(resume["scheduler_state_dict"])
            start_epoch = int(resume["epoch"]) + 1
            global_step = int(resume["global_step"])
            best_clean_nmse = float(resume["best_clean_nmse"])
            best_preferred_state_dict = resume.get("best_preferred_state_dict")
            early_stopping_best_nmse = float(
                resume.get("early_stopping_best_nmse", best_clean_nmse)
            )
            validations_without_improvement = int(
                resume.get("validations_without_improvement", 0)
            )
            history = list(resume.get("history", []))
        elif rank == 0:
            print(
                f"Ignoring incompatible checkpoint configuration: {last_path}",
                flush=True,
            )

    if rank == 0:
        print(
            json.dumps(
                {
                    "study": "conditional_bidirectional_oracle_replay",
                    "training_method": args.training_method,
                    "objective": "clean_mse" if args.training_method == "deterministic" else "velocity",
                    "action_group_mask": "group_diagonal",
                    "attention_mode": "first_frame_causal",
                    "parameters": parameter_count,
                    "model_config": model_config,
                    "world_size": world_size,
                    "dataset_train_episodes": index["totals"]["train"]["episodes"],
                    "effective_train_episodes_per_rank": len(train_records),
                    "effective_val_episodes_per_rank": len(val_records),
                    "train_windows_per_rank_per_epoch": local_windows_per_epoch,
                    "steps_per_epoch": steps_per_epoch,
                    "target_train_steps": target_train_steps,
                    "minimum_train_steps": args.min_train_steps,
                    "planned_epochs": planned_epochs,
                    "warmup_steps": args.warmup_steps,
                    "ema_decay": args.ema_decay,
                    "ema_warmup_steps": args.ema_warmup_steps,
                    "validation_interval_steps": args.val_every_steps,
                    "early_stopping_patience": args.early_stopping_patience,
                    "early_stopping_min_delta": args.early_stopping_min_delta,
                },
                indent=2,
            ),
            flush=True,
        )

    started = time.perf_counter()
    completed_epoch = start_epoch - 1
    next_validation_step = (
        (global_step // args.val_every_steps + 1) * args.val_every_steps
        if args.val_every_steps > 0
        else None
    )
    effective_ema_decay = 0.0
    stopped_early = False
    for epoch in range(start_epoch, planned_epochs + 1):
        if global_step >= target_train_steps:
            break
        model.train()
        generator = torch.Generator().manual_seed(args.seed + epoch * 1009 + rank)
        order = _sample_episode_balanced_references(
            train_store.references, args.windows_per_episode, generator
        )
        needed = steps_per_epoch * args.batch_size
        if len(order) < needed:
            order = order.repeat((math.ceil(needed / len(order)), 1))
        order = order[:needed]
        for start in range(0, needed, args.batch_size):
            if global_step >= target_train_steps:
                break
            batch = normalize_window_batch(
                train_store.batch(order[start : start + args.batch_size], device),
                stats,
                args.latent_method,
                bool(args.normalize_latents),
            )
            optimizer.zero_grad(set_to_none=True)
            if args.training_method == "deterministic":
                sigma = torch.zeros(
                    args.batch_size, device=device, dtype=batch["future"].dtype
                )
                model_input = torch.zeros_like(batch["future"])
                target = batch["future"]
            else:
                sigma = flow.sample_sigma(
                    args.batch_size, device, batch["future"].dtype
                )
                noise = torch.randn_like(batch["future"])
                model_input = flow.add_noise(batch["future"], noise, sigma)
                target = flow.training_target(batch["future"], noise)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = distributed_model(
                    model_input,
                    batch["history"],
                    sigma,
                    batch["action"],
                    batch["state"],
                    batch["task_id"],
                )
                loss = F.mse_loss(prediction.float(), target.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            learning_rate_scheduler.step()
            global_step += 1
            effective_ema_decay = _ema_update(
                ema,
                model,
                args.ema_decay,
                global_step,
                args.ema_warmup_steps,
            )
            if rank == 0 and global_step % args.log_every == 0:
                print(
                    f"method={args.training_method} epoch={epoch} step={global_step} "
                    f"loss={float(loss):.6f} lr={learning_rate_scheduler.get_last_lr()[0]:.3e} "
                    f"ema_decay={effective_ema_decay:.6f}",
                    flush=True,
                )

        completed_epoch = epoch
        reached_target = global_step >= target_train_steps
        if args.val_every_steps > 0:
            should_validate = global_step >= int(next_validation_step) or reached_target
        else:
            should_validate = epoch % args.val_every == 0 or reached_target
        if should_validate:
            raw_validation = evaluate_model(
                model,
                val_store,
                stats,
                args.latent_method,
                bool(args.normalize_latents),
                args.training_method,
                flow,
                args.eval_batch_size,
                device,
                args.max_val_windows_per_rank,
            )
            ema_validation = evaluate_model(
                ema,
                val_store,
                stats,
                args.latent_method,
                bool(args.normalize_latents),
                args.training_method,
                flow,
                args.eval_batch_size,
                device,
                args.max_val_windows_per_rank,
            )
            raw_nmse = raw_validation["clean_nmse_at_random_noise"]
            ema_nmse = ema_validation["clean_nmse_at_random_noise"]
            if raw_nmse <= ema_nmse:
                preferred_state_dict = "state_dict"
                selected_validation = raw_validation
            else:
                preferred_state_dict = "ema_state_dict"
                selected_validation = ema_validation
            clean_nmse = selected_validation["clean_nmse_at_random_noise"]
            is_best = clean_nmse < best_clean_nmse
            if is_best:
                best_clean_nmse = clean_nmse
                best_preferred_state_dict = preferred_state_dict
            if clean_nmse < early_stopping_best_nmse - args.early_stopping_min_delta:
                early_stopping_best_nmse = clean_nmse
                validations_without_improvement = 0
            else:
                validations_without_improvement += 1
            stopped_early = (
                args.early_stopping_patience > 0
                and global_step >= args.min_train_steps
                and validations_without_improvement >= args.early_stopping_patience
            )
            validation = {
                **selected_validation,
                "epoch": epoch,
                "global_step": global_step,
                "preferred_state_dict": preferred_state_dict,
                "raw": raw_validation,
                "ema": ema_validation,
                "validations_without_improvement": validations_without_improvement,
                "early_stop_requested": stopped_early,
            }
            history.append(validation)
            if rank == 0:
                print("validation=" + json.dumps(validation, sort_keys=True), flush=True)
                payload = {
                    "version": WINDOWED_DYNAMICS_CHECKPOINT_VERSION,
                    "run_config": run_config,
                    "model_config": model_config,
                    "latent_method": args.latent_method,
                    "training_method": args.training_method,
                    "objective": "clean" if args.training_method == "deterministic" else "velocity",
                    "action_group_mask": "group_diagonal",
                    "normalize_latents": bool(args.normalize_latents),
                    "flow_shift": args.flow_shift,
                    "preferred_state_dict": preferred_state_dict,
                    "best_preferred_state_dict": best_preferred_state_dict,
                    "cache_spec_sha256": sha256_file(args.cache / "cache_spec.json"),
                    "state_dict": {
                        key: value.detach().cpu() for key, value in model.state_dict().items()
                    },
                    "ema_state_dict": {
                        key: value.detach().cpu() for key, value in ema.state_dict().items()
                    },
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": learning_rate_scheduler.state_dict(),
                    "epoch": epoch,
                    "global_step": global_step,
                    "target_train_steps": target_train_steps,
                    "best_clean_nmse": best_clean_nmse,
                    "early_stopping_best_nmse": early_stopping_best_nmse,
                    "validations_without_improvement": validations_without_improvement,
                    "completion_reason": (
                        "early_stopping"
                        if stopped_early
                        else "target_steps"
                        if reached_target
                        else None
                    ),
                    "validation": validation,
                    "history": history,
                }
                atomic_torch_save(payload, last_path)
                if is_best:
                    best_payload = dict(payload)
                    best_payload.pop("optimizer_state_dict")
                    best_payload.pop("scheduler_state_dict")
                    atomic_torch_save(best_payload, args.output / "best.pt")
            if dist.is_initialized():
                dist.barrier()
            if args.val_every_steps > 0:
                while int(next_validation_step) <= global_step:
                    next_validation_step += args.val_every_steps

        if reached_target or stopped_early:
            break

    peak = torch.tensor(
        [torch.cuda.max_memory_allocated(device) / 2**30],
        dtype=torch.float64,
        device=device,
    )
    if dist.is_initialized():
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    if rank == 0:
        report = {
            "version": WINDOWED_DYNAMICS_CHECKPOINT_VERSION,
            "training_method": args.training_method,
            "objective": "clean" if args.training_method == "deterministic" else "velocity",
            "action_group_mask": "group_diagonal",
            "model_config": model_config,
            "parameters": parameter_count,
            "epochs": completed_epoch,
            "planned_epochs": planned_epochs,
            "global_step": global_step,
            "target_train_steps": target_train_steps,
            "minimum_train_steps": args.min_train_steps,
            "completed": global_step >= target_train_steps or stopped_early,
            "completion_reason": "early_stopping" if stopped_early else "target_steps",
            "best_clean_nmse": best_clean_nmse,
            "best_preferred_state_dict": best_preferred_state_dict,
            "history": history,
            "world_size": world_size,
            "run_config": run_config,
            "peak_memory_allocated_gib": float(peak.cpu()),
            "elapsed_seconds": time.perf_counter() - started,
        }
        atomic_json_dump(report, args.output / "metrics.json")
        print(json.dumps(report, indent=2), flush=True)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
