"""DDP training for deterministic and diffusion latent transition models."""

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

from latent_dynamics_common import (  # noqa: E402
    DYNAMICS_CHECKPOINT_VERSION,
    LATENT_METHODS,
    TRAIN_METHODS,
    VPredictionSchedule,
    atomic_json_dump,
    atomic_torch_save,
    distributed_info,
    instantiate_model,
    load_sequence_index,
    load_sequence_stats,
    model_config,
    normalize,
    pack_latents,
    records_for_split,
    sha256_file,
)


class EpisodeTransitionStore:
    """Preload one rank's episode shards and expose transition batches."""

    def __init__(self, records: list[dict], latent_method: str) -> None:
        self.episodes = []
        references = []
        for record_index, record in enumerate(records):
            payload = torch.load(record["absolute_path"], map_location="cpu", weights_only=True)
            cached = payload["latents"][latent_method]
            latent_count = 4 if cached.ndim == 5 else 1
            latents = pack_latents(cached, latent_count).contiguous()
            episode = {
                "latents": latents,
                "actions": payload["actions"].float().contiguous(),
                "states": payload["states"].float().contiguous(),
                "task_id": int(record["task_id"]),
                "record": record,
            }
            self.episodes.append(episode)
            references.extend((record_index, frame) for frame in range(len(latents) - 1))
        if not references:
            raise ValueError("Transition store is empty")
        self.references = torch.tensor(references, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.references)

    def batch(self, references: torch.Tensor, device: torch.device) -> dict[str, torch.Tensor]:
        current, target, action, state, task_id = [], [], [], [], []
        for record_index, frame in references.tolist():
            episode = self.episodes[record_index]
            current.append(episode["latents"][frame])
            target.append(episode["latents"][frame + 1])
            action.append(episode["actions"][frame])
            state.append(episode["states"][frame])
            task_id.append(episode["task_id"])
        return {
            "current": torch.stack(current).to(device=device, non_blocking=True),
            "target": torch.stack(target).to(device=device, non_blocking=True),
            "action": torch.stack(action).to(device=device, non_blocking=True),
            "state": torch.stack(state).to(device=device, non_blocking=True),
            "task_id": torch.tensor(task_id, dtype=torch.long, device=device),
        }


def _normalized_batch(batch: dict, stats: dict, latent_method: str, normalize_latents: bool) -> dict:
    result = dict(batch)
    if normalize_latents:
        result["current"] = normalize(batch["current"].float(), stats, latent_method)
        result["target"] = normalize(batch["target"].float(), stats, latent_method)
    else:
        result["current"] = batch["current"].float()
        result["target"] = batch["target"].float()
    result["action"] = normalize(batch["action"], stats, "action")
    result["state"] = normalize(batch["state"], stats, "state")
    return result


def _ema_update(ema: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ema_parameter, parameter in zip(ema.parameters(), model.parameters()):
            ema_parameter.lerp_(parameter.detach(), 1.0 - decay)
        for ema_buffer, buffer in zip(ema.buffers(), model.buffers()):
            ema_buffer.copy_(buffer)


def _run_config(args: argparse.Namespace) -> dict:
    """Return a weights-only-safe, stable representation for resume checks."""
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


@torch.no_grad()
def evaluate_objective(
    model: torch.nn.Module,
    store: EpisodeTransitionStore,
    stats: dict,
    latent_method: str,
    normalize_latents: bool,
    training_method: str,
    schedule: VPredictionSchedule,
    batch_size: int,
    device: torch.device,
) -> dict:
    model.eval()
    # SSE/count, clean cosine sum/count, then per-SNR-bin SSE/count.
    metrics = torch.zeros(10, dtype=torch.float64, device=device)
    generator = torch.Generator(device=device).manual_seed(9173)
    for start in range(0, len(store), batch_size):
        refs = store.references[start : start + batch_size]
        batch = _normalized_batch(store.batch(refs, device), stats, latent_method, normalize_latents)
        if training_method == "deterministic":
            timesteps = torch.zeros(len(refs), dtype=torch.long, device=device)
            prediction = model(
                torch.zeros_like(batch["current"]),
                batch["current"],
                timesteps,
                batch["action"],
                batch["state"],
                batch["task_id"],
                True,
            )
            clean_prediction = prediction
            objective_target = batch["target"]
            objective_prediction = prediction
            bins = torch.ones(len(refs), dtype=torch.long, device=device)
        else:
            timesteps = torch.randint(
                0,
                schedule.steps,
                (len(refs),),
                generator=generator,
                device=device,
            )
            noise = torch.randn(
                batch["target"].shape,
                generator=generator,
                device=device,
                dtype=batch["target"].dtype,
            )
            noisy, velocity = schedule.noisy_and_velocity(batch["target"], timesteps, noise)
            use_action = training_method != "diffusion_no_action"
            objective_prediction = model(
                noisy,
                batch["current"],
                timesteps,
                batch["action"],
                batch["state"],
                batch["task_id"],
                use_action,
            )
            objective_target = velocity
            clean_prediction = schedule.clean_from_velocity(noisy, objective_prediction, timesteps)
            fraction = timesteps.float() / max(schedule.steps - 1, 1)
            bins = torch.where(fraction < 1 / 3, 0, torch.where(fraction < 2 / 3, 1, 2))
        error = objective_prediction.double() - objective_target.double()
        metrics[0] += error.square().sum()
        metrics[1] += error.numel()
        cosine = F.cosine_similarity(clean_prediction.float(), batch["target"].float(), dim=-1)
        metrics[2] += cosine.double().sum()
        metrics[3] += cosine.numel()
        for bin_index in range(3):
            selected = bins == bin_index
            if selected.any():
                bin_error = error[selected]
                metrics[4 + 2 * bin_index] += bin_error.square().sum()
                metrics[5 + 2 * bin_index] += bin_error.numel()
    if dist.is_initialized():
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
    values = metrics.cpu()
    return {
        "objective_mse": float(values[0] / values[1].clamp_min(1.0)),
        "clean_cosine_at_random_noise": float(values[2] / values[3].clamp_min(1.0)),
        "objective_mse_by_noise_third": {
            label: float(values[4 + 2 * index] / values[5 + 2 * index].clamp_min(1.0))
            for index, label in enumerate(("low", "mid", "high"))
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--latent-method", choices=LATENT_METHODS, required=True)
    parser.add_argument("--training-method", choices=TRAIN_METHODS, required=True)
    parser.add_argument("--seed", type=int, default=3047)
    parser.add_argument("--normalize-latents", type=int, choices=(0, 1), default=1)
    parser.add_argument("--hidden-dim", type=int, default=384)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--num-heads", type=int, default=6)
    parser.add_argument("--diffusion-steps", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--max-train-transitions-per-rank", type=int, default=0)
    parser.add_argument("--max-val-transitions-per-rank", type=int, default=0)
    args = parser.parse_args()

    rank, world_size, local_rank = distributed_info()
    if not torch.cuda.is_available():
        raise RuntimeError("Latent dynamics training requires CUDA")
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
    value_dim = latent_count * latent_dim
    train_records = records_for_split(args.cache, "train")[rank::world_size]
    val_records = records_for_split(args.cache, "val")[rank::world_size]
    train_store = EpisodeTransitionStore(train_records, args.latent_method)
    val_store = EpisodeTransitionStore(val_records, args.latent_method)
    if args.max_train_transitions_per_rank > 0:
        train_store.references = train_store.references[: args.max_train_transitions_per_rank]
    if args.max_val_transitions_per_rank > 0:
        val_store.references = val_store.references[: args.max_val_transitions_per_rank]
    local_count = torch.tensor([len(train_store)], dtype=torch.long, device=device)
    if dist.is_initialized():
        dist.all_reduce(local_count, op=dist.ReduceOp.MAX)
    max_transitions = int(local_count.item())
    steps_per_epoch = math.ceil(max_transitions / args.batch_size)

    config = model_config(
        value_dim=value_dim,
        num_tasks=len(cache_spec["task_names"]),
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        num_views=int(latent_spec["shape_per_frame"][0]),
        tokens_per_view=int(latent_spec["shape_per_frame"][-2]),
    )
    run_config = _run_config(args)
    model = instantiate_model(config).to(device)
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        fused=True,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(args.epochs * steps_per_epoch, 1),
    )
    start_epoch = 1
    global_step = 0
    best = float("inf")
    last_path = args.output / "last.pt"
    if last_path.is_file():
        resume = torch.load(last_path, map_location="cpu", weights_only=True)
        if resume.get("run_config") == run_config:
            model.load_state_dict(resume["state_dict"])
            ema.load_state_dict(resume["ema_state_dict"])
            optimizer.load_state_dict(resume["optimizer_state_dict"])
            scheduler.load_state_dict(resume["scheduler_state_dict"])
            start_epoch = int(resume["epoch"]) + 1
            global_step = int(resume["global_step"])
            best = float(resume["best_objective_mse"])
    distributed_model = model
    if world_size > 1:
        distributed_model = DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
            find_unused_parameters=args.training_method == "diffusion_no_action",
        )
    schedule = VPredictionSchedule(args.diffusion_steps, device)
    history = []
    started = time.perf_counter()
    if rank == 0:
        print(
            json.dumps(
                {
                    "latent_method": args.latent_method,
                    "training_method": args.training_method,
                    "latent_count": latent_count,
                    "value_dim": value_dim,
                    "parameters": sum(parameter.numel() for parameter in model.parameters()),
                    "world_size": world_size,
                    "train_transitions": index["totals"]["train"]["transitions"],
                    "effective_train_transitions_per_rank": len(train_store),
                    "effective_val_transitions_per_rank": len(val_store),
                    "steps_per_epoch_per_rank": steps_per_epoch,
                    "epochs": args.epochs,
                },
                indent=2,
            ),
            flush=True,
        )

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        generator = torch.Generator().manual_seed(args.seed + epoch * 1009 + rank)
        order = train_store.references[torch.randperm(len(train_store), generator=generator)]
        needed = steps_per_epoch * args.batch_size
        if len(order) < needed:
            repeats = math.ceil(needed / len(order))
            order = order.repeat((repeats, 1))
        order = order[:needed]
        for start in range(0, needed, args.batch_size):
            batch = _normalized_batch(
                train_store.batch(order[start : start + args.batch_size], device),
                stats,
                args.latent_method,
                bool(args.normalize_latents),
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if args.training_method == "deterministic":
                    timesteps = torch.zeros(args.batch_size, dtype=torch.long, device=device)
                    prediction = distributed_model(
                        torch.zeros_like(batch["current"]),
                        batch["current"],
                        timesteps,
                        batch["action"],
                        batch["state"],
                        batch["task_id"],
                        True,
                    )
                    mse = F.mse_loss(prediction.float(), batch["target"].float())
                    cosine_loss = 1.0 - F.cosine_similarity(
                        prediction.float(), batch["target"].float(), dim=-1
                    ).mean()
                    loss = mse + 0.1 * cosine_loss
                else:
                    timesteps = torch.randint(0, schedule.steps, (args.batch_size,), device=device)
                    noise = torch.randn_like(batch["target"])
                    noisy, velocity = schedule.noisy_and_velocity(batch["target"], timesteps, noise)
                    prediction = distributed_model(
                        noisy,
                        batch["current"],
                        timesteps,
                        batch["action"],
                        batch["state"],
                        batch["task_id"],
                        args.training_method != "diffusion_no_action",
                    )
                    mse = F.mse_loss(prediction.float(), velocity.float())
                    cosine_loss = mse.new_zeros(())
                    loss = mse
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            _ema_update(ema, model, args.ema_decay)
            global_step += 1
            if rank == 0 and global_step % args.log_every == 0:
                print(
                    f"epoch={epoch} step={global_step} loss={float(loss):.6f} "
                    f"mse={float(mse):.6f} cosine_loss={float(cosine_loss):.6f} "
                    f"lr={scheduler.get_last_lr()[0]:.3e}",
                    flush=True,
                )
        if epoch % args.val_every == 0 or epoch == args.epochs:
            validation = evaluate_objective(
                ema,
                val_store,
                stats,
                args.latent_method,
                bool(args.normalize_latents),
                args.training_method,
                schedule,
                args.eval_batch_size,
                device,
            )
            validation.update({"epoch": epoch, "global_step": global_step})
            history.append(validation)
            if rank == 0:
                print("validation=" + json.dumps(validation, sort_keys=True), flush=True)
                payload = {
                    "version": DYNAMICS_CHECKPOINT_VERSION,
                    "run_config": run_config,
                    "model_config": config,
                    "latent_method": args.latent_method,
                    "training_method": args.training_method,
                    "latent_count": latent_count,
                    "latent_dim": latent_dim,
                    "normalize_latents": bool(args.normalize_latents),
                    "diffusion_steps": args.diffusion_steps,
                    "cache_spec_sha256": sha256_file(args.cache / "cache_spec.json"),
                    "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                    "ema_state_dict": {key: value.detach().cpu() for key, value in ema.state_dict().items()},
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "epoch": epoch,
                    "global_step": global_step,
                    "best_objective_mse": min(best, validation["objective_mse"]),
                    "validation": validation,
                }
                atomic_torch_save(payload, last_path)
                if validation["objective_mse"] < best:
                    best = validation["objective_mse"]
                    best_payload = dict(payload)
                    best_payload.pop("optimizer_state_dict")
                    best_payload.pop("scheduler_state_dict")
                    atomic_torch_save(best_payload, args.output / "best.pt")
            if dist.is_initialized():
                dist.barrier()

    peak = torch.tensor(
        [torch.cuda.max_memory_allocated(device) / 2**30],
        dtype=torch.float64,
        device=device,
    )
    if dist.is_initialized():
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    if rank == 0:
        report = {
            "version": DYNAMICS_CHECKPOINT_VERSION,
            "latent_method": args.latent_method,
            "training_method": args.training_method,
            "seed": args.seed,
            "normalize_latents": bool(args.normalize_latents),
            "model_config": config,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "world_size": world_size,
            "epochs": args.epochs,
            "global_step": global_step,
            "elapsed_seconds": time.perf_counter() - started,
            "peak_memory_allocated_gib": float(peak.cpu()),
            "best_objective_mse": best,
            "history": history,
        }
        atomic_json_dump(report, args.output / "metrics.json")
        print(json.dumps(report, indent=2), flush=True)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
