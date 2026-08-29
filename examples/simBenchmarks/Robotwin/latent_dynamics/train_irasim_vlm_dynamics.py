"""Eight-GPU training for the IRASim-style Qwen-latent world model."""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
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

from irasim_vlm_dynamics_common import (  # noqa: E402
    IRASIM_VLM_CHECKPOINT_VERSION,
    QwenLanguageBank,
    VariableHorizonEpisodeStore,
    WanVelocityFlowV3,
    atomic_json_dump,
    atomic_torch_save,
    distributed_info,
    instantiate_irasim_vlm_model,
    irasim_vlm_model_config,
    load_sequence_index,
    load_sequence_stats,
    normalize_irasim_vlm_batch,
    parse_float_tuple,
    parse_int_tuple,
    records_for_split,
    sha256_file,
)


def _learning_rate_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    warmup_steps = min(max(int(warmup_steps), 0), max(total_steps - 1, 0))
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = min(
        max((step - warmup_steps) / max(total_steps - warmup_steps, 1), 0.0),
        1.0,
    )
    return 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def _ema_update(ema: torch.nn.Module, model: torch.nn.Module, decay: float, step: int, warmup: int) -> float:
    effective_decay = 0.0 if step <= warmup else float(decay)
    for ema_parameter, parameter in zip(ema.parameters(), model.parameters()):
        ema_parameter.lerp_(parameter.detach(), 1.0 - effective_decay)
    for ema_buffer, buffer in zip(ema.buffers(), model.buffers()):
        ema_buffer.copy_(buffer)
    return effective_decay


def _masked_sums(
    prediction: torch.Tensor,
    target: torch.Tensor,
    future_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    mask = future_mask[:, :, None, None, None, None].to(prediction.dtype)
    squared = (prediction.float() - target.float()).square() * mask
    elements_per_frame = math.prod(prediction.shape[2:])
    count = future_mask.sum(dtype=torch.float64) * elements_per_frame
    return squared.double().sum(), count


def _masked_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    future_mask: torch.Tensor,
) -> torch.Tensor:
    squared_sum, count = _masked_sums(prediction, target, future_mask)
    return (squared_sum / count.clamp_min(1.0)).float()


def _masked_cosine_sums(
    prediction: torch.Tensor,
    target: torch.Tensor,
    future_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cosine = F.cosine_similarity(prediction.float(), target.float(), dim=-1)
    mask = future_mask[:, :, None, None, None].expand_as(cosine)
    return (cosine.double() * mask).sum(), mask.sum(dtype=torch.float64)


def _clean_prediction(
    noisy: torch.Tensor,
    velocity: torch.Tensor,
    sigma: torch.Tensor,
) -> torch.Tensor:
    aligned = sigma.reshape(len(sigma), 1, 1, 1, 1, 1)
    return noisy - aligned * velocity


def _reduce_metrics(metrics: torch.Tensor) -> torch.Tensor:
    if dist.is_initialized():
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
    return metrics.cpu()


@torch.no_grad()
def evaluate_denoising(
    model: torch.nn.Module,
    store: VariableHorizonEpisodeStore,
    language_bank: QwenLanguageBank,
    stats: dict,
    latent_method: str,
    normalize_latents: bool,
    flow: WanVelocityFlowV3,
    horizons: tuple[int, ...],
    batch_size: int,
    max_windows_per_horizon: int,
    windows_per_episode: int,
    device: torch.device,
) -> dict:
    model.eval()
    report = {}
    for horizon in horizons:
        references = store.validation_references(
            horizon,
            max_per_episode=windows_per_episode,
            max_total=max_windows_per_horizon,
        )
        # objective SSE/count, x0 SSE/energy, cosine sum/count, windows
        metrics = torch.zeros(7, dtype=torch.float64, device=device)
        metrics[6] = len(references)
        generator = torch.Generator(device=device).manual_seed(91_731 + horizon)
        for start in range(0, len(references), batch_size):
            refs = references[start : start + batch_size]
            batch = normalize_irasim_vlm_batch(
                store.batch(refs, horizon, device),
                stats,
                latent_method,
                normalize_latents,
            )
            language, language_mask = language_bank.batch(batch["task_id"], device)
            sigma = flow.sample_sigma(
                len(refs), device, batch["future"].dtype, generator=generator
            )
            noise = torch.randn(
                batch["future"].shape,
                device=device,
                dtype=batch["future"].dtype,
                generator=generator,
            )
            noisy = flow.add_noise(batch["future"], noise, sigma)
            target = flow.training_target(batch["future"], noise)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                velocity = model(
                    noisy,
                    batch["history"],
                    batch["memory"],
                    sigma,
                    batch["pose"],
                    language,
                    language_mask,
                    batch["memory_mask"],
                    batch["future_mask"],
                    batch["frame_positions"],
                )
            clean = _clean_prediction(noisy, velocity, sigma)
            objective_sse, objective_count = _masked_sums(
                velocity, target, batch["future_mask"]
            )
            clean_sse, _ = _masked_sums(clean, batch["future"], batch["future_mask"])
            valid = batch["future_mask"][:, :, None, None, None, None]
            energy = (batch["future"].double().square() * valid).sum()
            cosine_sum, cosine_count = _masked_cosine_sums(
                clean, batch["future"], batch["future_mask"]
            )
            metrics[0] += objective_sse
            metrics[1] += objective_count
            metrics[2] += clean_sse
            metrics[3] += energy
            metrics[4] += cosine_sum
            metrics[5] += cosine_count
        metrics = _reduce_metrics(metrics)
        report[str(horizon)] = {
            "objective_mse": float(metrics[0] / metrics[1].clamp_min(1.0)),
            "clean_nmse_at_random_noise": float(metrics[2] / metrics[3].clamp_min(1.0e-12)),
            "clean_cosine_at_random_noise": float(metrics[4] / metrics[5].clamp_min(1.0)),
            "windows": int(metrics[6]),
        }
    report["mean_clean_nmse"] = sum(
        report[str(horizon)]["clean_nmse_at_random_noise"] for horizon in horizons
    ) / len(horizons)
    return report


@torch.no_grad()
def evaluate_sampling(
    model: torch.nn.Module,
    store: VariableHorizonEpisodeStore,
    language_bank: QwenLanguageBank,
    stats: dict,
    latent_method: str,
    normalize_latents: bool,
    flow: WanVelocityFlowV3,
    horizons: tuple[int, ...],
    sampling_steps: int,
    windows_per_horizon: int,
    device: torch.device,
) -> dict:
    model.eval()
    report = {}
    for horizon in horizons:
        references = store.validation_references(
            horizon, max_per_episode=1, max_total=windows_per_horizon
        )
        batch = normalize_irasim_vlm_batch(
            store.batch(references, horizon, device),
            stats,
            latent_method,
            normalize_latents,
        )
        language, language_mask = language_bank.batch(batch["task_id"], device)
        generated = flow.sample(
            model,
            batch,
            language,
            language_mask,
            sampling_steps=sampling_steps,
        )
        sse, _ = _masked_sums(generated, batch["future"], batch["future_mask"])
        valid = batch["future_mask"][:, :, None, None, None, None]
        energy = (batch["future"].double().square() * valid).sum()
        metrics = _reduce_metrics(torch.stack((sse, energy)))
        report[str(horizon)] = {
            "sample_nmse": float(metrics[0] / metrics[1].clamp_min(1.0e-12)),
            "windows": int(len(references) * (dist.get_world_size() if dist.is_initialized() else 1)),
        }
    return report


def _flatten_validation(prefix: str, report: dict, horizons: tuple[int, ...]) -> dict[str, float]:
    values = {f"{prefix}/mean_clean_nmse": float(report["mean_clean_nmse"])}
    for horizon in horizons:
        row = report[str(horizon)]
        values[f"{prefix}/objective_mse_k{horizon}"] = float(row["objective_mse"])
        values[f"{prefix}/clean_nmse_k{horizon}"] = float(row["clean_nmse_at_random_noise"])
        values[f"{prefix}/clean_cosine_k{horizon}"] = float(row["clean_cosine_at_random_noise"])
    return values


def _init_wandb(args: argparse.Namespace, config: dict, rank: int):
    if rank != 0 or args.wandb_mode == "disabled":
        return None
    if args.wandb_mode == "online" and not os.environ.get("WANDB_API_KEY"):
        raise RuntimeError(
            "WANDB_MODE=online requires WANDB_API_KEY in the process environment; "
            "the key is intentionally never read from a file or command-line argument"
        )
    import wandb

    run_id_path = args.output / "wandb_run.json"
    if run_id_path.is_file():
        with open(run_id_path, "r") as handle:
            run_id = str(json.load(handle)["id"])
    else:
        run_id = wandb.util.generate_id()
        atomic_json_dump({"id": run_id}, run_id_path)
    return wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity or None,
        name=args.wandb_run_name or args.output.name,
        id=run_id,
        dir=str(args.output),
        mode=args.wandb_mode,
        config=config,
        resume="allow",
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--language-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--latent-method", default="symmetric_qwen")
    parser.add_argument("--seed", type=int, default=3047)
    parser.add_argument("--normalize-latents", type=int, choices=(0, 1), default=1)
    parser.add_argument("--history-length", type=int, default=4)
    parser.add_argument("--memory-length", type=int, default=4)
    parser.add_argument("--frame-stride", type=int, default=5)
    parser.add_argument("--memory-stride", type=int, default=10)
    parser.add_argument("--horizons", default="8,16,24,32")
    parser.add_argument("--horizon-weights", default="1,1,1,1")
    parser.add_argument("--hidden-dim", type=int, default=768)
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--num-heads", type=int, default=12)
    parser.add_argument("--pose-dropout", type=float, default=0.1)
    parser.add_argument("--language-dropout", type=float, default=0.1)
    parser.add_argument("--gradient-checkpointing", type=int, choices=(0, 1), default=1)
    parser.add_argument("--flow-shift", type=float, default=5.0)
    parser.add_argument("--max-train-steps", type=int, default=100_000)
    parser.add_argument("--warmup-steps", type=int, default=2_000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=0.1)
    parser.add_argument("--ema-decay", type=float, default=0.9999)
    parser.add_argument("--ema-warmup-steps", type=int, default=1_000)
    parser.add_argument("--log-every-steps", type=int, default=10)
    parser.add_argument("--val-every-steps", type=int, default=1_000)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--val-windows-per-episode", type=int, default=1)
    parser.add_argument("--max-val-windows-per-horizon", type=int, default=64)
    parser.add_argument("--sample-every-steps", type=int, default=5_000)
    parser.add_argument("--sampling-steps", type=int, default=20)
    parser.add_argument("--sample-windows-per-horizon", type=int, default=2)
    parser.add_argument("--lru-episodes", type=int, default=8)
    parser.add_argument("--verify-action-equals-state", type=int, choices=(0, 1), default=1)
    parser.add_argument("--max-episodes-per-split", type=int, default=0)
    parser.add_argument(
        "--wandb-mode",
        choices=("online", "offline", "disabled"),
        default=os.environ.get("WANDB_MODE", "online"),
    )
    parser.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", "tokenworld-vlm-world-model"))
    parser.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY", ""))
    parser.add_argument("--wandb-run-name", default=os.environ.get("WANDB_RUN_NAME", ""))
    args = parser.parse_args()
    args.horizons = parse_int_tuple(args.horizons)
    args.horizon_weights = parse_float_tuple(args.horizon_weights, len(args.horizons))
    if args.max_train_steps < 1 or args.batch_size < 1 or args.gradient_accumulation_steps < 1:
        raise ValueError("training steps, batch size, and gradient accumulation must be positive")
    if args.val_every_steps < 1 or args.log_every_steps < 1:
        raise ValueError("logging and validation intervals must be positive")
    return args


def main() -> None:
    args = _parse_args()
    rank, world_size, local_rank = distributed_info()
    if not torch.cuda.is_available():
        raise RuntimeError("IRASim VLM dynamics training requires CUDA")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world_size > 1:
        dist.init_process_group("nccl")
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)
    args.cache = args.cache.resolve()
    args.language_cache = args.language_cache.resolve()
    args.output = args.output.resolve()
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    index = load_sequence_index(args.cache)
    stats = load_sequence_stats(args.cache)
    with open(args.cache / "cache_spec.json", "r") as handle:
        cache_spec = json.load(handle)
    latent_spec = cache_spec["latent_specs"][args.latent_method]
    if int(latent_spec["latent_count"]) != 1 or int(latent_spec["latent_dim"]) != 96:
        raise ValueError(
            "The formal VLM world model requires one 96-D latent per Qwen spatial token"
        )
    task_names = list(cache_spec["task_names"])
    language_bank = QwenLanguageBank(args.language_cache, task_names)
    train_records = records_for_split(args.cache, "train")
    val_records = records_for_split(args.cache, "val")
    if args.max_episodes_per_split > 0:
        train_records = train_records[: args.max_episodes_per_split]
        val_records = val_records[: args.max_episodes_per_split]
    train_records = train_records[rank::world_size]
    val_records = val_records[rank::world_size]
    if not train_records or not val_records:
        raise ValueError("Each DDP rank needs train and validation episodes")

    store_kwargs = {
        "latent_method": args.latent_method,
        "history_length": args.history_length,
        "memory_length": args.memory_length,
        "horizons": args.horizons,
        "frame_stride": args.frame_stride,
        "memory_stride": args.memory_stride,
        "grid_height": 9,
        "grid_width": 12,
        "lru_episodes": args.lru_episodes,
        "verify_action_equals_state": bool(args.verify_action_equals_state),
    }
    train_store = VariableHorizonEpisodeStore(train_records, **store_kwargs)
    val_store = VariableHorizonEpisodeStore(val_records, **store_kwargs)
    model_config = irasim_vlm_model_config(
        value_dim=int(latent_spec["latent_dim"]),
        language_dim=language_bank.feature_dim,
        num_views=int(latent_spec["shape_per_frame"][0]),
        memory_length=args.memory_length,
        history_length=args.history_length,
        max_prediction_horizon=max(args.horizons),
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        pose_dropout=args.pose_dropout,
        language_dropout=args.language_dropout,
        gradient_checkpointing=bool(args.gradient_checkpointing),
    )
    model = instantiate_irasim_vlm_model(model_config).to(device)
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        fused=True,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: _learning_rate_multiplier(
            step, args.max_train_steps, args.warmup_steps
        ),
    )
    flow = WanVelocityFlowV3(args.flow_shift)
    distributed_model: torch.nn.Module = model
    if world_size > 1:
        distributed_model = DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
        )

    run_config = {
        key: (
            list(value)
            if isinstance(value, tuple)
            else str(value)
            if isinstance(value, Path)
            else value
        )
        for key, value in vars(args).items()
    }
    metadata = {
        "architecture": "irasim_style_factorized_vlm_latent_dit",
        "representation": args.latent_method,
        "no_patchify": True,
        "pose_contract": "observation.state[t] conditions vision_latent[t]; state is not predicted",
        "language_contract": "Qwen native tokenizer + frozen Qwen input-token embeddings",
        "model_config": model_config,
        "parameters": parameter_count,
        "world_size": world_size,
        "effective_global_batch": args.batch_size * world_size * args.gradient_accumulation_steps,
        "cache_spec_sha256": sha256_file(args.cache / "cache_spec.json"),
        "language_cache_sha256": sha256_file(args.language_cache),
        "train_windows": {str(k): train_store.window_count(k) for k in args.horizons},
        "val_windows": {str(k): val_store.window_count(k) for k in args.horizons},
        "run_config": run_config,
    }
    data_generator = torch.Generator().manual_seed(args.seed * 101 + rank)
    horizon_generator = torch.Generator().manual_seed(args.seed * 307)
    run_horizon_counts = torch.zeros(
        len(args.horizons), dtype=torch.float64, device=device
    )
    global_step = 0
    best_nmse = float("inf")
    best_weight_source = "ema"
    elapsed_before_resume = 0.0
    peak_memory_before_resume = 0.0
    last_log_values: dict[str, float] = {}
    last_path = args.output / "last.pt"
    if last_path.is_file():
        resume = torch.load(last_path, map_location="cpu", weights_only=True)
        if resume.get("model_config") != model_config:
            raise ValueError(f"Incompatible existing checkpoint: {last_path}")
        if resume.get("run_config") != run_config:
            raise ValueError(
                f"Existing checkpoint was created with a different run configuration: "
                f"{last_path}. Use a new output directory rather than silently changing "
                "a resumed experiment."
            )
        model.load_state_dict(resume["state_dict"])
        ema.load_state_dict(resume["ema_state_dict"])
        optimizer.load_state_dict(resume["optimizer_state_dict"])
        scheduler.load_state_dict(resume["scheduler_state_dict"])
        global_step = int(resume["global_step"])
        best_nmse = float(resume["best_nmse"])
        best_weight_source = str(resume.get("best_weight_source", "ema"))
        elapsed_before_resume = float(resume.get("elapsed_seconds", 0.0))
        peak_memory_before_resume = float(resume.get("peak_memory_gib", 0.0))
        last_log_values = dict(resume.get("last_train_metrics", {}))
        rank_states = resume.get("rank_training_states")
        if rank_states is not None:
            if len(rank_states) != world_size:
                raise ValueError(
                    "Checkpoint world size differs from this run; exact stochastic resume "
                    "requires the same number of DDP ranks"
                )
            rank_state = rank_states[rank]
            data_generator.set_state(rank_state["data_generator_state"])
            horizon_generator.set_state(rank_state["horizon_generator_state"])
            torch.set_rng_state(rank_state["torch_rng_state"])
            torch.cuda.set_rng_state(rank_state["cuda_rng_state"], device=device)
            run_horizon_counts.copy_(rank_state["run_horizon_counts"].to(device))
        elif rank == 0:
            print(
                "Warning: legacy checkpoint has no per-rank RNG state; model and optimizer "
                "resume is valid but the future sample stream will restart from the seed.",
                flush=True,
            )
        if rank == 0:
            print(f"Resumed {last_path} at optimizer step {global_step}", flush=True)

    if rank == 0:
        atomic_json_dump(metadata, args.output / "run_config.json")
        print(json.dumps(metadata, indent=2), flush=True)
    wandb_run = _init_wandb(args, metadata, rank)
    horizon_probabilities = torch.tensor(args.horizon_weights, dtype=torch.float32)
    started = time.perf_counter()
    last_log_time = started
    while global_step < args.max_train_steps:
        model.train()
        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = torch.zeros((), dtype=torch.float64, device=device)
        accumulated_x0_sse = torch.zeros((), dtype=torch.float64, device=device)
        accumulated_x0_energy = torch.zeros((), dtype=torch.float64, device=device)
        horizon_counts = torch.zeros(len(args.horizons), dtype=torch.float64, device=device)
        sigma_bin_sums = torch.zeros(4, dtype=torch.float64, device=device)
        sigma_bin_counts = torch.zeros(4, dtype=torch.float64, device=device)
        for micro_step in range(args.gradient_accumulation_steps):
            horizon_index = int(
                torch.multinomial(
                    horizon_probabilities, 1, generator=horizon_generator
                ).item()
            )
            horizon = args.horizons[horizon_index]
            references = train_store.sample_references(
                horizon, args.batch_size, data_generator
            )
            batch = normalize_irasim_vlm_batch(
                train_store.batch(references, horizon, device),
                stats,
                args.latent_method,
                bool(args.normalize_latents),
            )
            language, language_mask = language_bank.batch(batch["task_id"], device)
            sigma = flow.sample_sigma(
                args.batch_size, device, batch["future"].dtype
            )
            noise = torch.randn_like(batch["future"])
            noisy = flow.add_noise(batch["future"], noise, sigma)
            target = flow.training_target(batch["future"], noise)
            synchronization = (
                distributed_model.no_sync()
                if world_size > 1 and micro_step + 1 < args.gradient_accumulation_steps
                else contextlib.nullcontext()
            )
            with synchronization:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    velocity = distributed_model(
                        noisy,
                        batch["history"],
                        batch["memory"],
                        sigma,
                        batch["pose"],
                        language,
                        language_mask,
                        batch["memory_mask"],
                        batch["future_mask"],
                        batch["frame_positions"],
                    )
                    loss = _masked_loss(velocity, target, batch["future_mask"])
                    scaled_loss = loss / args.gradient_accumulation_steps
                scaled_loss.backward()
            with torch.no_grad():
                clean = _clean_prediction(noisy, velocity, sigma)
                clean_sse, _ = _masked_sums(clean, batch["future"], batch["future_mask"])
                valid = batch["future_mask"][:, :, None, None, None, None]
                accumulated_x0_sse += clean_sse
                accumulated_x0_energy += (batch["future"].double().square() * valid).sum()
                accumulated_loss += loss.double()
                horizon_counts[horizon_index] += 1
                run_horizon_counts[horizon_index] += 1
                bins = torch.clamp((sigma.float() * 4).long(), max=3)
                for bin_index in range(4):
                    selected = bins == bin_index
                    if selected.any():
                        bin_sse, bin_count = _masked_sums(
                            velocity[selected], target[selected], batch["future_mask"][selected]
                        )
                        sigma_bin_sums[bin_index] += bin_sse
                        sigma_bin_counts[bin_index] += bin_count

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        global_step += 1
        effective_ema_decay = _ema_update(
            ema, model, args.ema_decay, global_step, args.ema_warmup_steps
        )

        if global_step % args.log_every_steps == 0:
            metrics = torch.cat(
                (
                    accumulated_loss.reshape(1),
                    accumulated_x0_sse.reshape(1),
                    accumulated_x0_energy.reshape(1),
                    horizon_counts,
                    sigma_bin_sums,
                    sigma_bin_counts,
                )
            )
            metrics = _reduce_metrics(metrics)
            offset = 0
            loss_sum = metrics[offset]
            offset += 1
            x0_sse, x0_energy = metrics[offset : offset + 2]
            offset += 2
            reduced_horizons = metrics[offset : offset + len(args.horizons)]
            offset += len(args.horizons)
            reduced_bin_sums = metrics[offset : offset + 4]
            offset += 4
            reduced_bin_counts = metrics[offset : offset + 4]
            elapsed = max(time.perf_counter() - last_log_time, 1.0e-6)
            steps_per_second = args.log_every_steps / elapsed
            log_values = {
                "train/loss": float(loss_sum / (world_size * args.gradient_accumulation_steps)),
                "train/x0_nmse": float(x0_sse / x0_energy.clamp_min(1.0e-12)),
                "train/lr": float(scheduler.get_last_lr()[0]),
                "train/grad_norm": float(grad_norm),
                "train/ema_decay": effective_ema_decay,
                "perf/optimizer_steps_per_second": steps_per_second,
                "perf/samples_per_second": steps_per_second
                * args.batch_size
                * world_size
                * args.gradient_accumulation_steps,
                "system/max_memory_gib": torch.cuda.max_memory_allocated(device) / 2**30,
            }
            for index, horizon in enumerate(args.horizons):
                log_values[f"data/horizon_fraction_k{horizon}"] = float(
                    reduced_horizons[index] / reduced_horizons.sum().clamp_min(1.0)
                )
            for bin_index in range(4):
                if reduced_bin_counts[bin_index] > 0:
                    log_values[f"train/velocity_mse_sigma_bin_{bin_index}"] = float(
                        reduced_bin_sums[bin_index] / reduced_bin_counts[bin_index]
                    )
            if rank == 0:
                last_log_values = log_values
                print(
                    f"step={global_step} loss={log_values['train/loss']:.6f} "
                    f"x0_nmse={log_values['train/x0_nmse']:.6f} "
                    f"lr={log_values['train/lr']:.3e} grad={log_values['train/grad_norm']:.4f}",
                    flush=True,
                )
                if wandb_run is not None:
                    wandb_run.log(log_values, step=global_step)
            last_log_time = time.perf_counter()

        should_validate = (
            global_step % args.val_every_steps == 0
            or global_step == args.max_train_steps
        )
        if should_validate:
            raw_validation = evaluate_denoising(
                model,
                val_store,
                language_bank,
                stats,
                args.latent_method,
                bool(args.normalize_latents),
                flow,
                args.horizons,
                args.eval_batch_size,
                args.max_val_windows_per_horizon,
                args.val_windows_per_episode,
                device,
            )
            ema_validation = evaluate_denoising(
                ema,
                val_store,
                language_bank,
                stats,
                args.latent_method,
                bool(args.normalize_latents),
                flow,
                args.horizons,
                args.eval_batch_size,
                args.max_val_windows_per_horizon,
                args.val_windows_per_episode,
                device,
            )
            if raw_validation["mean_clean_nmse"] <= ema_validation["mean_clean_nmse"]:
                selected_model = model
                selected_validation = raw_validation
                selected_source = "raw"
            else:
                selected_model = ema
                selected_validation = ema_validation
                selected_source = "ema"
            current_nmse = float(selected_validation["mean_clean_nmse"])
            is_best = current_nmse < best_nmse
            if is_best:
                best_nmse = current_nmse
                best_weight_source = selected_source

            sampling_report = None
            if args.sample_every_steps > 0 and (
                global_step % args.sample_every_steps == 0
                or global_step == args.max_train_steps
            ):
                sampling_report = evaluate_sampling(
                    selected_model,
                    val_store,
                    language_bank,
                    stats,
                    args.latent_method,
                    bool(args.normalize_latents),
                    flow,
                    args.horizons,
                    args.sampling_steps,
                    args.sample_windows_per_horizon,
                    device,
                )
            validation_payload = {
                "global_step": global_step,
                "selected_source": selected_source,
                "selected": selected_validation,
                "raw": raw_validation,
                "ema": ema_validation,
                "sampling": sampling_report,
            }
            rank_training_state = {
                "data_generator_state": data_generator.get_state(),
                "horizon_generator_state": horizon_generator.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state(device),
                "run_horizon_counts": run_horizon_counts.cpu(),
            }
            if dist.is_initialized():
                gathered_rank_states = [None] * world_size if rank == 0 else None
                dist.gather_object(rank_training_state, gathered_rank_states, dst=0)
            else:
                gathered_rank_states = [rank_training_state]
            checkpoint_peak_memory = torch.tensor(
                torch.cuda.max_memory_allocated(device) / 2**30,
                dtype=torch.float64,
                device=device,
            )
            if dist.is_initialized():
                dist.all_reduce(checkpoint_peak_memory, op=dist.ReduceOp.MAX)
            if rank == 0:
                checkpoint_payload = {
                    "version": IRASIM_VLM_CHECKPOINT_VERSION,
                    "model_config": model_config,
                    "run_config": run_config,
                    "latent_method": args.latent_method,
                    "objective": "shifted_rectified_flow_velocity",
                    "global_step": global_step,
                    "best_nmse": best_nmse,
                    "best_weight_source": best_weight_source,
                    "elapsed_seconds": elapsed_before_resume
                    + (time.perf_counter() - started),
                    "peak_memory_gib": max(
                        peak_memory_before_resume, float(checkpoint_peak_memory)
                    ),
                    "last_train_metrics": last_log_values,
                    "rank_training_states": gathered_rank_states,
                    "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                    "ema_state_dict": {key: value.detach().cpu() for key, value in ema.state_dict().items()},
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "validation": validation_payload,
                    "cache_spec_sha256": metadata["cache_spec_sha256"],
                    "language_cache_sha256": metadata["language_cache_sha256"],
                }
                atomic_torch_save(checkpoint_payload, last_path)
                if is_best:
                    best_payload = dict(checkpoint_payload)
                    best_payload.pop("optimizer_state_dict")
                    best_payload.pop("scheduler_state_dict")
                    atomic_torch_save(best_payload, args.output / "best.pt")
                atomic_json_dump(validation_payload, args.output / "latest_validation.json")
                print("validation=" + json.dumps(validation_payload, sort_keys=True), flush=True)
                if wandb_run is not None:
                    wandb_values = {}
                    wandb_values.update(_flatten_validation("val/raw", raw_validation, args.horizons))
                    wandb_values.update(_flatten_validation("val/ema", ema_validation, args.horizons))
                    wandb_values["val/selected_mean_clean_nmse"] = current_nmse
                    wandb_values["val/best_mean_clean_nmse"] = best_nmse
                    if sampling_report is not None:
                        for horizon in args.horizons:
                            wandb_values[f"val/sample_nmse_k{horizon}"] = sampling_report[str(horizon)]["sample_nmse"]
                    wandb_run.log(wandb_values, step=global_step)
            if dist.is_initialized():
                dist.barrier()

    peak_memory = torch.tensor(
        torch.cuda.max_memory_allocated(device) / 2**30,
        dtype=torch.float64,
        device=device,
    )
    total_horizon_counts = run_horizon_counts.clone()
    if dist.is_initialized():
        dist.all_reduce(peak_memory, op=dist.ReduceOp.MAX)
        dist.all_reduce(total_horizon_counts, op=dist.ReduceOp.SUM)
    if rank == 0:
        peak_memory_gib = max(peak_memory_before_resume, float(peak_memory))
        horizon_total = total_horizon_counts.sum().clamp_min(1.0)
        report = {
            **metadata,
            "completed": True,
            "global_step": global_step,
            "best_nmse": best_nmse,
            "best_weight_source": best_weight_source,
            "wall_hours": (
                elapsed_before_resume + time.perf_counter() - started
            )
            / 3600.0,
            "peak_memory_gib": peak_memory_gib,
            "last_train_metrics": last_log_values,
            "sampled_horizon_counts": {
                str(horizon): int(total_horizon_counts[index])
                for index, horizon in enumerate(args.horizons)
            },
            "sampled_horizon_fractions": {
                str(horizon): float(total_horizon_counts[index] / horizon_total)
                for index, horizon in enumerate(args.horizons)
            },
        }
        atomic_json_dump(report, args.output / "metrics.json")
        if wandb_run is not None:
            wandb_run.summary.update(
                {
                    "completed": True,
                    "best_mean_clean_nmse": best_nmse,
                    "parameters": parameter_count,
                }
            )
            wandb_run.finish()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
