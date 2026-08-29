"""Fixed-batch raw-vs-normalized diffusion overfit and SNR diagnostic."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[3]
for _path in (_ROOT, _HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from latent_dynamics_common import (  # noqa: E402
    VPredictionSchedule,
    atomic_json_dump,
    instantiate_model,
    load_sequence_stats,
    model_config,
)
from train_latent_dynamics import (  # noqa: E402
    EpisodeTransitionStore,
    _normalized_batch,
)
from latent_dynamics_common import records_for_split  # noqa: E402


def _run(
    cache: Path,
    latent_method: str,
    normalized: bool,
    batch_size: int,
    iterations: int,
    learning_rate: float,
    device: torch.device,
    seed: int,
    hidden_dim: int,
    depth: int,
    num_heads: int,
) -> dict:
    records = records_for_split(cache, "train")[:1]
    store = EpisodeTransitionStore(records, latent_method)
    stats = load_sequence_stats(cache)
    refs = store.references[: min(batch_size, len(store))]
    batch = _normalized_batch(store.batch(refs, device), stats, latent_method, normalized)
    with open(cache / "cache_spec.json", "r") as handle:
        cache_spec = json.load(handle)
    latent_spec = cache_spec["latent_specs"][latent_method]
    value_dim = int(latent_spec["latent_count"]) * int(latent_spec["latent_dim"])
    torch.manual_seed(seed)
    model = instantiate_model(
        model_config(
            value_dim=value_dim,
            num_tasks=len(cache_spec["task_names"]),
            hidden_dim=hidden_dim,
            depth=depth,
            num_heads=num_heads,
            num_views=int(latent_spec["shape_per_frame"][0]),
            tokens_per_view=int(latent_spec["shape_per_frame"][-2]),
        )
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, fused=True)
    schedule = VPredictionSchedule(1000, device)
    count = len(refs)
    # Cover all three SNR regions and keep noise fixed so this is a genuine
    # capacity/plumbing overfit gate rather than a stochastic training curve.
    timesteps = torch.linspace(25, 975, count, device=device).round().long()
    noise_generator = torch.Generator(device=device).manual_seed(seed + 17)
    noise = torch.randn(
        batch["target"].shape,
        generator=noise_generator,
        device=device,
        dtype=batch["target"].dtype,
    )
    noisy, velocity = schedule.noisy_and_velocity(batch["target"], timesteps, noise)
    losses = []
    started = time.perf_counter()
    for _ in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = model(
                noisy,
                batch["current"],
                timesteps,
                batch["action"],
                batch["state"],
                batch["task_id"],
                True,
            )
            loss = F.mse_loss(prediction.float(), velocity.float())
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        prediction = model(
            noisy,
            batch["current"],
            timesteps,
            batch["action"],
            batch["state"],
            batch["task_id"],
            True,
        ).float()
    element_error = (prediction - velocity.float()).square().flatten(1).mean(dim=1)
    fraction = timesteps.float() / 999
    bins = {
        "low": fraction < 1 / 3,
        "mid": (fraction >= 1 / 3) & (fraction < 2 / 3),
        "high": fraction >= 2 / 3,
    }
    return {
        "normalized": normalized,
        "batch_size": count,
        "iterations": iterations,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "loss_ratio": losses[-1] / max(losses[0], 1.0e-12),
        "minimum_loss": min(losses),
        "snr_third_mse": {
            name: float(element_error[mask].mean()) if mask.any() else None
            for name, mask in bins.items()
        },
        "elapsed_seconds": time.perf_counter() - started,
        "finite": bool(torch.isfinite(prediction).all()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--latent-method", default="e2_final_single_latent")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--seed", type=int, default=3047)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--num-heads", type=int, default=6)
    parser.add_argument("--max-normalized-loss-ratio", type=float, default=0.35)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Overfit gate requires CUDA")
    device = torch.device("cuda", 0)
    results = {
        label: _run(
            args.cache,
            args.latent_method,
            normalized,
            args.batch_size,
            args.iterations,
            args.learning_rate,
            device,
            args.seed,
            args.hidden_dim,
            args.depth,
            args.num_heads,
        )
        for label, normalized in (("raw", False), ("normalized", True))
    }
    passed = (
        results["normalized"]["finite"]
        and results["normalized"]["loss_ratio"] <= args.max_normalized_loss_ratio
    )
    report = {
        "version": 1,
        "cache": str(args.cache.resolve()),
        "latent_method": args.latent_method,
        "results": results,
        "max_normalized_loss_ratio": args.max_normalized_loss_ratio,
        "passed": passed,
    }
    atomic_json_dump(report, args.output)
    print(json.dumps(report, indent=2))
    if not passed:
        raise RuntimeError("Normalized latent diffusion did not pass the fixed-batch overfit gate")


if __name__ == "__main__":
    main()
