"""Fixed-batch overfit gate for both matched-size windowed dynamics models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[3]
for _path in (_ROOT, _HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from windowed_latent_dynamics_common import (  # noqa: E402
    EpisodeWindowStore,
    WanVelocityFlow,
    atomic_json_dump,
    instantiate_windowed_model,
    load_sequence_stats,
    normalize_window_batch,
    records_for_split,
    windowed_model_config,
)


def _fit(
    method: str,
    config: dict,
    batch: dict,
    iterations: int,
    learning_rate: float,
    flow: WanVelocityFlow,
    device: torch.device,
    seed: int,
) -> dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = instantiate_windowed_model(config).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0)
    if method == "deterministic":
        sigma = torch.zeros(len(batch["future"]), device=device)
        model_input = torch.zeros_like(batch["future"])
        target = batch["future"]
    else:
        generator = torch.Generator(device=device).manual_seed(seed + 17)
        sigma = flow.sample_sigma(
            len(batch["future"]), device, batch["future"].dtype, generator=generator
        )
        noise = torch.randn(
            batch["future"].shape,
            device=device,
            dtype=batch["future"].dtype,
            generator=generator,
        )
        model_input = flow.add_noise(batch["future"], noise, sigma)
        target = flow.training_target(batch["future"], noise)
    losses = []
    for _ in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = model(
                model_input,
                batch["history"],
                sigma,
                batch["action"],
                batch["state"],
                batch["task_id"],
            )
            loss = F.mse_loss(prediction.float(), target.float())
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return {
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "loss_ratio": losses[-1] / max(losses[0], 1.0e-12),
        "finite": bool(torch.isfinite(torch.tensor(losses)).all()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--latent-method", default="e2_final_single_latent")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--history-length", type=int, default=1)
    parser.add_argument("--prediction-horizon", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--max-loss-ratio", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=3047)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Overfit gate requires CUDA")
    device = torch.device("cuda", 0)
    stats = load_sequence_stats(args.cache)
    records = records_for_split(args.cache, "train")[:1]
    store = EpisodeWindowStore(
        records,
        args.latent_method,
        args.history_length,
        args.prediction_horizon,
    )
    references = store.references[: args.batch_size]
    batch = normalize_window_batch(
        store.batch(references, device), stats, args.latent_method, True
    )
    with open(args.cache / "cache_spec.json", "r") as handle:
        cache_spec = json.load(handle)
    config = windowed_model_config(
        value_dim=96,
        num_tasks=len(cache_spec["task_names"]),
        history_length=args.history_length,
        prediction_horizon=args.prediction_horizon,
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        patch_size=args.patch_size,
        gradient_checkpointing=False,
    )
    flow = WanVelocityFlow(5.0)
    results = {
        method: _fit(
            method,
            config,
            batch,
            args.iterations,
            args.learning_rate,
            flow,
            device,
            args.seed,
        )
        for method in ("deterministic", "diffusion")
    }
    same_scale = results["deterministic"]["parameters"] == results["diffusion"]["parameters"]
    passed = same_scale and all(
        row["finite"] and row["loss_ratio"] <= args.max_loss_ratio
        for row in results.values()
    )
    report = {
        "passed": passed,
        "same_parameter_count": same_scale,
        "max_loss_ratio": args.max_loss_ratio,
        "model_config": config,
        "results": results,
    }
    atomic_json_dump(report, args.output)
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
