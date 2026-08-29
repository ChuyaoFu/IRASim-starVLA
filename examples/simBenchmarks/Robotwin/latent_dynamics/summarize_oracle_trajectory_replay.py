"""Summarize persistence, deterministic, and bidirectional oracle replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    with open(path, "r") as handle:
        return json.load(handle)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3047)
    args = parser.parse_args()
    paths = {
        "persistence": args.runs_root / "persistence" / "e2" / "oracle_replay.json",
        "deterministic": args.runs_root
        / "deterministic"
        / "e2"
        / f"seed_{args.seed}"
        / "oracle_replay.json",
        "diffusion": args.runs_root
        / "diffusion"
        / "e2"
        / f"seed_{args.seed}"
        / "oracle_replay.json",
    }
    reports = {name: _load(path) for name, path in paths.items()}
    deterministic_parameters = reports["deterministic"]["parameters"]
    diffusion_parameters = reports["diffusion"]["parameters"]
    if deterministic_parameters != diffusion_parameters:
        raise ValueError(
            "Deterministic/diffusion parameter mismatch: "
            f"{deterministic_parameters} vs {diffusion_parameters}"
        )

    lines = [
        "# Conditional-bidirectional oracle trajectory replay",
        "",
        "The deterministic and diffusion models use the same DiT architecture and "
        f"parameter count ({deterministic_parameters:,}). Ground-truth action chunks and "
        "the state at each chunk boundary are supplied; only the first visual latent is "
        "teacher-forced.",
        "",
        "| Method | Horizon | Latent NMSE ↓ | Latent cosine ↑ | Qwen hidden NMSE ↓ | Logits KL ↓ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    structured = {
        "same_parameter_count": True,
        "parameters": deterministic_parameters,
        "methods": {},
    }
    for method, report in reports.items():
        structured["methods"][method] = {}
        for horizon in (1, 4, 8, 16):
            row = report["horizons"][str(horizon)]
            values = {
                "latent_nmse": row["latent_nmse"],
                "latent_cosine": row["latent_cosine"],
                "qwen_hidden_nmse": row["qwen"]["text_hidden_nmse"],
                "qwen_logits_kl": row["qwen"]["final_logits_kl"],
            }
            structured["methods"][method][str(horizon)] = values
            lines.append(
                f"| {method} | {horizon} | {values['latent_nmse']:.6f} | "
                f"{values['latent_cosine']:.6f} | {values['qwen_hidden_nmse']:.6f} | "
                f"{values['qwen_logits_kl']:.6f} |"
            )
    for horizon in (1, 4, 8, 16):
        persistence = structured["methods"]["persistence"][str(horizon)]["latent_nmse"]
        deterministic = structured["methods"]["deterministic"][str(horizon)]["latent_nmse"]
        diffusion = structured["methods"]["diffusion"][str(horizon)]["latent_nmse"]
        structured.setdefault("relative", {})[str(horizon)] = {
            "deterministic_vs_persistence_nmse_ratio": deterministic / max(persistence, 1.0e-12),
            "diffusion_vs_persistence_nmse_ratio": diffusion / max(persistence, 1.0e-12),
            "diffusion_vs_deterministic_nmse_ratio": diffusion / max(deterministic, 1.0e-12),
        }
    args.runs_root.mkdir(parents=True, exist_ok=True)
    with open(args.runs_root / "oracle_summary.json", "w") as handle:
        json.dump(structured, handle, indent=2, sort_keys=True)
        handle.write("\n")
    with open(args.runs_root / "oracle_summary.md", "w") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
