"""Aggregate multi-seed codec and frozen-Qwen fidelity results."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


METRICS = (
    "feature_nmse",
    "feature_cosine",
    "feature_r2",
    "latent_effective_rank",
    "posterior_kl_sum_per_view",
    "posterior_kl_per_dimension",
    "posterior_std_mean",
    "pixel_l1",
    "pixel_psnr",
    "qwen_text_hidden_nmse",
    "qwen_text_hidden_cosine",
    "qwen_final_logits_cosine",
    "qwen_final_logits_kl_teacher_to_reconstruction",
    "qwen_final_top1_agreement",
)


def _mean_std(values: list[float]) -> dict:
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "count": len(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-markdown", type=Path, default=None)
    args = parser.parse_args()
    args.output_json = args.output_json or args.runs_root / "summary.json"
    args.output_markdown = args.output_markdown or args.runs_root / "summary.md"

    grouped = defaultdict(list)
    for metrics_path in sorted(args.runs_root.glob("*/seed_*/metrics.json")):
        with open(metrics_path, "r") as handle:
            training = json.load(handle)
        if not training.get("history"):
            continue
        best = min(training["history"], key=lambda item: item["feature_nmse"])
        functional_path = metrics_path.parent / "functional_fidelity.json"
        functional = {}
        if functional_path.is_file():
            with open(functional_path, "r") as handle:
                functional = json.load(handle)
        grouped[training["method"]].append(
            {
                "seed": training["seed"],
                "path": str(metrics_path.parent),
                "compression_ratio": training["compression_ratio"],
                "parameters": training["parameters"],
                **best,
                **functional,
            }
        )
    if not grouped:
        raise RuntimeError(f"No completed codec runs found below {args.runs_root}")

    summary = {
        "version": 1,
        "runs_root": str(args.runs_root),
        "identity_upper_bound": {
            "feature_nmse": 0.0,
            "feature_cosine": 1.0,
            "qwen_text_hidden_cosine": 1.0,
            "qwen_final_logits_kl_teacher_to_reconstruction": 0.0,
            "qwen_final_top1_agreement": 1.0,
        },
        "methods": {},
    }
    for method, runs in sorted(grouped.items()):
        aggregate = {}
        for metric in METRICS:
            values = [float(run[metric]) for run in runs if run.get(metric) is not None]
            if values:
                aggregate[metric] = _mean_std(values)
        summary["methods"][method] = {
            "num_runs": len(runs),
            "compression_ratio": runs[0]["compression_ratio"],
            "parameters": runs[0]["parameters"],
            "aggregate": aggregate,
            "runs": runs,
        }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")

    columns = (
        "feature_nmse",
        "feature_cosine",
        "qwen_text_hidden_cosine",
        "qwen_final_logits_kl_teacher_to_reconstruction",
        "qwen_final_top1_agreement",
    )
    lines = [
        "# Qwen codec fidelity summary",
        "",
        "All values are held-out means across completed seeds; ± denotes sample standard deviation.",
        "",
        "| Method | Compression | " + " | ".join(columns) + " |",
        "|---|---:|" + "---:|" * len(columns),
        "| identity teacher | 1.0× | 0 | 1 | 1 | 0 | 1 |",
    ]
    for method, result in sorted(summary["methods"].items()):
        cells = []
        for metric in columns:
            value = result["aggregate"].get(metric)
            cells.append("—" if value is None else f"{value['mean']:.6g} ± {value['std']:.2g}")
        lines.append(
            f"| {method} | {result['compression_ratio']:.1f}× | " + " | ".join(cells) + " |"
        )
    args.output_markdown.write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
