"""Aggregate E1-E4 DeepStack study results and compute controlled gaps."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from deepstack_common import DEEPSTACK_STUDY_METHODS, DEEPSTACK_TAP_NAMES, atomic_json_dump


METRICS = (
    "feature_nmse",
    "feature_cosine",
    "feature_r2",
    "latent_effective_rank",
    "posterior_kl_per_dimension",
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


def _gap(candidate: dict, reference: dict, metric: str) -> dict | None:
    candidate_value = candidate.get(metric)
    reference_value = reference.get(metric)
    if candidate_value is None or reference_value is None:
        return None
    absolute = candidate_value["mean"] - reference_value["mean"]
    return {
        "candidate_mean": candidate_value["mean"],
        "reference_mean": reference_value["mean"],
        "absolute": absolute,
        "relative_to_reference": absolute / max(abs(reference_value["mean"]), 1.0e-12),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-markdown", type=Path, default=None)
    args = parser.parse_args()
    args.output_json = args.output_json or args.runs_root / "summary.json"
    args.output_markdown = args.output_markdown or args.runs_root / "summary.md"

    methods = {}
    for method in DEEPSTACK_STUDY_METHODS:
        runs = []
        for metrics_path in sorted((args.runs_root / method).glob("seed_*/metrics.json")):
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
            runs.append(
                {
                    "seed": training["seed"],
                    "path": str(metrics_path.parent),
                    "parameters": training["parameters"],
                    "latent_count": training["latent_count"],
                    "bundle_compression_ratio": training["bundle_compression_ratio"],
                    **best,
                    **functional,
                }
            )
        if not runs:
            continue
        aggregate = {}
        for metric in METRICS:
            values = [float(run[metric]) for run in runs if run.get(metric) is not None]
            if values:
                aggregate[metric] = _mean_std(values)
        per_tap = {}
        for tap_name in DEEPSTACK_TAP_NAMES:
            per_tap[tap_name] = {}
            for metric in ("feature_nmse", "feature_cosine", "feature_r2"):
                values = [float(run["per_tap"][tap_name][metric]) for run in runs]
                per_tap[tap_name][metric] = _mean_std(values)
        methods[method] = {
            "num_runs": len(runs),
            "parameters": runs[0]["parameters"],
            "latent_count": runs[0]["latent_count"],
            "bundle_compression_ratio": runs[0]["bundle_compression_ratio"],
            "aggregate": aggregate,
            "per_tap": per_tap,
            "runs": runs,
        }
    if not methods:
        raise RuntimeError(f"No completed DeepStack runs found below {args.runs_root}")

    comparisons = {}
    comparison_specs = (
        ("e2_vs_e1", "e2_final_single_latent", "e1_multi_latent_oracle"),
        ("e3_vs_e1", "e3_fused_single_latent", "e1_multi_latent_oracle"),
        ("e4_vs_e3", "e4_fused_shared_decoder", "e3_fused_single_latent"),
    )
    for label, candidate_name, reference_name in comparison_specs:
        if candidate_name not in methods or reference_name not in methods:
            continue
        candidate = methods[candidate_name]["aggregate"]
        reference = methods[reference_name]["aggregate"]
        comparisons[label] = {
            metric: gap
            for metric in (
                "feature_nmse",
                "feature_cosine",
                "qwen_text_hidden_nmse",
                "qwen_text_hidden_cosine",
                "qwen_final_logits_kl_teacher_to_reconstruction",
            )
            if (gap := _gap(candidate, reference, metric)) is not None
        }

    identity_path = args.runs_root / "identity_parity.json"
    identity = None
    if identity_path.is_file():
        with open(identity_path, "r") as handle:
            identity = json.load(handle)
    summary = {
        "version": 2,
        "runs_root": str(args.runs_root),
        "identity_parity": identity,
        "methods": methods,
        "controlled_comparisons": comparisons,
        "interpretation": {
            "e2_close_to_e1": "The final merger alone contains enough information for all DeepStack heads.",
            "e3_close_to_e1_but_e2_not": "One latent is sufficient, but it must fuse all four teacher taps.",
            "e3_far_from_e1": "A single 108x96 latent is capacity-limited; test more channels before multiple world latents.",
            "e4_close_to_e3": "Decoder parameters can be shared with tap conditioning.",
        },
    }
    atomic_json_dump(summary, args.output_json)

    columns = (
        "feature_nmse",
        "feature_cosine",
        "qwen_text_hidden_cosine",
        "qwen_final_logits_kl_teacher_to_reconstruction",
    )
    lines = [
        "# Qwen DeepStack single-latent study",
        "",
        "All values are held-out means across completed seeds; +/- is sample standard deviation.",
        "",
        "| Method | Latents/view | Bundle compression | Params | "
        + " | ".join(columns)
        + " |",
        "|---|---:|---:|---:|" + "---:|" * len(columns),
    ]
    for method in DEEPSTACK_STUDY_METHODS:
        if method not in methods:
            continue
        result = methods[method]
        cells = []
        for metric in columns:
            value = result["aggregate"].get(metric)
            cells.append("-" if value is None else f"{value['mean']:.6g} +/- {value['std']:.2g}")
        lines.append(
            f"| {method} | {result['latent_count']} | "
            f"{result['bundle_compression_ratio']:.2f}x | {result['parameters']:,} | "
            + " | ".join(cells)
            + " |"
        )
    lines.extend(["", "## Per-tap feature NMSE", ""])
    lines.append("| Method | " + " | ".join(DEEPSTACK_TAP_NAMES) + " |")
    lines.append("|---|" + "---:|" * len(DEEPSTACK_TAP_NAMES))
    for method in DEEPSTACK_STUDY_METHODS:
        if method not in methods:
            continue
        cells = [
            f"{methods[method]['per_tap'][tap]['feature_nmse']['mean']:.6g}"
            for tap in DEEPSTACK_TAP_NAMES
        ]
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
