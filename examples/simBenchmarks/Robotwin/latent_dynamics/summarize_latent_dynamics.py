"""Build machine-readable and Markdown summaries for the dynamics matrix."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from latent_dynamics_common import ROLLOUT_HORIZONS, atomic_json_dump  # noqa: E402


def _load(path: Path, required: bool = True) -> dict | None:
    if not path.is_file():
        if required:
            raise FileNotFoundError(path)
        return None
    with open(path, "r") as handle:
        return json.load(handle)


def _run_row(name: str, run_dir: Path) -> dict:
    rollout = _load(run_dir / "rollouts.json")
    training = _load(run_dir / "metrics.json", required=False)
    return {
        "name": name,
        "run_dir": str(run_dir.resolve()),
        "training": training,
        "rollout": rollout,
    }


def _metric(row: dict, horizon: int, *keys: str) -> float:
    value = row["rollout"]["horizons"][str(horizon)]
    for key in keys:
        value = value[key]
    return float(value)


def _mean_std(values: list[float]) -> dict:
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "count": len(values),
    }


def _format(value: float) -> str:
    if not math.isfinite(value):
        return "nan"
    return f"{value:.4g}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[3047, 3048, 3049])
    parser.add_argument("--reference-seed", type=int, default=3047)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-markdown", type=Path, default=None)
    args = parser.parse_args()
    args.runs_root = args.runs_root.resolve()
    args.output_json = args.output_json or args.runs_root / "summary.json"
    args.output_markdown = args.output_markdown or args.runs_root / "summary.md"

    rows = [
        _run_row("persistence/e2", args.runs_root / "persistence" / "e2"),
        _run_row(
            "deterministic/e2",
            args.runs_root / "deterministic" / "e2" / f"seed_{args.reference_seed}",
        ),
    ]
    diffusion_rows = []
    for seed in args.seeds:
        row = _run_row(
            f"diffusion/e2/seed_{seed}",
            args.runs_root / "diffusion" / "e2" / f"seed_{seed}",
        )
        diffusion_rows.append(row)
        rows.append(row)
    rows.extend(
        [
            _run_row(
                "diffusion_no_action/e2",
                args.runs_root
                / "diffusion_no_action"
                / "e2"
                / f"seed_{args.reference_seed}",
            ),
            _run_row(
                "diffusion/e1",
                args.runs_root / "diffusion" / "e1" / f"seed_{args.reference_seed}",
            ),
        ]
    )

    aggregate = {}
    for horizon in ROLLOUT_HORIZONS:
        aggregate[str(horizon)] = {
            "latent_nmse": _mean_std(
                [_metric(row, horizon, "latent_nmse") for row in diffusion_rows]
            ),
            "qwen_text_hidden_nmse": _mean_std(
                [_metric(row, horizon, "qwen", "text_hidden_nmse") for row in diffusion_rows]
            ),
            "qwen_final_logits_kl": _mean_std(
                [_metric(row, horizon, "qwen", "final_logits_kl") for row in diffusion_rows]
            ),
        }
    cache_index = _load(args.cache / "index.json")
    identity = _load(args.runs_root / "gates" / "sequence_cache_identity.json")
    overfit = _load(args.runs_root / "gates" / "diffusion_overfit.json")
    summary = {
        "version": 1,
        "cache": str(args.cache.resolve()),
        "cache_totals": cache_index["totals"],
        "gates": {"sequence_cache_identity": identity, "diffusion_overfit": overfit},
        "seeds": args.seeds,
        "reference_seed": args.reference_seed,
        "runs": rows,
        "e2_diffusion_seed_aggregate": aggregate,
    }
    atomic_json_dump(summary, args.output_json)

    lines = [
        "# Latent dynamics study",
        "",
        "The predictor receives `z_t`, robot state, task id, and (except for the no-action ablation) "
        "`action_t`, then predicts `z_{t+1}`. Success/failure is used only for stratified reporting.",
        "",
        "## Data and gates",
        "",
        f"- Train: {cache_index['totals']['train']['episodes']} episodes, "
        f"{cache_index['totals']['train']['transitions']} transitions.",
        f"- Validation: {cache_index['totals']['val']['episodes']} episodes, "
        f"{cache_index['totals']['val']['transitions']} transitions.",
        f"- Sequence cache identity: {'PASS' if identity['passed'] else 'FAIL'}.",
        f"- Fixed-batch normalized diffusion overfit: {'PASS' if overfit['passed'] else 'FAIL'} "
        f"(loss ratio {_format(overfit['results']['normalized']['loss_ratio'])}).",
        "",
        "## Rollout fidelity",
        "",
        "Lower is better for NMSE and KL. Qwen metrics use the full final-merger + three-DeepStack "
        "injection path; `codec floor` is available in summary.json for every row.",
        "",
        "| run | h | latent NMSE | latent cosine | Qwen hidden NMSE | logits KL | top-1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        for horizon in ROLLOUT_HORIZONS:
            lines.append(
                "| {name} | {h} | {latent_nmse} | {latent_cos} | {hidden_nmse} | {kl} | {top1} |".format(
                    name=row["name"],
                    h=horizon,
                    latent_nmse=_format(_metric(row, horizon, "latent_nmse")),
                    latent_cos=_format(_metric(row, horizon, "latent_cosine")),
                    hidden_nmse=_format(_metric(row, horizon, "qwen", "text_hidden_nmse")),
                    kl=_format(_metric(row, horizon, "qwen", "final_logits_kl")),
                    top1=_format(_metric(row, horizon, "qwen", "final_top1_agreement")),
                )
            )
    lines.extend(
        [
            "",
            "## E2 diffusion seed stability",
            "",
            "| h | latent NMSE mean±std | Qwen hidden NMSE mean±std | logits KL mean±std |",
            "|---:|---:|---:|---:|",
        ]
    )
    for horizon in ROLLOUT_HORIZONS:
        values = aggregate[str(horizon)]
        lines.append(
            f"| {horizon} | {_format(values['latent_nmse']['mean'])}±{_format(values['latent_nmse']['std'])} "
            f"| {_format(values['qwen_text_hidden_nmse']['mean'])}±{_format(values['qwen_text_hidden_nmse']['std'])} "
            f"| {_format(values['qwen_final_logits_kl']['mean'])}±{_format(values['qwen_final_logits_kl']['std'])} |"
        )
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.write_text("\n".join(lines) + "\n")
    print(json.dumps({"summary_json": str(args.output_json), "summary_markdown": str(args.output_markdown)}, indent=2))


if __name__ == "__main__":
    main()
