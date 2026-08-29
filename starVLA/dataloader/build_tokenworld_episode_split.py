"""Build the deterministic 45/5 success/failure split used by TokenWorld.

Run this only after the ModelScope download is complete.  The script scans the
LeRobot parquet data instead of assuming that episode ids are contiguous, then
writes one immutable manifest consumed by both the train and validation
dataloaders.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_META_FILES = ("meta/info.json",)


def _assert_complete_dataset(dataset_dir: Path) -> None:
    missing = [name for name in REQUIRED_META_FILES if not (dataset_dir / name).is_file()]
    has_episode_meta = (dataset_dir / "meta/episodes.jsonl").is_file() or any(
        dataset_dir.glob("meta/episodes/*/*.parquet")
    )
    if not has_episode_meta:
        missing.append("meta/episodes.jsonl or meta/episodes/*/*.parquet")
    if missing:
        raise RuntimeError(
            f"Dataset download is incomplete at {dataset_dir}; missing: {', '.join(missing)}. "
            "Wait for the downloader to finish before creating the split."
        )
    if not any(dataset_dir.glob("data/*/*.parquet")):
        raise RuntimeError(f"No parquet data found below {dataset_dir / 'data'}")


def _load_task_names(dataset_dir: Path) -> dict[int, str]:
    task_map_path = dataset_dir / "_task_map.json"
    if task_map_path.is_file():
        payload = json.loads(task_map_path.read_text())
        result = {}
        for name, value in payload.items():
            task_index = value.get("task_index") if isinstance(value, dict) else value
            result[int(task_index)] = str(name)
        return result

    tasks_jsonl = dataset_dir / "meta/tasks.jsonl"
    if tasks_jsonl.is_file():
        result = {}
        for line in tasks_jsonl.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            result[int(row["task_index"])] = str(row.get("task", row.get("task_name")))
        return result

    task_parquets = sorted(dataset_dir.glob("meta/tasks*.parquet"))
    if task_parquets:
        rows = pd.concat([pd.read_parquet(path) for path in task_parquets], ignore_index=True)
        name_column = "task" if "task" in rows else "task_name"
        return {int(row.task_index): str(getattr(row, name_column)) for row in rows.itertuples()}
    raise RuntimeError(f"Could not find task-index metadata in {dataset_dir}")


def _scan_episode_tasks(dataset_dir: Path) -> dict[int, list[int]]:
    task_to_episodes: dict[int, set[int]] = {}
    for parquet_path in sorted(dataset_dir.glob("data/*/*.parquet")):
        try:
            frame = pd.read_parquet(parquet_path, columns=["episode_index", "task_index"])
        except Exception as exc:
            raise RuntimeError(f"Cannot read episode/task columns from {parquet_path}: {exc}") from exc
        unique = frame[["episode_index", "task_index"]].drop_duplicates()
        per_episode_counts = unique.groupby("episode_index")["task_index"].nunique()
        if (per_episode_counts > 1).any():
            bad = per_episode_counts[per_episode_counts > 1].index.tolist()[:5]
            raise ValueError(f"Episodes map to multiple tasks in {parquet_path}: {bad}")
        for episode_index, task_index in unique.itertuples(index=False):
            task_to_episodes.setdefault(int(task_index), set()).add(int(episode_index))
    return {task: sorted(episodes) for task, episodes in task_to_episodes.items()}


def _task_rng(seed: int, dataset_name: str, task_index: int) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}:{dataset_name}:{task_index}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def build_split(
    data_root: Path,
    success_dir: str,
    failure_dir: str,
    train_per_outcome: int,
    val_per_outcome: int,
    seed: int,
    task_names: list[str] | None = None,
    use_all_remaining_for_train: bool = False,
) -> dict:
    requested = train_per_outcome + val_per_outcome
    datasets = {success_dir: "success", failure_dir: "failure"}
    scanned = {}
    names = {}
    for dataset_name in datasets:
        dataset_dir = data_root / dataset_name
        _assert_complete_dataset(dataset_dir)
        scanned[dataset_name] = _scan_episode_tasks(dataset_dir)
        names[dataset_name] = _load_task_names(dataset_dir)

    task_sets = [set(task_map) for task_map in scanned.values()]
    if task_sets[0] != task_sets[1]:
        raise ValueError(
            f"Success/failure task sets differ: only_success={sorted(task_sets[0] - task_sets[1])}, "
            f"only_failure={sorted(task_sets[1] - task_sets[0])}"
        )

    selected_task_indices = set(task_sets[0])
    if task_names:
        requested_names = set(task_names)
        name_to_index = {name: index for index, name in names[success_dir].items()}
        missing_names = sorted(requested_names - set(name_to_index))
        if missing_names:
            raise ValueError(f"Unknown requested task names: {missing_names}")
        selected_task_indices = {name_to_index[name] for name in requested_names}

    manifest = {
        "version": 1,
        "seed": seed,
        "data_root": str(data_root.resolve()),
        "train_per_task_per_outcome": (
            "all_remaining" if use_all_remaining_for_train else train_per_outcome
        ),
        "val_per_task_per_outcome": val_per_outcome,
        "uses_all_non_validation_episodes_for_train": use_all_remaining_for_train,
        "datasets": {},
    }
    for dataset_name, outcome in datasets.items():
        dataset_entry = {"outcome": outcome, "tasks": {}}
        for task_index in sorted(selected_task_indices):
            episodes = scanned[dataset_name][task_index]
            minimum_required = (
                val_per_outcome + 1 if use_all_remaining_for_train else requested
            )
            if len(episodes) < minimum_required:
                task_name = names[dataset_name].get(task_index, f"task_{task_index}")
                raise ValueError(
                    f"{dataset_name}/{task_name} has {len(episodes)} episodes; "
                    f"need at least {minimum_required}"
                )
            permutation = _task_rng(seed, dataset_name, task_index).permutation(episodes).tolist()
            if use_all_remaining_for_train:
                val_ids = sorted(permutation[:val_per_outcome])
                train_ids = sorted(permutation[val_per_outcome:])
                unused_ids = []
            else:
                selected = permutation[:requested]
                val_ids = sorted(selected[:val_per_outcome])
                train_ids = sorted(selected[val_per_outcome:])
                unused_ids = sorted(permutation[requested:])
            task_name = names[dataset_name].get(task_index, f"task_{task_index}")
            dataset_entry["tasks"][task_name] = {
                "task_index": task_index,
                "train": train_ids,
                "val": val_ids,
                "unused": unused_ids,
            }
        manifest["datasets"][dataset_name] = dataset_entry
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/mnt/dataset/wfm-chuyao/TokenWorld/data/lerobot"),
    )
    parser.add_argument("--success-dir", default="robotwin_success")
    parser.add_argument("--failure-dir", default="robotwin_fail")
    parser.add_argument("--train-per-outcome", type=int, default=45)
    parser.add_argument("--val-per-outcome", type=int, default=5)
    parser.add_argument(
        "--use-all-remaining-for-train",
        action="store_true",
        help=(
            "Reserve --val-per-outcome episodes per task/outcome and put every "
            "remaining episode in train. This permits naturally uneven task counts."
        ),
    )
    parser.add_argument("--seed", type=int, default=3047)
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        help="Optional task-name subset. Omit to enforce the split for all tasks.",
    )
    parser.add_argument(
        "--modality-template",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "examples/simBenchmarks/Robotwin/train_files/modality.json",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    for dataset_name in (args.success_dir, args.failure_dir):
        modality_path = args.data_root / dataset_name / "meta/modality.json"
        if not modality_path.exists():
            if not args.modality_template.is_file():
                raise FileNotFoundError(f"Modality template not found: {args.modality_template}")
            modality_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.modality_template, modality_path)
            print(f"Installed StarVLA modality map at {modality_path}")

    manifest = build_split(
        data_root=args.data_root,
        success_dir=args.success_dir,
        failure_dir=args.failure_dir,
        train_per_outcome=args.train_per_outcome,
        val_per_outcome=args.val_per_outcome,
        seed=args.seed,
        task_names=args.tasks,
        use_all_remaining_for_train=args.use_all_remaining_for_train,
    )
    output = args.output or args.data_root / "tokenworld_episode_split.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(output)

    task_count = len(next(iter(manifest["datasets"].values()))["tasks"])
    print(f"Wrote {output}")
    if args.use_all_remaining_for_train:
        train_counts = [
            len(task["train"])
            for dataset in manifest["datasets"].values()
            for task in dataset["tasks"].values()
        ]
        print(
            f"Validated {task_count} tasks: reserved {args.val_per_outcome} validation "
            "episodes per task/outcome and assigned every remaining episode to train "
            f"(train range {min(train_counts)}..{max(train_counts)})."
        )
    else:
        print(
            f"Validated {task_count} tasks: each has "
            f"{args.train_per_outcome} success + {args.train_per_outcome} failure train and "
            f"{args.val_per_outcome} success + {args.val_per_outcome} failure val episodes."
        )


if __name__ == "__main__":
    main()
