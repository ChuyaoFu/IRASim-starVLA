#!/usr/bin/env python3
"""Calibrate a StarVLA Home profile from Muka Franka episode starts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation


DATA_COLUMNS = [
    "observation.state",
    "action",
    "observation.joint_position",
    "observation.gripper_width",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
]


def _as_numpy(table: pa.Table, key: str, width: int | None = None) -> np.ndarray:
    array = table.column(key).combine_chunks()
    if width is None:
        return np.asarray(array.to_numpy(zero_copy_only=False))
    values = np.asarray(array.values.to_numpy(zero_copy_only=False))
    return values.reshape(-1, width).astype(np.float64)


def _quantiles(values: np.ndarray) -> dict[str, float]:
    return {
        "p50": float(np.quantile(values, 0.50)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "max": float(np.max(values)),
    }


def _rotation_summary(rpy_xyz_rad: np.ndarray) -> tuple[Rotation, np.ndarray]:
    rotations = Rotation.from_euler("xyz", rpy_xyz_rad, degrees=False)
    center = rotations.mean()
    errors = (center.inv() * rotations).magnitude()
    return center, errors


def _load_task_names(dataset_root: Path) -> dict[int, str]:
    task_table = pq.read_table(dataset_root / "meta/tasks.parquet")
    columns = set(task_table.column_names)
    if not {"task", "task_index"}.issubset(columns):
        return {}
    descriptions = task_table.column("task").to_pylist()
    indices = _as_numpy(task_table, "task_index")
    return {int(index): str(description) for index, description in zip(indices, descriptions)}


def calibrate(dataset_root: Path, split_manifest: Path) -> dict:
    parquet_files = sorted(dataset_root.glob("data/chunk-*/file-*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No LeRobot parquet files found under {dataset_root / 'data'}")

    table = pa.concat_tables([pq.read_table(path, columns=DATA_COLUMNS) for path in parquet_files])
    episodes = _as_numpy(table, "episode_index").astype(np.int64)
    frames = _as_numpy(table, "frame_index").astype(np.int64)
    global_indices = _as_numpy(table, "index").astype(np.int64)
    order = np.lexsort((global_indices, frames, episodes))
    sorted_episodes = episodes[order]
    first_mask = np.r_[True, sorted_episodes[1:] != sorted_episodes[:-1]]
    first_rows = order[first_mask]

    if not np.all(frames[first_rows] == 0):
        bad = episodes[first_rows][frames[first_rows] != 0].tolist()
        raise ValueError(f"Episodes without a frame_index=0 start: {bad}")

    manifest = json.loads(split_manifest.read_text())
    split = manifest["datasets"][dataset_root.name]["tasks"]["all_tasks"]
    train_ids = np.asarray(split["train"], dtype=np.int64)
    train_rows = first_rows[np.isin(episodes[first_rows], train_ids)]
    if len(train_rows) != len(train_ids):
        raise ValueError(f"Expected {len(train_ids)} train starts, found {len(train_rows)}")

    states = _as_numpy(table, "observation.state", 7)[train_rows]
    actions = _as_numpy(table, "action", 7)[train_rows]
    joints = _as_numpy(table, "observation.joint_position", 7)[train_rows]
    widths = _as_numpy(table, "observation.gripper_width")[train_rows].astype(np.float64)
    train_episodes = episodes[train_rows]
    task_indices = _as_numpy(table, "task_index").astype(np.int64)[train_rows]

    position_center = np.median(states[:, :3], axis=0)
    rotation_center, rotation_errors = _rotation_summary(states[:, 3:6])
    position_errors = np.linalg.norm(states[:, :3] - position_center, axis=1)

    # Select an observed start configuration instead of independently averaging
    # joints. The normalized score balances Cartesian and SO(3) distance.
    position_scale = max(float(np.median(position_errors)), np.finfo(np.float64).eps)
    rotation_scale = max(float(np.median(rotation_errors)), np.finfo(np.float64).eps)
    medoid_scores = (position_errors / position_scale) ** 2 + (rotation_errors / rotation_scale) ** 2
    medoid_index = int(np.argmin(medoid_scores))
    medoid_rpy = states[medoid_index, 3:6]
    medoid_quaternion = Rotation.from_euler("xyz", medoid_rpy).as_quat()

    gripper_closedness = states[:, 6]
    width_correlation = float(np.corrcoef(gripper_closedness, widths)[0, 1])
    if not np.isfinite(width_correlation) or width_correlation >= 0:
        raise ValueError(
            "Expected closedness to be negatively correlated with physical gripper width; "
            f"got correlation={width_correlation}"
        )

    task_names = _load_task_names(dataset_root)
    per_task = []
    for task_index in sorted(np.unique(task_indices)):
        mask = task_indices == task_index
        task_states = states[mask]
        task_rotation, _ = _rotation_summary(task_states[:, 3:6])
        per_task.append(
            {
                "task_index": int(task_index),
                "task": task_names.get(int(task_index), ""),
                "episode_count": int(mask.sum()),
                "position_mean_m": task_states[:, :3].mean(axis=0).tolist(),
                "position_std_m": task_states[:, :3].std(axis=0, ddof=1).tolist(),
                "rotation_mean_rpy_rad": task_rotation.as_euler("xyz").tolist(),
            }
        )

    position_abs_error = np.abs(states[:, :3] - position_center)
    action_delta = np.abs(actions - states)
    return {
        "profile_version": 1,
        "profile_name": "muka_franka_starvla_home",
        "dataset": {
            "name": dataset_root.name,
            "split_manifest": str(split_manifest.relative_to(dataset_root)),
            "split": "train",
            "episode_count": int(len(train_rows)),
            "start_frame_rule": "minimum frame_index per episode; verified frame_index == 0",
        },
        "control_contract": {
            "coordinate_frame": "robot_base",
            "position_unit": "m",
            "rotation_storage": "Euler XYZ",
            "rotation_convention": "extrinsic; R = Rz @ Ry @ Rx",
            "rotation_unit": "rad",
            "action_type": "absolute achieved EEF state",
            "control_rate_hz": 15,
            "gripper_signal": "continuous closedness; 0=open, 1=closed",
            "camera_order": ["left", "left_wrist"],
        },
        "home": {
            "selection": "observed train-start medoid in normalized position/SO(3) distance",
            "source_episode_index": int(train_episodes[medoid_index]),
            "source_task_index": int(task_indices[medoid_index]),
            "eef_position_m": states[medoid_index, :3].tolist(),
            "eef_rotation_rpy_rad": medoid_rpy.tolist(),
            "eef_rotation_quaternion_xyzw": medoid_quaternion.tolist(),
            "joint_position_rad": joints[medoid_index].tolist(),
            "gripper_closedness": float(gripper_closedness[medoid_index]),
            "gripper_width_m": float(widths[medoid_index]),
        },
        "training_start_reference": {
            "position_median_m": position_center.tolist(),
            "rotation_so3_mean_rpy_rad": rotation_center.as_euler("xyz").tolist(),
            "rotation_so3_mean_quaternion_xyzw": rotation_center.as_quat().tolist(),
            "gripper_closedness_median": float(np.median(gripper_closedness)),
            "gripper_width_median_m": float(np.median(widths)),
        },
        "training_start_envelope": {
            "position_radius_m": _quantiles(position_errors),
            "position_axis_abs_error_m": {
                "p95": np.quantile(position_abs_error, 0.95, axis=0).tolist(),
                "p99": np.quantile(position_abs_error, 0.99, axis=0).tolist(),
            },
            "rotation_geodesic_error_rad": _quantiles(rotation_errors),
        },
        "validation": {
            "initial_state_to_first_action_abs_delta_mean": action_delta.mean(axis=0).tolist(),
            "initial_state_to_first_action_abs_delta_max": action_delta.max(axis=0).tolist(),
            "gripper_closedness_width_correlation": width_correlation,
            "per_task_start_summary": per_task,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--output", type=Path, help="Write JSON here; omit to print to stdout")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    split_manifest = (args.split_manifest or dataset_root / "meta/starvla_train_val_split.json").resolve()
    profile = calibrate(dataset_root, split_manifest)
    rendered = json.dumps(profile, indent=2, ensure_ascii=False) + "\n"
    if args.output is None:
        sys.stdout.write(rendered)
    else:
        args.output.write_text(rendered)


if __name__ == "__main__":
    main()
