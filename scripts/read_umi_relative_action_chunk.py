#!/usr/bin/env python3
"""
Read exported relative action chunk CSV/JSON and decode one row into absolute targets.
"""

import argparse
import csv
import json
import os
import pathlib
import sys
from typing import Dict, List

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
sys.path.append(ROOT_DIR)
os.chdir(ROOT_DIR)

from diffusion_policy.common.pose_repr_util import convert_pose_mat_rep
from umi.common.pose_util import mat_to_pose, pose10d_to_mat, pose_to_mat


def load_meta(path: pathlib.Path) -> Dict:
    with path.open("r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def load_row(path: pathlib.Path, sample_idx: int) -> Dict[str, str]:
    with path.open("r", newline="", encoding="utf-8") as file_obj:
        reader = csv.DictReader(file_obj)
        for row in reader:
            if int(row["sample_idx"]) == sample_idx:
                return row
    raise RuntimeError(f"sample_idx {sample_idx} not found in {path}")


def parse_flat_vector(row: Dict[str, str], prefix: str, size: int) -> np.ndarray:
    values = np.zeros((size,), dtype=np.float32)
    for i in range(size):
        key = f"{prefix}__{i}"
        values[i] = float(row[key])
    return values


def parse_flat_matrix(row: Dict[str, str], prefix: str, rows: int, cols: int) -> np.ndarray:
    values = np.zeros((rows, cols), dtype=np.float32)
    for i in range(rows):
        for j in range(cols):
            key = f"{prefix}__{i}_{j}"
            values[i, j] = float(row[key])
    return values


def parse_anchor_override(anchor_text: str) -> np.ndarray:
    values = [float(x.strip()) for x in anchor_text.split(",") if x.strip()]
    if len(values) != 14:
        raise RuntimeError(f"--live-anchor requires 14 comma-separated numbers, got {len(values)}")
    return np.asarray(values, dtype=np.float32)


def decode_relative_chunk(
    rel_chunk: np.ndarray,
    anchor_pose14: np.ndarray,
    action_pose_repr: str,
) -> np.ndarray:
    n_robots = rel_chunk.shape[-1] // 10
    abs_rows: List[np.ndarray] = []
    for robot_idx in range(n_robots):
        anchor_start = robot_idx * 7
        anchor_pose6 = anchor_pose14[anchor_start : anchor_start + 6]
        base_pose_mat = pose_to_mat(anchor_pose6)

        rel_start = robot_idx * 10
        rel_pose10d = rel_chunk[:, rel_start : rel_start + 9]
        rel_grip = rel_chunk[:, rel_start + 9 : rel_start + 10]
        rel_pose_mat = pose10d_to_mat(rel_pose10d)

        abs_pose_mat = convert_pose_mat_rep(
            rel_pose_mat,
            base_pose_mat=base_pose_mat,
            pose_rep=action_pose_repr,
            backward=True,
        )
        abs_pose6 = mat_to_pose(abs_pose_mat).astype(np.float32)
        abs_rows.append(np.concatenate([abs_pose6, rel_grip], axis=-1))
    return np.concatenate(abs_rows, axis=-1).astype(np.float32)


def write_abs_chunk_csv(
    path: pathlib.Path,
    *,
    sample_idx: int,
    anchor_index: int,
    action_indices: np.ndarray,
    action_timestamps_ns: np.ndarray,
    abs_chunk: np.ndarray,
) -> None:
    header = [
        "sample_idx",
        "anchor_index",
        "step_idx",
        "action_index",
        "action_timestamp_ns",
        "robot0_x",
        "robot0_y",
        "robot0_z",
        "robot0_rx",
        "robot0_ry",
        "robot0_rz",
        "robot0_gripper",
        "robot1_x",
        "robot1_y",
        "robot1_z",
        "robot1_rx",
        "robot1_ry",
        "robot1_rz",
        "robot1_gripper",
    ]
    with path.open("w", newline="", encoding="utf-8") as file_obj:
        writer = csv.writer(file_obj)
        writer.writerow(header)
        for step_idx in range(len(abs_chunk)):
            writer.writerow(
                [
                    sample_idx,
                    anchor_index,
                    step_idx,
                    int(action_indices[step_idx]),
                    int(action_timestamps_ns[step_idx]),
                    *[float(x) for x in abs_chunk[step_idx]],
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Decode one exported relative action chunk row into absolute robot targets."
    )
    parser.add_argument("--csv", required=True, help="Path to exported relative chunk CSV.")
    parser.add_argument("--meta", required=True, help="Path to exported metadata JSON.")
    parser.add_argument("--sample-idx", type=int, default=0, help="Which CSV row/sample_idx to decode.")
    parser.add_argument(
        "--live-anchor",
        default=None,
        help="Optional 14-number comma-separated live anchor override. If omitted, uses anchor_pose from CSV row.",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Optional output CSV path. Defaults next to input as decoded_sample_<idx>.csv.",
    )
    args = parser.parse_args()

    csv_path = pathlib.Path(args.csv).expanduser().resolve()
    meta_path = pathlib.Path(args.meta).expanduser().resolve()
    meta = load_meta(meta_path)
    row = load_row(csv_path, args.sample_idx)

    action_horizon = int(meta["action_horizon"])
    action_dim = int(meta["action_dim"])
    anchor_pose_dim = int(meta["anchor_pose_dim"])
    action_pose_repr = str(meta["action_pose_repr"])

    rel_chunk = parse_flat_matrix(row, "action_chunk", action_horizon, action_dim)
    action_indices = parse_flat_vector(row, "action_index", action_horizon).astype(np.int64)
    action_timestamps_ns = parse_flat_vector(row, "action_timestamp_ns", action_horizon).astype(np.int64)
    anchor_pose14 = parse_flat_vector(row, "anchor_pose", anchor_pose_dim)
    if args.live_anchor is not None:
        anchor_pose14 = parse_anchor_override(args.live_anchor)

    abs_chunk = decode_relative_chunk(rel_chunk, anchor_pose14, action_pose_repr)

    output_path = args.output
    if output_path is None:
        output_path = csv_path.parent / f"decoded_sample_{args.sample_idx}.csv"
    output_path = pathlib.Path(output_path).expanduser().resolve()
    write_abs_chunk_csv(
        output_path,
        sample_idx=args.sample_idx,
        anchor_index=int(row["anchor_index"]),
        action_indices=action_indices,
        action_timestamps_ns=action_timestamps_ns,
        abs_chunk=abs_chunk,
    )

    print(f"decoded_shape={tuple(abs_chunk.shape)}")
    print(f"wrote_csv={output_path}")
    print(f"anchor_source={'live_override' if args.live_anchor is not None else 'csv_row'}")
    print(f"first_target={abs_chunk[0].tolist()}")


if __name__ == "__main__":
    main()
