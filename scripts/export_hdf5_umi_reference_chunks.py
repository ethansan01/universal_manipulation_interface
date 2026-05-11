#!/usr/bin/env python3
"""
Export UMI-style relative action chunks from collected episode.hdf5.

Purpose:
- use recorded absolute TCP poses from HDF5
- build future action chunks with task-config horizon/stride
- convert each chunk to model-style relative action wrt current anchor pose
- write flat CSV + sidecar JSON for robot replay / inference-stack debugging
"""

import argparse
import csv
import json
import os
import pathlib
import sys
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np
from omegaconf import OmegaConf

ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
sys.path.append(ROOT_DIR)
os.chdir(ROOT_DIR)

from diffusion_policy.common.pose_repr_util import convert_pose_mat_rep
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.common.sampler import SequenceSampler
from umi.common.pose_util import mat_to_pose, mat_to_pose10d, pose10d_to_mat, pose_to_mat


EXPECTED_STATE_NAMES = [
    "left_tcp_x",
    "left_tcp_y",
    "left_tcp_z",
    "left_tcp_rx",
    "left_tcp_ry",
    "left_tcp_rz",
    "left_gripper_width",
    "right_tcp_x",
    "right_tcp_y",
    "right_tcp_z",
    "right_tcp_rx",
    "right_tcp_ry",
    "right_tcp_rz",
    "right_gripper_width",
]


def resolve_episode_path(path_str: str) -> pathlib.Path:
    path = pathlib.Path(path_str).expanduser().resolve()
    if path.is_dir():
        path = path / "episode.hdf5"
    if not path.is_file():
        raise FileNotFoundError(f"Episode HDF5 not found: {path}")
    return path


def resolve_task_cfg(config_path: str) -> Dict[str, Any]:
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    raw_cfg = OmegaConf.load(config_path)
    if "task" in raw_cfg:
        return OmegaConf.to_container(raw_cfg.task, resolve=True)
    wrapped_cfg = OmegaConf.create({"task": raw_cfg})
    return OmegaConf.to_container(wrapped_cfg.task, resolve=True)


def load_episode_arrays(episode_path: pathlib.Path) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    with h5py.File(episode_path, "r") as h5_file:
        state_names = json.loads(h5_file.attrs["state_names_json"])
        if state_names != EXPECTED_STATE_NAMES:
            raise RuntimeError(f"Unexpected state_names_json in {episode_path}: {state_names}")

        timestamps_ns = np.asarray(h5_file["timestamps/relative_ns"], dtype=np.int64)
        left_tcp_pose = np.asarray(h5_file["observations/left/tcp_pose"], dtype=np.float32)
        right_tcp_pose = np.asarray(h5_file["observations/right/tcp_pose"], dtype=np.float32)
        left_gripper_width = np.asarray(h5_file["observations/left/gripper_width"], dtype=np.float32)[..., None]
        right_gripper_width = np.asarray(h5_file["observations/right/gripper_width"], dtype=np.float32)[..., None]

    if left_tcp_pose.shape[0] != len(timestamps_ns) or right_tcp_pose.shape[0] != len(timestamps_ns):
        raise RuntimeError("Pose/timestamp length mismatch in episode.")

    episode = {
        "robot0_eef_pos": np.ascontiguousarray(left_tcp_pose[:, :3], dtype=np.float32),
        "robot0_eef_rot_axis_angle": np.ascontiguousarray(left_tcp_pose[:, 3:], dtype=np.float32),
        "robot0_gripper_width": np.ascontiguousarray(left_gripper_width, dtype=np.float32),
        "robot1_eef_pos": np.ascontiguousarray(right_tcp_pose[:, :3], dtype=np.float32),
        "robot1_eef_rot_axis_angle": np.ascontiguousarray(right_tcp_pose[:, 3:], dtype=np.float32),
        "robot1_gripper_width": np.ascontiguousarray(right_gripper_width, dtype=np.float32),
    }
    return episode, timestamps_ns


def build_sampler(task_cfg: Dict[str, Any], episode: Dict[str, np.ndarray]) -> SequenceSampler:
    shape_meta = task_cfg["shape_meta"]
    obs_shape_meta = shape_meta["obs"]

    lowdim_keys: List[str] = []
    key_horizon: Dict[str, Any] = {}
    key_latency_steps: Dict[str, Any] = {}
    key_down_sample_steps: Dict[str, Any] = {}
    for key, attr in obs_shape_meta.items():
        if attr.get("type", "low_dim") != "low_dim":
            continue
        lowdim_keys.append(key)
        key_horizon[key] = attr["horizon"]
        key_latency_steps[key] = attr["latency_steps"]
        key_down_sample_steps[key] = attr["down_sample_steps"]

    key_horizon["action"] = shape_meta["action"]["horizon"]
    key_latency_steps["action"] = shape_meta["action"]["latency_steps"]
    key_down_sample_steps["action"] = shape_meta["action"]["down_sample_steps"]

    sampler_lowdim_keys = [key for key in lowdim_keys if "wrt" not in key]

    replay_buffer = ReplayBuffer.create_empty_numpy()
    replay_buffer.add_episode(episode)

    sampler = SequenceSampler(
        shape_meta=shape_meta,
        replay_buffer=replay_buffer,
        rgb_keys=[],
        lowdim_keys=sampler_lowdim_keys,
        key_horizon=key_horizon,
        key_latency_steps=key_latency_steps,
        key_down_sample_steps=key_down_sample_steps,
        episode_mask=None,
        action_padding=task_cfg["dataset"]["action_padding"],
        repeat_frame_prob=0.0,
        max_duration=None,
    )
    return sampler


def convert_action_chunk_to_relative(
    sample: Dict[str, np.ndarray],
    sampler_lowdim_keys: List[str],
    action_pose_repr: str,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    obs_abs = {}
    for key in sampler_lowdim_keys:
        obs_abs[key] = np.asarray(sample[key], dtype=np.float32).copy()

    action_abs = np.asarray(sample["action"], dtype=np.float32).copy()
    num_robot = len([key for key in sampler_lowdim_keys if key.endswith("eef_pos")])

    action_rows = []
    for robot_id in range(num_robot):
        pose_mat = pose_to_mat(
            np.concatenate(
                [
                    obs_abs[f"robot{robot_id}_eef_pos"],
                    obs_abs[f"robot{robot_id}_eef_rot_axis_angle"],
                ],
                axis=-1,
            )
        )
        action_mat = pose_to_mat(action_abs[..., 7 * robot_id : 7 * robot_id + 6])
        action_pose_mat = convert_pose_mat_rep(
            action_mat,
            base_pose_mat=pose_mat[-1],
            pose_rep=action_pose_repr,
            backward=False,
        )
        action_pose = mat_to_pose10d(action_pose_mat)
        action_gripper = action_abs[..., 7 * robot_id + 6 : 7 * robot_id + 7]
        action_rows.append(np.concatenate([action_pose, action_gripper], axis=-1))

    action_model = np.concatenate(action_rows, axis=-1).astype(np.float32)
    return obs_abs, action_model


def compute_action_indices(
    current_idx: int,
    end_idx: int,
    horizon: int,
    down_sample_steps: int,
) -> np.ndarray:
    slice_end = min(end_idx, current_idx + (horizon - 1) * down_sample_steps + 1)
    return np.arange(current_idx, slice_end, down_sample_steps, dtype=np.int64)


def reconstruct_action_from_model(
    action_model: np.ndarray,
    obs_abs: Dict[str, np.ndarray],
    action_pose_repr: str,
) -> np.ndarray:
    n_robots = action_model.shape[-1] // 10
    env_action = []
    for robot_idx in range(n_robots):
        pose_mat = pose_to_mat(
            np.concatenate(
                [
                    obs_abs[f"robot{robot_idx}_eef_pos"][-1],
                    obs_abs[f"robot{robot_idx}_eef_rot_axis_angle"][-1],
                ],
                axis=-1,
            )
        )
        start = robot_idx * 10
        action_pose10d = action_model[..., start : start + 9]
        action_grip = action_model[..., start + 9 : start + 10]
        action_pose_mat = pose10d_to_mat(action_pose10d)
        action_mat = convert_pose_mat_rep(
            action_pose_mat,
            base_pose_mat=pose_mat,
            pose_rep=action_pose_repr,
            backward=True,
        )
        action_pose = mat_to_pose(action_mat)
        env_action.append(action_pose)
        env_action.append(action_grip)
    return np.concatenate(env_action, axis=-1).astype(np.float32)


def flatten_array(prefix: str, arr: np.ndarray, row: Dict[str, Any]) -> None:
    arr = np.asarray(arr)
    if arr.ndim == 0:
        row[prefix] = arr.item()
        return
    for index in np.ndindex(arr.shape):
        key = prefix + "__" + "_".join(str(x) for x in index)
        row[key] = arr[index].item()


def write_csv(
    csv_path: pathlib.Path,
    *,
    anchor_indices: np.ndarray,
    action_indices: np.ndarray,
    action_timestamps_ns: np.ndarray,
    anchor_timestamps_ns: np.ndarray,
    anchor_pose_store: np.ndarray,
    action_model: np.ndarray,
) -> None:
    rows: List[Dict[str, Any]] = []
    for sample_idx in range(len(anchor_indices)):
        row: Dict[str, Any] = {
            "sample_idx": int(sample_idx),
            "anchor_index": int(anchor_indices[sample_idx]),
            "anchor_timestamp_ns": int(anchor_timestamps_ns[sample_idx]),
        }
        flatten_array("anchor_pose", anchor_pose_store[sample_idx], row)
        flatten_array("action_index", action_indices[sample_idx], row)
        flatten_array("action_timestamp_ns", action_timestamps_ns[sample_idx], row)
        flatten_array("action_chunk", action_model[sample_idx], row)
        rows.append(row)

    fieldnames = list(rows[0].keys()) if rows else []
    with csv_path.open("w", newline="", encoding="utf-8") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export UMI-style relative action chunks from collected episode.hdf5."
    )
    parser.add_argument(
        "--episode",
        "-e",
        required=True,
        help="Path to episode.hdf5 or its containing run directory.",
    )
    parser.add_argument(
        "--task-config",
        "-c",
        default=os.path.join(
            ROOT_DIR,
            "diffusion_policy",
            "config",
            "task",
            "umi_bimanual_xarm_3cam_with_wrt.yaml",
        ),
        help="Path to UMI task config or full training config.",
    )
    parser.add_argument(
        "--output-prefix",
        "-o",
        default=None,
        help="Output file prefix. Defaults next to episode as <demo>_umi_relative_action_chunks.",
    )
    args = parser.parse_args()

    episode_path = resolve_episode_path(args.episode)
    task_cfg = resolve_task_cfg(args.task_config)
    episode, timestamps_ns = load_episode_arrays(episode_path)
    sampler = build_sampler(task_cfg, episode)

    action_pose_repr = task_cfg["pose_repr"]["action_pose_repr"]
    obs_shape_meta = task_cfg["shape_meta"]["obs"]
    obs_ref_attr = obs_shape_meta["robot0_eef_pos"]
    action_attr = task_cfg["shape_meta"]["action"]
    sampler_lowdim_keys = [key for key in episode.keys()]

    prefix = args.output_prefix
    if prefix is None:
        prefix = str(episode_path.parent / f"{episode_path.parent.name}_umi_relative_action_chunks")
    output_prefix = pathlib.Path(prefix).expanduser().resolve()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    n_samples = len(sampler)
    anchor_indices = np.zeros((n_samples,), dtype=np.int64)
    anchor_timestamps_store = np.zeros((n_samples,), dtype=np.int64)
    anchor_pose_store = np.zeros((n_samples, 14), dtype=np.float32)
    action_indices = np.zeros((n_samples, action_attr["horizon"]), dtype=np.int64)
    action_timestamps_store = np.zeros((n_samples, action_attr["horizon"]), dtype=np.int64)
    action_model_store = np.zeros((n_samples, action_attr["horizon"], action_attr["shape"][0]), dtype=np.float32)
    reconstruction_error = np.zeros((n_samples,), dtype=np.float32)

    for sample_idx in range(n_samples):
        current_idx, start_idx, end_idx, _ = sampler.indices[sample_idx]
        sampled = sampler.sample_sequence(sample_idx)
        obs_abs, action_model = convert_action_chunk_to_relative(
            sample=sampled,
            sampler_lowdim_keys=sampler_lowdim_keys,
            action_pose_repr=action_pose_repr,
        )

        anchor_indices[sample_idx] = current_idx
        anchor_timestamps_store[sample_idx] = timestamps_ns[current_idx]
        anchor_pose_store[sample_idx] = np.concatenate(
            [
                obs_abs["robot0_eef_pos"][-1],
                obs_abs["robot0_eef_rot_axis_angle"][-1],
                obs_abs["robot0_gripper_width"][-1],
                obs_abs["robot1_eef_pos"][-1],
                obs_abs["robot1_eef_rot_axis_angle"][-1],
                obs_abs["robot1_gripper_width"][-1],
            ],
            axis=-1,
        ).astype(np.float32)
        this_action_indices = compute_action_indices(
            current_idx=current_idx,
            end_idx=end_idx,
            horizon=action_attr["horizon"],
            down_sample_steps=action_attr["down_sample_steps"],
        )
        action_indices[sample_idx] = this_action_indices
        action_timestamps_store[sample_idx] = timestamps_ns[this_action_indices]

        action_model_store[sample_idx] = action_model

        action_abs_rows = []
        for robot_idx in range(2):
            action_abs_rows.append(
                sampled["action"][..., 7 * robot_idx : 7 * robot_idx + 7].astype(np.float32)
            )
        action_abs = np.concatenate(action_abs_rows, axis=-1)

        recon_env_obs = {
            "robot0_eef_pos": obs_abs["robot0_eef_pos"],
            "robot0_eef_rot_axis_angle": obs_abs["robot0_eef_rot_axis_angle"],
            "robot0_gripper_width": obs_abs["robot0_gripper_width"],
            "robot1_eef_pos": obs_abs["robot1_eef_pos"],
            "robot1_eef_rot_axis_angle": obs_abs["robot1_eef_rot_axis_angle"],
            "robot1_gripper_width": obs_abs["robot1_gripper_width"],
        }
        reconstructed = reconstruct_action_from_model(action_model, recon_env_obs, action_pose_repr)
        reconstruction_error[sample_idx] = float(np.max(np.abs(reconstructed - action_abs)))

    metadata = {
        "episode": str(episode_path),
        "task_config": str(pathlib.Path(args.task_config).expanduser().resolve()),
        "num_valid_samples": int(n_samples),
        "num_episode_steps": int(len(timestamps_ns)),
        "action_pose_repr": action_pose_repr,
        "obs_horizon": int(obs_ref_attr["horizon"]),
        "obs_down_sample_steps": int(obs_ref_attr["down_sample_steps"]),
        "action_horizon": int(action_attr["horizon"]),
        "action_down_sample_steps": int(action_attr["down_sample_steps"]),
        "action_dim": int(action_attr["shape"][0]),
        "anchor_pose_dim": 14,
        "anchor_pose_layout": [
            "robot0_pos3",
            "robot0_rotvec3",
            "robot0_gripper1",
            "robot1_pos3",
            "robot1_rotvec3",
            "robot1_gripper1",
        ],
        "action_layout": [
            "robot0_pos3",
            "robot0_rot6d6",
            "robot0_gripper1",
            "robot1_pos3",
            "robot1_rot6d6",
            "robot1_gripper1",
        ],
        "max_reconstruction_abs_error": float(np.max(reconstruction_error)) if len(reconstruction_error) else 0.0,
    }
    with (pathlib.Path(str(output_prefix) + ".json")).open("w", encoding="utf-8") as file_obj:
        json.dump(metadata, file_obj, indent=2)
        file_obj.write("\n")

    write_csv(
        pathlib.Path(str(output_prefix) + ".csv"),
        anchor_indices=anchor_indices,
        anchor_timestamps_ns=anchor_timestamps_store,
        anchor_pose_store=anchor_pose_store,
        action_indices=action_indices,
        action_timestamps_ns=action_timestamps_store,
        action_model=action_model_store,
    )

    print(f"wrote_json={output_prefix}.json")
    print(f"wrote_csv={output_prefix}.csv")
    print(f"num_valid_samples={n_samples}")
    print(f"max_reconstruction_abs_error={metadata['max_reconstruction_abs_error']:.8f}")


if __name__ == "__main__":
    main()
