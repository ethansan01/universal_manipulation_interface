# HDF5 Relative Action Chunk Export

This note explains how to use:

- [scripts/export_hdf5_umi_reference_chunks.py](/home/yiheng/universal_manipulation_interface/scripts/export_hdf5_umi_reference_chunks.py)
- [scripts/read_umi_relative_action_chunk.py](/home/yiheng/universal_manipulation_interface/scripts/read_umi_relative_action_chunk.py)
- [requirements_convert_hdf5_replay_traj.txt](/home/yiheng/universal_manipulation_interface/requirements_convert_hdf5_replay_traj.txt)

for offline replay / inference-stack debugging.

Goal:

- start from collected `episode.hdf5`
- convert recorded absolute TCP motion into UMI-style relative action chunks
- save chunks to CSV
- read CSV on real robot side
- convert relative chunk back into absolute robot targets using current live robot pose

This is **not** checkpoint inference.

This is only:

```text
recorded absolute demo -> relative action chunks -> your robot runtime -> absolute targets
```

## Minimal Install

If you only want HDF5 export / CSV+JSON read / relative-to-absolute decode:

```bash
pip install -r requirements_convert_hdf5_replay_traj.txt
```

## What Export Script Does

Script reads:

- one `episode.hdf5`
- one UMI task config

Current intended config:

- [diffusion_policy/config/task/umi_bimanual_xarm_3cam_with_wrt.yaml](/home/yiheng/universal_manipulation_interface/diffusion_policy/config/task/umi_bimanual_xarm_3cam_with_wrt.yaml)

From that config, script uses:

- `action_horizon = 16`
- `obs_down_sample_steps = 3`
- `action_pose_repr = relative`

For each valid anchor timestep `t`, script:

1. takes current absolute TCP pose at `t` for both arms
2. takes future absolute action chunk at:

```text
[t, t+3, t+6, ..., t+45]
```

3. converts each future absolute TCP pose into relative pose wrt current pose at `t`
4. converts rotation into 6D representation
5. keeps gripper width as absolute scalar
6. writes one CSV row for that chunk

So each exported row is equivalent to:

```text
fake checkpoint action output
```

without running model.

## Output Files

Script writes:

- `...csv`
- `...json`

### CSV

One row per valid anchor timestep.

Important columns:

- `sample_idx`
- `anchor_index`
- `anchor_timestamp_ns`
- `anchor_pose__0 ... anchor_pose__13`
- `action_index__0 ... action_index__15`
- `action_timestamp_ns__0 ... action_timestamp_ns__15`
- `action_chunk__...`

### JSON

Metadata file tells robot reader how to interpret CSV.

Important fields:

- `action_horizon`
- `action_down_sample_steps`
- `action_dim`
- `action_pose_repr`
- `anchor_pose_dim`
- `anchor_pose_layout`
- `action_layout`

Do **not** hardcode these in robot script if avoidable. Read JSON.

## Data Layout

### Anchor pose

`anchor_pose` has 14 dims:

```text
[
  robot0_pos3,
  robot0_rotvec3,
  robot0_gripper1,
  robot1_pos3,
  robot1_rotvec3,
  robot1_gripper1
]
```

So:

```text
3 + 3 + 1 + 3 + 3 + 1 = 14
```

This is only for reference / debugging.

Real replay should use **current live robot pose** as anchor, not recorded anchor pose.

### Action chunk

Each chunk step has 20 dims:

```text
[
  robot0_rel_pos3,
  robot0_rel_rot6d6,
  robot0_gripper1,
  robot1_rel_pos3,
  robot1_rel_rot6d6,
  robot1_gripper1
]
```

So:

```text
10 dims per arm
20 dims total
```

Whole chunk shape:

```text
[16, 20]
```

Flattened in CSV as:

```text
action_chunk__step_dim
```

step-major order.

## Why This Works

UMI training uses relative actions:

```text
T_rel = inv(T_anchor) @ T_target
```

Exporter does same thing, but source `T_target` comes from recorded HDF5 demo.

So CSV chunk is exactly same type of thing checkpoint would output:

- relative pose chunk
- not executable absolute pose chunk

Your real robot runtime must do inverse:

```text
T_target = T_anchor @ T_rel
```

where `T_anchor` is **live current robot pose** at replay start.

## What Robot Runtime Must Do

Robot runtime needs 4 steps.

### 1. Load metadata

Read JSON first.

Use:

- `action_horizon`
- `action_dim`
- `action_pose_repr`
- `action_layout`

### 2. Load one CSV row

Pick one `sample_idx`.

Rebuild action chunk:

```text
flat action_chunk -> reshape to [16, 20]
```

### 3. Get live current anchor pose

At replay start, read current TCP pose from robot for both arms:

```text
robot0: [x, y, z, rx, ry, rz, gripper]
robot1: [x, y, z, rx, ry, rz, gripper]
```

This is replay anchor.

Do **not** use recorded `anchor_pose` unless you only want offline comparison.

### 4. Decode relative chunk to absolute targets

For each step and each arm:

1. split `pos3 + rot6d6 + gripper1`
2. convert `rot6d -> rotmat`
3. build relative pose matrix
4. compute:

```text
T_abs = T_anchor @ T_rel
```

5. convert back to executable `pose6 = [x, y, z, rx, ry, rz]`
6. append gripper width

Result per step:

```text
[robot0_pose6, robot0_gripper, robot1_pose6, robot1_gripper]
```

shape:

```text
[14]
```

whole decoded chunk:

```text
[16, 14]
```

That is what you send to robot controller.

## Minimal Reader Logic

Pseudo-code:

```python
meta = load_json("chunks.json")
row = load_csv_row("chunks.csv", sample_idx=k)

H = meta["action_horizon"]          # 16
D = meta["action_dim"]              # 20

chunk_flat = read_action_chunk_columns(row)
rel_chunk = chunk_flat.reshape(H, D)

live_anchor = get_live_robot_anchor()   # [14] for two arms

abs_chunk = decode_relative_chunk(
    rel_chunk=rel_chunk,
    live_anchor=live_anchor
)                                       # [16, 14]

send_to_robot(abs_chunk)
```

Repository also now has ready example reader:

```bash
python scripts/read_umi_relative_action_chunk.py \
  --csv /path/to/demo_umi_relative_action_chunks.csv \
  --meta /path/to/demo_umi_relative_action_chunks.json \
  --sample-idx 0
```

This writes decoded absolute target CSV with shape `[16,14]`.

## Important Constraint

This exporter uses task config:

- `umi_bimanual_xarm_3cam_with_wrt.yaml`

But exported action chunk itself does **not** include `wrt` observation keys.

Reason:

- `wrt` keys are observation features
- this exporter only writes action chunks

So for this tool:

- `with_wrt` config affects training/inference obs path
- not exported action chunk structure

## Example Command

```bash
python scripts/export_hdf5_umi_reference_chunks.py \
  --episode /path/to/demo/episode.hdf5 \
  --task-config /home/yiheng/universal_manipulation_interface/diffusion_policy/config/task/umi_bimanual_xarm_3cam_with_wrt.yaml
```

## Recommended Real-Robot Bringup Order

1. run exporter on one demo
2. write CSV/JSON reader
3. load one row and reshape chunk to `[16,20]`
4. decode using **recorded** `anchor_pose` first, offline sanity check
5. verify decoded chunk looks like demo motion
6. then switch anchor source to **live robot pose**
7. run slow replay on robot

## Common Mistakes

- using recorded anchor pose instead of live anchor pose during real replay
- forgetting chunk shape is `[16,20]`
- forgetting output executable shape is `[16,14]`
- treating rotation 6D as rotvec directly
- hardcoding horizon/stride instead of reading JSON
- assuming `with_wrt` changes action format
