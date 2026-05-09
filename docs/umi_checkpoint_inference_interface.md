# UMI Checkpoint Inference Interface

This document explains how a trained UMI checkpoint is used at inference time:

- what is stored in the checkpoint
- how the checkpoint is loaded
- what observation format the policy expects
- what the policy outputs
- how to convert that output into real robot commands
- what parts of the UMI real-eval stack are reusable vs hardware-specific

Focus here:

- bimanual checkpoint
- 3 cameras
- no cross-arm `wrt` observation keys
- relative observation pose
- relative action pose

## Short Version

At inference time, UMI does this:

1. load checkpoint and config
2. collect recent image + robot history from live environment
3. convert raw absolute robot history into model-ready relative observation features
4. run `policy.predict_action(obs_dict)`
5. get action chunk in model space:
   - per arm: `pos3 + rot6d6 + gripper1`
6. convert that chunk back into executable absolute robot targets:
   - per arm: `pose6 + gripper1`
7. schedule those commands on the robot controller

So the policy does **not** directly emit executable `pose6`.

It emits model-space action:

```text
relative position + relative 6D rotation + absolute gripper width
```

and UMI converts that back into:

```text
absolute TCP pose6 + gripper width
```

## Relevant Code Paths

### Checkpoint loading and real eval

- [eval_real_bimanual_umi.py](/home/yiheng/universal_manipulation_interface/scripts_real/eval_real_bimanual_umi.py)

### Real observation formatting

- [real_inference_util.py](/home/yiheng/universal_manipulation_interface/umi/real_world/real_inference_util.py)

### Live environment interface

- [bimanual_umi_env.py](/home/yiheng/universal_manipulation_interface/umi/real_world/bimanual_umi_env.py)

## 1. What Is Inside The Checkpoint

UMI checkpoint is a `.ckpt` file containing a payload saved by the workspace.

Real eval script does:

- if input path is a run directory, append `checkpoints/latest.ckpt`
- load payload with `torch.load(..., pickle_module=dill)`
- extract `payload['cfg']`
- rebuild workspace from that config
- load model state

See:

- [eval_real_bimanual_umi.py:160-165](/home/yiheng/universal_manipulation_interface/scripts_real/eval_real_bimanual_umi.py:160)
- [eval_real_bimanual_umi.py:266-277](/home/yiheng/universal_manipulation_interface/scripts_real/eval_real_bimanual_umi.py:266)

Important consequence:

- checkpoint carries training config
- inference code can discover:
  - model class
  - task schema
  - observation keys
  - action shape
  - pose representation

## 2. What Observation Format The Policy Expects

Policy expects an `obs_dict` matching `cfg.task.shape_meta.obs`.

For current task config:

- [umi_bimanual_xarm_3cam.yaml](/home/yiheng/universal_manipulation_interface/diffusion_policy/config/task/umi_bimanual_xarm_3cam.yaml)

model expects keys:

- `camera0_rgb`
- `camera1_rgb`
- `camera2_rgb`
- `robot0_eef_pos`
- `robot0_eef_rot_axis_angle`
- `robot0_gripper_width`
- `robot1_eef_pos`
- `robot1_eef_rot_axis_angle`
- `robot1_gripper_width`

Key horizons:

- images: `2`
- low-dimensional robot obs: `2`

So one inference call uses short history, not a single frame.

## 3. Raw Environment Observation Format

Live environment returns raw observation history through:

- [BimanualUmiEnv.get_obs](/home/yiheng/universal_manipulation_interface/umi/real_world/bimanual_umi_env.py:352)

Raw output contains:

- `camera{i}_rgb`: shape `[T, H, W, C]`
- `robot{i}_eef_pos`: shape `[T, 3]`
- `robot{i}_eef_rot_axis_angle`: shape `[T, 3]`
- `robot{i}_gripper_width`: shape `[T, 1]`
- `timestamp`: shape `[T]`

Here:

- robot rotation is still rotvec / axis-angle with 3 dims
- robot pose is still absolute
- image is still channel-last

This is **not yet** model-ready.

## 4. How Raw Observation Becomes Model Input

UMI formats real observation with:

- [get_real_umi_obs_dict](/home/yiheng/universal_manipulation_interface/umi/real_world/real_inference_util.py:62)

That function does three important things.

### 4.1 Image processing

For each camera key:

- resize to target resolution from `shape_meta`
- convert `uint8` to `float32 / 255`
- convert from `THWC` to `TCHW`

### 4.2 Self-pose relative conversion

For each robot:

1. build pose matrices from absolute `pos3 + rotvec3`
2. use latest pose in observation window as anchor
3. convert to relative representation
4. convert from pose matrix to `pose10d = pos3 + rot6d6`

See:

- [real_inference_util.py:100-117](/home/yiheng/universal_manipulation_interface/umi/real_world/real_inference_util.py:100)

Important note:

- output key name still says `*_rot_axis_angle`
- but after conversion it actually contains **6D rotation representation**

### 4.3 Optional cross-arm relative conversion

UMI code can also compute:

- `robot0_eef_pos_wrt1`
- `robot0_eef_rot_axis_angle_wrt1`
- `robot1_eef_pos_wrt0`
- `robot1_eef_rot_axis_angle_wrt0`

See:

- [real_inference_util.py:119-147](/home/yiheng/universal_manipulation_interface/umi/real_world/real_inference_util.py:119)

For your current no-`wrt` config, these keys are not needed by the model.

## 5. Final Model Input Shape For Current Task

After formatting and adding batch dimension, one policy call sees:

- `camera0_rgb`: `[B, 2, 3, 224, 224]`
- `camera1_rgb`: `[B, 2, 3, 224, 224]`
- `camera2_rgb`: `[B, 2, 3, 224, 224]`
- `robot0_eef_pos`: `[B, 2, 3]`
- `robot0_eef_rot_axis_angle`: `[B, 2, 6]`
- `robot0_gripper_width`: `[B, 2, 1]`
- `robot1_eef_pos`: `[B, 2, 3]`
- `robot1_eef_rot_axis_angle`: `[B, 2, 6]`
- `robot1_gripper_width`: `[B, 2, 1]`

Typically:

```text
B = 1
```

for real-time inference.

## 6. What `policy.predict_action(...)` Returns

UMI real eval calls:

- [eval_real_bimanual_umi.py:529-538](/home/yiheng/universal_manipulation_interface/scripts_real/eval_real_bimanual_umi.py:529)

Specifically:

```python
result = policy.predict_action(obs_dict)
raw_action = result['action_pred'][0].detach().cpu().numpy()
```

For current task:

- `action_horizon = 16`
- action dim = `20`

So:

```text
raw_action.shape = [16, 20]
```

This is **model-space** action.

## 7. Meaning Of The 20 Action Dimensions

Per arm, UMI action is:

```text
[relative position(3), relative rotation 6D(6), gripper width(1)]
```

So one arm contributes:

```text
3 + 6 + 1 = 10
```

Two arms:

```text
10 + 10 = 20
```

So one timestep of policy output is:

```text
[
  robot0_pos3,
  robot0_rot6d6,
  robot0_gripper1,
  robot1_pos3,
  robot1_rot6d6,
  robot1_gripper1
]
```

## 8. How To Convert Policy Output Into Executable Robot Commands

UMI uses:

- [get_real_umi_action](/home/yiheng/universal_manipulation_interface/umi/real_world/real_inference_util.py:173)

This function bridges model-space to robot-space.

It does:

1. split each arm's 10 dims into:
   - pose10d = `pos3 + rot6d6`
   - gripper scalar
2. convert `pose10d -> pose matrix`
3. look up current absolute TCP pose from live env observation
4. invert the relative representation using current TCP as anchor
5. convert resulting pose matrix into executable `pose6 = [x,y,z,rx,ry,rz]`
6. concatenate gripper width

### Input to `get_real_umi_action`

```text
[16, 20]
```

### Output from `get_real_umi_action`

```text
[16, 14]
```

because each robot becomes:

```text
pose6 + gripper1 = 7
```

and two robots become:

```text
7 + 7 = 14
```

## 9. Final Robot Command Format

After conversion, one action row is:

```text
[
  robot0_x,
  robot0_y,
  robot0_z,
  robot0_rx,
  robot0_ry,
  robot0_rz,
  robot0_gripper,
  robot1_x,
  robot1_y,
  robot1_z,
  robot1_rx,
  robot1_ry,
  robot1_rz,
  robot1_gripper
]
```

That is exactly the format expected by:

- [BimanualUmiEnv.exec_actions](/home/yiheng/universal_manipulation_interface/umi/real_world/bimanual_umi_env.py:481)

which dispatches:

- pose6 to the robot controller
- gripper width to the gripper controller

## 10. Minimal End-To-End Inference Flow

Overall UMI flow:

```python
payload = torch.load(ckpt_path, map_location='cpu', pickle_module=dill)
cfg = payload['cfg']

workspace = hydra.utils.get_class(cfg._target_)(cfg)
workspace.load_payload(payload, exclude_keys=None, include_keys=None)

policy = workspace.ema_model if cfg.training.use_ema else workspace.model
policy.eval().to(device)

obs = env.get_obs()
obs_dict_np = get_real_umi_obs_dict(
    env_obs=obs,
    shape_meta=cfg.task.shape_meta,
    obs_pose_repr=cfg.task.pose_repr.obs_pose_repr,
    tx_robot1_robot0=...,
    episode_start_pose=...
)
obs_dict = dict_apply(obs_dict_np, lambda x: torch.from_numpy(x).unsqueeze(0).to(device))

result = policy.predict_action(obs_dict)
raw_action = result['action_pred'][0].detach().cpu().numpy()   # [16, 20]
env_action = get_real_umi_action(
    raw_action,
    obs,
    cfg.task.pose_repr.action_pose_repr
)                                                                # [16, 14]

env.exec_actions(actions=env_action, timestamps=...)
```

## 11. What Is Reusable For xArm Validation

Reusable even if you do not use UMI's UR5/Franka runtime:

- checkpoint loading pattern
- policy reconstruction from `cfg`
- `get_real_umi_obs_dict`
- `policy.predict_action`
- `get_real_umi_action`

These are the most important pieces for validation.

## 12. What Is Hardware-Specific

The following are not generic and need adaptation for xArm:

- robot drivers
- gripper drivers
- camera capture stack
- latency compensation constants
- action scheduling
- collision clamps / workspace safety logic
- startup / reset / teleop loop

UMI's provided environment classes are built around:

- UR5 / UR5e / Franka style controllers
- WSG gripper
- their camera setup

So for xArm, usual plan is:

1. reuse UMI model-side inference utilities
2. replace environment and low-level action execution

## 13. Important Caveat For Current No-`wrt` Task

Current task config omits cross-arm `wrt` observation keys.

That is correct because inference cannot reliably provide a shared inter-arm transform.

However, stock `get_real_umi_obs_dict()` still contains code to compute `robot*_wrt*` terms if used.

For your own runtime, safest rule is:

- only compute keys that actually exist in `cfg.task.shape_meta.obs`

This avoids hidden dependency on `tx_robot1_robot0` when the model does not need those features.

## 14. Important Caveat For Bimanual Checkpoints

Current checkpoint is still a bimanual policy.

That means:

- input expects both robots' state histories
- output predicts both robots' future action chunks

Even if only one arm is active in task, inference still needs consistent input for both arms.

If eventually you want a truly single-arm runtime:

- train a single-arm task config and policy

Otherwise, keep feeding both arms at inference time.

## 15. Shape Summary Table

### Raw live environment observation

| Key | Shape | Meaning |
|---|---:|---|
| `camera{i}_rgb` | `[T,H,W,C]` | raw image history |
| `robot{i}_eef_pos` | `[T,3]` | absolute TCP position |
| `robot{i}_eef_rot_axis_angle` | `[T,3]` | absolute TCP rotation in rotvec |
| `robot{i}_gripper_width` | `[T,1]` | gripper width |

### Model-ready observation

| Key | Shape | Meaning |
|---|---:|---|
| `camera{i}_rgb` | `[B,2,3,224,224]` | processed image history |
| `robot{i}_eef_pos` | `[B,2,3]` | relative position history |
| `robot{i}_eef_rot_axis_angle` | `[B,2,6]` | relative rotation history in 6D |
| `robot{i}_gripper_width` | `[B,2,1]` | gripper history |

### Policy output

| Tensor | Shape | Meaning |
|---|---:|---|
| `action_pred` | `[B,16,20]` | model-space action chunk |

### Robot-executable action

| Tensor | Shape | Meaning |
|---|---:|---|
| env action | `[16,14]` | absolute `pose6 + gripper1` for two arms |

## 16. Practical Recommendation

For real-robot validation with current checkpoint:

1. keep UMI checkpoint loading
2. keep UMI obs formatting and action unpack utilities
3. patch or wrap obs formatting so it does not require `wrt` keys if task config omits them
4. implement a thin xArm-specific runtime that provides:
   - `get_obs()`
   - `exec_actions()`
5. validate offline first:
   - load a checkpoint
   - feed recorded observation history
   - inspect `raw_action [16,20]`
   - inspect unpacked env action `[16,14]`
6. only then connect live execution

That keeps the policy interface identical to UMI while replacing only the robot-specific layer.
