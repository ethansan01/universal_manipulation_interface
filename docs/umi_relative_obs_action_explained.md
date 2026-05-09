# UMI Relative Observation And Action Explained

This note explains how UMI uses absolute TCP poses from the dataset and turns them into relative observations and relative actions during training.

This matches the current setup:

- dataset stores absolute robot state
- `UmiDataset` computes relative proprioception at load time
- current task config:
  - `low_dim_obs_horizon = 2`
  - `img_obs_horizon = 2`
  - `obs_down_sample_steps = 3`
  - `action_horizon = 16`
  - `obs_pose_repr = relative`
  - `action_pose_repr = relative`

## Short Version

UMI stores **absolute** poses on disk, then builds **relative** observations and **relative** actions from them at training time.

Both use the same anchor pose:

```text
anchor = current TCP pose at time t
```

But they use different timestamps:

- observation = past/current poses relative to the anchor
- action = current/future poses relative to the anchor

So they come from the same raw pose stream, but they are not the same tensor.

## Two Layers: Absolute On Disk, Relative In Training

### Layer 1: Stored dataset

Replay buffer stores absolute robot state:

- `robot0_eef_pos`
- `robot0_eef_rot_axis_angle`
- `robot0_gripper_width`
- `robot1_eef_pos`
- `robot1_eef_rot_axis_angle`
- `robot1_gripper_width`

These are absolute values in the dataset frame.

### Layer 2: Training sample

When `UmiDataset.__getitem__` builds one sample:

1. pick current time index `t`
2. gather a small observation window around `t`
3. gather a future action chunk starting at `t`
4. convert those absolute TCP poses into relative TCP poses using the same anchor pose at time `t`

The model sees this relative representation, not the raw absolute one.

## What "Relative" Means

For TCP poses, "relative" means SE(3) transform math:

```text
T_rel = inverse(T_anchor) @ T_target
```

This is different from subtracting pose vectors elementwise.

For position only:

```text
p_rel = p_target - p_anchor
```

works, but for full 6DoF pose, rotation must also be transformed correctly.

## Easy Example With Only 1D Position

Ignore rotation for a moment.

Suppose absolute TCP x-position over time is:

```text
t=0  x=10
t=1  x=11
t=2  x=13
t=3  x=14
t=4  x=15
```

Pick current time:

```text
anchor time t = 2
anchor x = 13
```

### Relative observation

If the obs window contains times `[1, 2]`, relative obs is:

```text
x_obs_rel = [11 - 13, 13 - 13] = [-2, 0]
```

### Relative action

If the action chunk contains times `[2, 3, 4]`, relative action is:

```text
x_act_rel = [13 - 13, 14 - 13, 15 - 13] = [0, 1, 2]
```

So:

- same anchor
- same raw absolute stream
- different timestamps
- different result

They only match at the current step:

```text
13 - 13 = 0
```

## Exact Timeline For The Current Config

Current config:

```text
low_dim_obs_horizon = 2
img_obs_horizon = 2
obs_down_sample_steps = 3
action_horizon = 16
action down_sample_steps = 3
```

If current anchor time is `t`, then:

### Low-dimensional observation times

```text
[t-3, t]
```

### Image observation times

```text
[t-3, t]
```

### Action times

```text
[t, t+3, t+6, ..., t+45]
```

So one current sample looks like:

```text
obs:    [t-3, t]
action: [t, t+3, t+6, ..., t+45]
anchor:  t
```

After relative conversion:

### Relative observation

```text
[
  inverse(T_t) @ T_{t-3},
  inverse(T_t) @ T_t
]
```

### Relative action

```text
[
  inverse(T_t) @ T_t,
  inverse(T_t) @ T_{t+3},
  inverse(T_t) @ T_{t+6},
  ...,
  inverse(T_t) @ T_{t+45}
]
```

That is the main reason relative obs and relative action are related but not identical.

## What `obs_down_sample_steps = 3` Means

This is a temporal stride.

It means UMI does not take consecutive timesteps for the sequence. It skips by 3.

Examples:

- horizon 2, stride 1:
  - `[t-1, t]`
- horizon 2, stride 3:
  - `[t-3, t]`

This applies to:

- image observations
- low-dimensional observations
- action chunk

It does **not** mean:

- image resize
- frame rate conversion in raw files
- action scaling

It is just which timesteps are sampled into one training example.

## What `low_dim_obs_horizon = 2` Means

It means each low-dimensional observation key gives the model 2 timesteps of history.

For example, for:

- `robot0_eef_pos`
- `robot0_eef_rot_axis_angle`
- `robot0_gripper_width`

the model sees two values per training sample.

With:

- `low_dim_obs_horizon = 2`
- `obs_down_sample_steps = 3`

the sampled low-dim times are:

```text
[t-3, t]
```

So the model sees:

- one earlier state
- one current state

## Why The First Step Can Still Be Used

At the first timestep of an episode, there is no previous pose.

UMI handles this by padding or clipping at episode start.

Suppose:

```text
t = 0
```

The ideal obs times would be:

```text
[t-3, t] = [-3, 0]
```

But `-3` is outside the episode, so sampler clips it to:

```text
[0, 0]
```

So absolute obs poses become:

```text
[T_0, T_0]
```

And relative self obs becomes:

```text
[
  inverse(T_0) @ T_0,
  inverse(T_0) @ T_0
]
=
[
  I,
  I
]
```

So yes:

- first sample has valid relative action chunk
- self-relative observation history is padded and degenerate

That is expected.

## First Few Anchors In One Episode

With current config:

### Anchor `t = 0`

```text
obs times:    [0, 0]
action times: [0, 3, 6, ..., 45]
```

### Anchor `t = 1`

```text
obs times:    [0, 1]
action times: [1, 4, 7, ..., 46]
```

### Anchor `t = 2`

```text
obs times:    [0, 2]
action times: [2, 5, 8, ..., 47]
```

### Anchor `t = 3`

```text
obs times:    [0, 3]
action times: [3, 6, 9, ..., 48]
```

### Anchor `t = 4`

```text
obs times:    [1, 4]
action times: [4, 7, 10, ..., 49]
```

True full past spacing starts once the anchor is at least 3 steps into the episode.

## Why End Of Episode Is Different

Beginning of episode:

- past can be padded or clipped
- sample is still usable

End of episode:

- future action chunk must be long enough
- if not long enough, sample is dropped

With:

```text
action_horizon = 16
down_sample_steps = 3
```

the last action chunk needs to reach:

```text
t + 45
```

So anchors too close to end of episode are rejected when `action_padding = False`.

## Why Gripper Is Different

TCP pose is converted to a relative transform.

Gripper width is kept as an absolute scalar.

So one arm's action vector is:

```text
[relative_pos(3), relative_rot6d(6), absolute_gripper_width(1)]
```

That is why one robot contributes 10 action dimensions, and two robots contribute 20.

## Summary

UMI does not store "relative action" or "relative observation" in the dataset file.

Instead it stores absolute state and builds relative training targets on the fly.

The key distinction is:

- relative observation = past/current window relative to the current pose
- relative action = current/future window relative to the current pose

So they use the same raw data and the same anchor, but different time slices.

That is why they are closely related, but not identical.
