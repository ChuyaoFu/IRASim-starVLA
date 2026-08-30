# Muka Franka Home profile

`muka_franka_home_profile.json` is calibrated from the first frame of every
episode in the StarVLA training split (551 episodes). It is specific to the
Muka Franka setup, robot-base coordinate frame, tool transform, and camera
mounts used to collect `franka-data`; it is not a factory Franka home pose.

Episode starts form a distribution rather than one exact pose. The
profile therefore contains both:

- `training_start_reference`: the coordinate-wise position median and SO(3)
  rotation mean used to describe the distribution.
- `home`: episode 316, the observed starting configuration nearest that
  reference after normalizing Cartesian and rotation distances. Its EEF pose
  and seven joint angles are from the same real frame, so the profile does not
  combine incompatible independently averaged joint values.

For a physical reset, use a separately validated slow joint-space controller
to approach `home.joint_position_rad`, command the gripper to
`home.gripper_width_m`, and verify the resulting EEF pose before enabling
policy actions. Collision checking, joint limits, velocity limits, and an
emergency stop remain the responsibility of the robot controller. The profile
does not send hardware commands.

Important action contract:

- pose is absolute `[x, y, z, roll, pitch, yaw]`, not a delta;
- position is in metres in the robot-base frame;
- rotation is extrinsic XYZ/RPY in radians (`R = Rz @ Ry @ Rx`);
- quaternion entries in the profile are ordered `x, y, z, w`;
- the gripper value is continuous closedness (`0=open`, `1=closed`);
- policy input camera order is `left`, then `left_wrist`;
- control/data rate is 15 Hz.

Recompute the profile after changing the dataset or split:

```bash
python examples/realRobots/MukaFranka/eval_files/calibrate_home_profile.py \
  --dataset-root /path/to/franka-data \
  --output examples/realRobots/MukaFranka/eval_files/muka_franka_home_profile.json
```

Run without `--output` to inspect the deterministic JSON without changing a
file.
