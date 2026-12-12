# From Go2 to Go1

`go1_rl_ctsmoe` adapts the [Go2 RL Lab `lab3.0` branch](https://github.com/wty-yy/go2_rl_lab/tree/lab3.0) at commit `6c95d9f`. New Go1 tasks share the velocity-command interface, terrain definitions, reward infrastructure, and vendored PPO and CTS-MoE runners with the reference Go2 tasks. [中文](from_go2_to_go1.zh-CN.md)

| Component | Go1 adaptation |
| --- | --- |
| Articulation | Uses the Go1 USD and the `trunk` link. Go1 URDF and MuJoCo XML are provided for inspection and simulation. |
| Observations | Keeps 45 policy values per frame. History changes from 10 frames on Go2 to 5 on Go1. Privileged training observations remain separate. |
| Actions | 12 joint-position offsets with scale 0.25. The policy runs every 20 ms, with 5 ms physics steps. |
| Training actuator | Uses the Go1 DC torque–speed envelope and joint limits. Nominal Kp changes from 25 to 20, and Kd is 0.5. Inherits Go2's reset-time randomizations: ±10% PD gains, 0–4 physics steps of command delay, and ±0.035 rad of per-joint target offset. |
| Training schedule | Go1 defaults to 4,096 parallel environments. It inherits the Go2 curricula and scales iteration-based milestones by samples collected per iteration. Use `--original-curriculum` for the upstream milestones. |
| Tasks | Go1 flat PPO, mixed PPO, and mixed CTS-MoE. |
| Standalone MuJoCo | Uses Go1 nominal PD and fixed torque caps by default. An evaluation config can select the training effort model from checkpoint metadata. |

The mixed Go1 tasks expose the optional standing support term `env.rewards.still_foot_support.weight`. A negative weight penalizes per-foot support shortfall under sustained near-zero velocity commands.

A Go1 TorchScript policy handles its five-frame history internally. A Go1 ONNX export takes the flattened 225-value policy observation, and the accompanying YAML identifies the observation and action interface. Use the robot and task that match the checkpoint.

Start with the environment setup, task listing, training smoke, and Sim2Sim commands in the [README](../README.md). [Go1 asset sources](../source/go1_rl_ctsmoe/go1_rl_ctsmoe/assets/SOURCES.md) · [Full command-line reference](../README.md#cli-reference)

## Adding another robot

Go1 is the reference integration. A similar torque-controlled quadruped can reuse the velocity commands, terrain and runner. A robot with a different kinematic layout, sensor set or action type needs corresponding task and deployment adapters.

### 1. Import and bind the asset

Place its source assets in a new package under `source/`. Convert URDF to USD with the project converter if you do not already have a compatible USD.

```bash
python scripts/tools/convert_urdf.py path/to/robot.urdf /tmp/robot.usd --viz none
```

If the URDF uses `package://` references, pass `--ros-package NAME=PATH`. Inspect the USD for link and joint names, units, axes, collisions, inertias, and position limits before training. Write an Isaac Lab `ArticulationCfg` and set a standing pose and initial height. In your environment config, call `bind_robot(robot_cfg, base_link_name="your_base_link")` and bind the robot's foot/contact names. The Go1 implementation is in [assets/go1.py](../source/go1_rl_ctsmoe/go1_rl_ctsmoe/assets/go1.py) and [tasks/robot_cfg.py](../source/go1_rl_ctsmoe/go1_rl_ctsmoe/tasks/robot_cfg.py).

### 2. Define the policy interface

| Field | What to specify |
| --- | --- |
| Command | Order, coordinate frame, unit, and scale. The shared task uses body-frame forward velocity, lateral velocity, and yaw rate. |
| Policy observation | Term order, joint order, offsets, scales, clipping, and history layout. Record which signals will be measurable on the hardware. |
| Privileged observation | Training-only signals for the critic or teacher. Keep these separate from the deployment input. |
| Action | Controlled joint order, units, output scale, limits, and reference pose. For position actions, define how output is converted to a joint target. |
| Timing | Physics timestep, policy decimation, actuator update rate and command-delay units. |

The shared [velocity environment](../source/locomotion_rl_lab/locomotion_rl_lab/envs/velocity.py) uses a 12-joint quadruped layout with named feet. If names, counts, or symmetry differ, override the action and observation terms, reward and termination selectors, and the symmetry mapping. Start with PPO and leave symmetry augmentation disabled until the new mapping is validated.

### 3. Model the actuator

Define an actuator config for each controlled joint group. Specify what the low-level controller accepts, how it maps targets to force or torque, and which limits, gains, delays or other measured effects to model. Use robot-specific parameters. Choose reset-time randomizations based on known variability. The [Go1 actuator](../source/go1_rl_ctsmoe/go1_rl_ctsmoe/assets/go1_actuator.py) shows how to combine delayed position PD with a torque–speed envelope.

### 4. Register and validate

1. Register a Gym task using [the Go1 example](../source/go1_rl_ctsmoe/go1_rl_ctsmoe/tasks/mixed/__init__.py). Provide the training environment, playback environment, and runner configuration entry points.
2. Add the new task package to [the registry](../source/locomotion_rl_lab/locomotion_rl_lab/task_registry.py) and the installation and import paths in `go1_rl_ctsmoe.sh`. Confirm that `--list` shows the task.
3. Run a two-iteration smoke test with a small environment count. Verify standing reset, contact selection, action signs, finite rollouts and a saved checkpoint. Then play and export the policy with the new task ID.
4. For MuJoCo, add the robot XML, config and actuator factory under `deploy/deploy_mujoco/` and register the factory in [deploy.py](../deploy/deploy_mujoco/deploy.py). The current runner expects three body-frame velocity commands and an observation of size `9 + 3 × joint_count`. Extend the observation/action adapter when the new policy uses a different interface. Compare the assembled observation and joint targets using a known input before comparing trajectories.
