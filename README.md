# go1_rl_ctsmoe

`go1_rl_ctsmoe` trains Unitree Go1 locomotion policies in Isaac Lab 3.0, supports interactive playback in Newton GL, and validates exported policies in standalone MuJoCo. This project adapts the upstream Go2 RL Lab `lab3.0` branch and is packaged as a standalone Go1 workspace. [中文](README.zh-CN.md) · [From Go2 to Go1](docs/from_go2_to_go1.md) · [CLI reference](#cli-reference)

## Project overview

The main task, `go1-mixed-cts-moe`, trains a Unitree Go1 to follow body-frame forward, lateral, and yaw-rate commands across mixed terrain. The workspace includes flat-ground and mixed-terrain PPO baselines, Isaac Lab training and playback, TorchScript and ONNX export, and standalone MuJoCo Sim2Sim. Go1-specific code supplies the robot model, actuator limits, domain randomization, and an optional reward for maintaining support on all four feet when commanded to stand still.

## CTS-MoE architecture

**CTS-MoE** combines Concurrent Teacher–Student reinforcement learning with a dense mixture of experts in the student encoder. This implementation comes from the Go2 RL Lab training stack and uses onboard proprioception and command history at inference. [CTS paper](https://arxiv.org/abs/2405.10830) · [Go2 RL Lab implementation](https://github.com/wty-yy/go2_rl_lab/tree/lab3.0)

| Network | Inputs | Output |
| --- | --- | --- |
| Teacher encoder | Privileged simulation observations, including base linear velocity, foot contact forces, and terrain heights | A 32-dimensional teacher latent |
| Student encoder | Five 45-dimensional frames containing angular velocity, projected gravity, commanded velocity, relative joint positions and velocities, and the previous action | A 32-dimensional student latent |
| Shared actor | Latest 45-dimensional policy frame concatenated with the 32-dimensional latent of the active branch | Mean of the 12-dimensional joint-position action distribution during training, used directly at inference |
| Shared critic | Privileged observations concatenated with the detached teacher or student latent | Scalar value estimate for PPO |

The student uses a shared MLP backbone and eight expert heads. Each expert produces a 32-dimensional vector. A softmax gate reads the same observation history and assigns one weight to each expert. The encoder sums all eight outputs with those weights and applies L2 normalization. The shared actor runs on the resulting latent and latest observation. The experts mix features before action generation.

### How training works

1. **Collect teacher and student rollouts concurrently.** The default Go1 training configuration uses 4,096 parallel environments and 24 steps per environment per iteration. By default, 75% of the environments use the teacher latent and 25% use the student latent when calling the shared actor.
2. **Update the actor, critic, and teacher with PPO.** The runner computes returns and advantages from the collected trajectories. The PPO update uses both groups. Gradients from the student latent are blocked in this pass so the student encoder is updated by its own training objective.
3. **Train the student on its own rollout states.** The teacher encodes the corresponding privileged observations to supply target latents. A separate Adam optimizer updates the student backbone, expert heads, and gate using latent mean squared error plus a load-balancing penalty on average expert usage.
4. **Export the student policy.** Deployment uses the student encoder and shared actor. TorchScript maintains the five-frame history internally, while ONNX accepts a flattened 225-value observation history. The 12 outputs represent offsets from the default joint pose, scaled by 0.25 before the position controller. The teacher encoder and critic are used during training.

The [Go1 task configuration](source/go1_rl_ctsmoe/go1_rl_ctsmoe/tasks/mixed/) sets the environment and runner, and the [CTS-MoE implementation](source/rsl_rl/rsl_rl/cts_moe/) contains the model, PPO update, distillation, and exporters.

## Installation

Use Linux, Python 3.12, Git LFS, and an NVIDIA GPU for Isaac Lab training. Newton MuJoCo-Warp is the default backend. Isaac Sim 6.2 is used for Isaac Sim PhysX. Standalone MuJoCo playback runs policy inference on CPU.

Install Git and Git LFS before cloning. Run the remaining setup from the Go1 checkout.

```bash
sudo apt install git git-lfs python3-tk
git lfs install
git lfs pull
```

The `python3-tk` package is for the MuJoCo slider panel. Check `python -m tkinter` in your selected environment if the panel cannot start.

### Local Python environment with uv

This project was developed with Python 3.12, PyTorch 2.11.0 (CUDA 12.8), Isaac Lab 3.0.0, and Isaac Sim 6.2. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run these commands in the project checkout.

```bash
uv venv .venv --python 3.12 --seed
source .venv/bin/activate
uv pip install "torch==2.11.0" "torchvision==0.26.0" \
  --index-url https://download.pytorch.org/whl/cu128
uv pip install "isaaclab[isaacsim,rerun]==3.0.0" tensorboard \
  --prerelease allow --torch-backend cu128 \
  --overrides https://raw.githubusercontent.com/isaac-sim/IsaacLab/v3.0.0/tools/wheel_builder/uv-overrides.txt \
  --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match
```

[Isaac Lab installation and release overrides](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html)

### Install the project

```bash
./go1_rl_ctsmoe.sh --install
./go1_rl_ctsmoe.sh --list
```

The installer uses the vendored RSL-RL 3.3.0, installs the task packages in editable mode, and downloads the Go1 USD and legacy actuator asset from the NVIDIA Isaac Sim 6.2 asset collection. To retry the asset step or use an existing local mirror of that collection:

```bash
./go1_rl_ctsmoe.sh --fetch-go1-assets
./go1_rl_ctsmoe.sh --fetch-go1-assets --asset-root /path/to/Isaac-Sim-6.2-assets
```

The mirror root must contain `Isaac/IsaacLab/`. The NVIDIA assets are cached under `source/go1_rl_ctsmoe/go1_rl_ctsmoe/assets/`. Go1 STL meshes are tracked with Git LFS.

## Train and replay

| Go1 task | Algorithm | Terrain |
| --- | --- | --- |
| `go1-flat` | PPO | Flat |
| `go1-mixed` | PPO | Mixed |
| `go1-mixed-cts-moe` | CTS-MoE | Mixed |

```bash
# Two-iteration training smoke
./go1_rl_ctsmoe.sh --train --task go1-flat --physics newton_mjwarp \
  --viz none --num_envs 32 --max_iterations 2 --logger tensorboard

# Mixed-terrain training
./go1_rl_ctsmoe.sh --train --task go1-mixed-cts-moe --physics newton_mjwarp \
  --viz none --num_envs 4096 --max_iterations 50000 agent.save_interval=2000

# Replay a trained checkpoint and export the policy
./go1_rl_ctsmoe.sh --play --task go1-mixed-cts-moe --physics newton_mjwarp \
  --interactive --num_envs 2 --checkpoint /path/to/model_2000.pt
```

Training outputs are stored under `logs/rsl_rl/<experiment>/<run>/`. The files `params/env.yaml` and `params/agent.yaml` capture the effective configuration. The resume example runs 50,000 more iterations from the chosen checkpoint and saves every 2,000 iterations. Distributed environment counts are per worker.

```bash
# Resume and save every 2000 iterations
./go1_rl_ctsmoe.sh --train --task go1-mixed-cts-moe --resume \
  --checkpoint /path/to/model_50000.pt --physics newton_mjwarp --viz none \
  --num_envs 4096 --max_iterations 50000 agent.save_interval=2000

# Two GPUs with 4096 parallel environments in total
CUDA_VISIBLE_DEVICES=0,1 ./go1_rl_ctsmoe.sh --train-distributed \
  --task go1-mixed-cts-moe --num_envs 2048 --viz none
```

Newton GL interactive playback keeps stepping after termination. Use the viewer's `Reset robots` button to reset manually. Before rolling out the policy, replay writes TorchScript `policy.pt`, `policy.onnx`, and the accompanying `config.yaml` under `exported/` beside the checkpoint. To export with the display disabled, replace `--interactive` with `--viz none` and press Ctrl+C after `Exported model configuration to` appears. Both checkpoint and TorchScript files use the `.pt` extension. Pass the exported `exported/policy.pt` to MuJoCo's `--policy`.

A separate RoboGauge server can evaluate policies during training. [RoboGauge setup](#robogauge)

For a checkpoint produced before the rename, select `go1-mixed-cts-moe` and pass the existing checkpoint’s absolute path to `--checkpoint`. To discover checkpoints by run name in an existing experiment directory, pass its name to `--experiment_name`.

## MuJoCo Sim2Sim

Built-in terrains are `flat`, `stairs`, `cross_slope`, `cross_stairs`, and `race_track`. Body-frame commands are forward velocity, lateral velocity, and yaw rate in m/s, m/s, and rad/s. The examples show interactive and timed runs.

```bash
# Interactive flat-ground test
./go1_rl_ctsmoe.sh --deploy-mujoco --terrain flat --interactive \
  --policy /path/to/exported/policy.pt

# Record a ten-second stair run with a 0.5 m/s forward command
./go1_rl_ctsmoe.sh --deploy-mujoco --terrain stairs --no-joystick \
  --policy /path/to/exported/policy.pt --command 0.5 0 0 \
  --headless --duration 10 --save-video --video-path /tmp/go1-stairs.mp4
```

Headless video still needs an offscreen graphics context. Go1 MuJoCo uses PD and fixed torque caps by default. Set `motor.effort_model: training` in a custom runner configuration to select the training effort model from the export metadata. [All MuJoCo options](#mujoco-sim2sim-options)

## Go1 hardware deployment

Use the separate C++ deployment project to run the policy on the Unitree Go1 onboard computer. Bring `exported/policy.onnx` and its matching `exported/config.yaml` from the same export. The deployment guide covers building the controller, installing the policy, and running the offline check. For a new `go1-mixed-cts-moe` export, use a controller version that accepts that task ID. [Go1 C++ deployment guide](https://github.com/Prandi132/go1_cpp_deploy/blob/main/README.md)

## What changed for Go1

- **Standing support reward.** The mixed-terrain tasks can penalize each foot for insufficient upward support after the robot has received a near-zero command for 0.2 s. Each foot below 5 N contributes to the penalty on all terrain types. This targets the observed one-foot lift while standing. The B experiments enabled it with `env.rewards.still_foot_support.weight=-0.5`. Its default weight is zero.
- **Go1 actuator adaptation.** The Go1 DC torque–speed envelope and joint limits replace the Go2 motor model. Nominal gains change from Kp 25 and Kd 0.5 to Kp 20 and Kd 0.5. The reset-time randomizations are inherited from Go2: ±10% gain variation, 0–4 physics steps of command delay, and up to ±0.035 rad of per-joint target offset.
- **Observation history and curriculum scaling.** Go1 retains 45 observations per frame and 12 joint-position outputs. It uses 5 history frames instead of 10 and defaults to 4,096 parallel environments. It inherits the upstream curricula and scales iteration-based milestones by rollout sample count.
- **Sim2Sim.** The Go1 MuJoCo runner provides interactive commands and an effort-model setting for comparing fixed torque caps with the training envelope.

The [migration guide](docs/from_go2_to_go1.md#adding-another-robot) covers how to add a robot asset, define its policy interface, model its actuator, and register and verify a training task.

## Repository layout

| Directory | Responsibility |
| --- | --- |
| [`scripts/rsl_rl/`](scripts/rsl_rl/) | training and replay entry points, CLI, video, interactive controls, and termination handling |
| [`scripts/utils/`](scripts/utils/) | task discovery, dependency checks, Go1 asset acquisition, and VS Code settings |
| [`scripts/tools/`](scripts/tools/) | URDF-to-USD conversion and GPU utilization helper |
| [`source/go1_rl_ctsmoe/go1_rl_ctsmoe/assets/`](source/go1_rl_ctsmoe/go1_rl_ctsmoe/assets/) | Go1 articulation and actuator definitions, URDF, and asset provenance |
| [`source/go1_rl_ctsmoe/go1_rl_ctsmoe/tasks/`](source/go1_rl_ctsmoe/go1_rl_ctsmoe/tasks/) | Go1 registration, flat and mixed task configurations, actuator randomization, and reward settings |
| [`source/locomotion_rl_lab/locomotion_rl_lab/`](source/locomotion_rl_lab/locomotion_rl_lab/) | shared environment, velocity command, terrain, observation, reward, curriculum, physics, and symmetry code |
| [`source/rsl_rl/rsl_rl/`](source/rsl_rl/rsl_rl/) | vector environment wrapper, PPO, CTS-MoE, rollout and logging, export, and RoboGauge integration |
| [`deploy/deploy_mujoco/`](deploy/deploy_mujoco/) | standalone Go1 simulation, actuator and runner config, scene XMLs, input controls, and rendering |
| [`docs/`](docs/) | CLI reference, robot migration guide, and third-party notices |

## CLI reference

Run commands from the repository root after activating the Python environment. Put one shell mode first, then its options. Use `PYTHON_EXE=/path/to/python ./go1_rl_ctsmoe.sh …` to select an interpreter explicitly. The script adds the three local packages under `source/` to the Python import path.

### Script entry points

| Option | Description |
| --- | --- |
| `-i`, `--install` | Install the editable packages and optional video dependencies, fetch the Isaac Lab Go1 assets, and generate VS Code settings. This mode takes no extra arguments. |
| `--fetch-go1-assets` | Fetch the NVIDIA assets separately. Use `--asset-root PATH_OR_URL` to select a mirror, or set `ISAACSIM_ASSET_ROOT`. The CLI value takes precedence. |
| `-g`, `--generate-vscode-settings` | Generate VS Code settings for the active Python environment. Add `--verbose` to see how Isaac Lab paths are discovered. |
| `-l`, `--list` | List Gym task IDs and environment/configuration entry points. Takes no options. |
| `-t`, `--train` | Train or resume an Isaac Lab task. |
| `--train-distributed` | Run single-node training with one worker per GPU in `CUDA_VISIBLE_DEVICES`. Accepts the training options and supplies `--distributed` automatically. |
| `-p`, `--play` | Replay a training checkpoint in Isaac Lab and export the policy. |
| `--deploy-mujoco` | Run an exported policy in standalone MuJoCo. Checks the MuJoCo, gamepad, and video dependencies before forwarding arguments. |
| `-h`, `--help` | Show the shell overview. Also accepted after training, replay, MuJoCo, asset fetching, and VS Code generation modes. |

```bash
./go1_rl_ctsmoe.sh --help
./go1_rl_ctsmoe.sh --train --help
./go1_rl_ctsmoe.sh --play --help
./go1_rl_ctsmoe.sh --deploy-mujoco --help
./go1_rl_ctsmoe.sh --fetch-go1-assets --help
./go1_rl_ctsmoe.sh --generate-vscode-settings --help
```

Distributed training uses the same help as `--train`. Its launcher checks `CUDA_VISIBLE_DEVICES` before starting workers.

### Shared training and replay options

Training and replay both accept these arguments. Logging and evaluation options come from the shared runner parser and are primarily used by training.

| Option | Description |
| --- | --- |
| `--task TASK` | Gym task ID. Defaults to `go1-flat`. Use the same task as the checkpoint for replay or resuming. |
| `--physics BACKEND` | Choose `newton_mjwarp` (default) or `isaacsim_physx`. |
| `--num_envs N` | Number of parallel environments. The task supplies the default. Under distributed training this is per worker. |
| `--checkpoint FILE` | Explicit training checkpoint. Use with `--resume` when training. Replay loads it directly. |
| `--experiment_name NAME`, `--load_run PATTERN` | Select the experiment directory under `logs/rsl_rl/` and the run within it for checkpoint discovery. `--experiment_name` also sets the training log directory name. |
| `--resume` | Load the previous training state before continuing. Replay loads a checkpoint by design. |
| `--run_name NAME` | Append a suffix to the time-stamped training run directory. |
| `--logger LOGGER`, `--log_project_name NAME` | Choose `tensorboard`, `wandb`, or `swanlab`. The project name applies to W&B and SwanLab. |
| `--log_interval N` | Log once every N learning iterations. Checkpoint frequency uses `agent.save_interval` in training. |
| `--robogauge`, `--robogauge_port PORT` | Enable asynchronous evaluation or choose the local server port (default 9973). See the [RoboGauge setup](#robogauge). |
| `--video`, `--video_length N` | Record videos in Isaac Lab, with 200 environment steps per clip by default. The automatic recorder uses offscreen Newton GL unless Kit capture is selected. |
| `--rerun_web_port PORT`, `--rerun-web-port PORT` | Rerun web viewer port, default 9090. Select Rerun with `--viz rerun`. |
| `--rerun_grpc_port PORT`, `--rerun-grpc-port PORT` | Rerun gRPC port, default 9876. |

#### Isaac Lab launcher

These options are supplied by the installed Isaac Lab launcher. Kit-only settings apply when the selected runtime starts Kit.

| Option | Description |
| --- | --- |
| `--device DEVICE` | Set the simulator device, such as `cuda:0` or `cpu` where supported by the selected backend. |
| `--viz NAME[,NAME...]`, `--visualizer NAME[,NAME...]` | Select visualizers, for example `newton_gl`, `newton_rtx`, `rerun`, `viser`, or `kit`. Use `none` to disable display. |
| `--max_visible_envs N` | Limit how many environments are drawn. |
| `--verbose`, `--info` | Enable verbose or info-level SimulationApp logs. |
| `--livestream {0,1,2}`, `--xr` | Set Kit livestream mode or enable XR. |
| `--experience FILE` | Choose a Kit experience. Relative paths are resolved under the Isaac Sim and Isaac Lab `apps` directories. |
| `--kit_args STRING` | Pass additional Kit arguments as one quoted string. For a single argument, `--kit_args=--ext-folder=/path/to/extensions` also works. |
| `--deterministic` | Request deterministic rendering from Kit. |
| `--anim_recording_enabled` | Enable time-sampled USD animation recording for Isaac Lab PhysX. |
| `--anim_recording_start_time T`, `--anim_recording_stop_time T` | Set the USD animation recording window. Let the simulation advance past the stop time to finish writing. |

### Training options

| Option | Description |
| --- | --- |
| `--max_iterations N` | Number of learning iterations to execute in this invocation. When resuming, N counts iterations from the saved iteration. |
| `--seed SEED` | Set the environment and agent seed. Use `-1` to choose a random seed. |
| `--video_interval N` | Interval between training recordings, in environment steps. Default 2000. |
| `--original-curriculum` | Use the original Go2 curriculum milestones. The Go1 default scales iteration-based milestones by samples collected per rollout. |
| `--randomize-pd-gains`, `--no-randomize-pd-gains` | Enable or disable ±10% PD gain randomization on reset. Enabled by default. |
| `--randomize-action-delay`, `--no-randomize-action-delay` | Enable or disable action delay randomization on reset. Default is enabled with a delay of 0–4 physics steps. |
| `--randomize-motor-zero-offset`, `--no-randomize-motor-zero-offset` | Enable or disable up to ±0.035 rad of joint position target offset on reset. Enabled by default. |
| `--distributed` | Enable distributed training in a worker process. For local multi-GPU jobs, the shell’s `--train-distributed` mode starts the workers. |

Training accepts Hydra overrides after the CLI flags. For example, `agent.save_interval=2000` saves every 2000 iterations, and `env.rewards.still_foot_support.weight=-0.5` enables the standing support penalty for mixed tasks. To estimate batch size, multiply environments per worker by worker count and rollout steps per environment. Keep that global sample count in mind when changing the Go1 curriculum or GPU count.

#### RoboGauge

Start a separate RoboGauge server with the Go1 evaluation task registered and install its Python client in the training environment. Use the server’s exact task prefix, which is separate from the Isaac Lab `--task` ID. To enable evaluation during training, append the following, replacing `GO1_TASK_PREFIX`. Results are stored under the training run’s `robogauge_results/` directory.

```bash
--robogauge --robogauge_port 9973 agent.robogauge.task_name=GO1_TASK_PREFIX
```

### Replay options

| Option | Description |
| --- | --- |
| `--interactive` | Enable Newton GL sliders and a follow camera. Selects `newton_gl` and real-time pacing. Defaults to two environments, which is also the minimum for interactive CTS-MoE. |
| `--hold-on-termination` | Shortcut for interactive playback with manual resets. Simulation keeps stepping after termination. |
| `--pause-on-termination` | Enable interactive mode and pause when termination triggers. Use the viewer reset button to resume. |
| `--auto-reset`, `--no-hold-on-termination` | Automatically reset terminated environments when combined with `--interactive`. |
| `--real-time` | Pace playback against the simulator time step when possible. |
| `--disable_fabric` | Use USD I/O in place of Fabric for a compatible runtime. |

Interactive playback keeps simulating after termination and waits for manual resets by default. Choose at most one termination override. The Isaac Lab and MuJoCo sliders use limits of ±4 m/s for forward velocity, ±2 m/s for lateral velocity, and ±3 rad/s for yaw.

Replay writes `exported/policy.pt`, `exported/policy.onnx`, and `exported/config.yaml` beside the training checkpoint before starting its rollout. For export with the display disabled, use `--viz none` and stop the replay after the export finishes.

### MuJoCo Sim2Sim options

| Option | Description |
| --- | --- |
| `--robot go1` | Choose the robot. Go1 is the default and the only registered robot in this checkout. |
| `--policy FILE` | Load an exported TorchScript `policy.pt` on CPU. Keep its export metadata `config.yaml` beside it. |
| `--config FILE` | Replace the runner configuration. The default is `deploy/deploy_mujoco/go1/config.yaml`. This describes simulation and actuation settings. |
| `--terrain NAME` | Select a terrain defined in the runner configuration. Built-in names are `flat` (default), `stairs`, `cross_slope`, `cross_stairs`, and `race_track`. |
| `--xml FILE` | Load a custom scene XML. The scene must provide the bodies and joints expected by the runner. |
| `--command VX VY YAW_RATE` | Set a fixed body-frame command or initialize the sliders. Units are m/s, m/s, and rad/s. Fixed commands default to `0.5 0.0 0.0`; sliders start at zero unless initialized explicitly. |
| `--interactive`, `--joystick`, `--no-joystick` | Choose sliders, gamepad, or fixed commands (default). These three flags are mutually exclusive. |
| `--duration SECONDS` | Limit wall-clock runtime. Otherwise runs until the viewer closes or the process is interrupted. |
| `--no-real-time`, `--headless` | Disable real-time pacing or run without a viewer, respectively. Headless mode uses fixed commands or a gamepad. |
| `--inference-threads N`, `--viewer-fps FPS` | Set CPU inference threads (default 1) or cap viewer updates (default 60 FPS). |
| `--save-video`, `--video-path FILE` | Record video and optionally select the MP4 destination. Defaults to `deploy/deploy_mujoco/videos/`. |

If both `--policy` and the runner configuration’s `policy_path` are omitted, MuJoCo looks for the newest Go1 export. When no export exists, the default configuration allows a standing preview in fixed-command mode with no explicit nonzero command. For a reproducible comparison, pass the explicit TorchScript path. The bundled runner configuration selects `motor.effort_model: fixed`. To compare against training, copy that configuration, set `motor.effort_model: training`, and pass the copy with `--config` while keeping the same policy, terrain, and command.

### Standalone tools

These Python utilities run separately from the shell entry point. The URDF converter also accepts the Isaac Lab launcher options above.

```bash
python scripts/tools/convert_urdf.py --help
python scripts/tools/maintain_utilization.py --help
```

| Option | Description |
| --- | --- |
| `INPUT.urdf OUTPUT.usd` | Positional paths for `convert_urdf.py`. |
| `--merge-fixed-joints`, `--no-merge-fixed-joints` | Control whether conversion merges fixed joints. Enabled by default. |
| `--self-collision`, `--no-self-collision` | Enable or disable articulation self-collision in the converted USD. Enabled by default. |
| `--ros-package NAME=PATH` | Resolve a `package://` URI during conversion. Repeat for multiple ROS packages. |
| `--pid PID`, `--user USER`, `--all` | Select a monitored process directly or change the process list in `maintain_utilization.py`. |
| `--gpu IDS`, `--reserve-mb MB`, `--slack-mb MB`, `--poll-interval SECONDS` | Set fallback GPU IDs (comma-separated), free VRAM reserve, extra headroom, and polling interval for the utilization helper. |

## Credits

This repository builds on [Go2 RL Lab](https://github.com/wty-yy/go2_rl_lab/tree/lab3.0), [Isaac Lab](https://github.com/isaac-sim/IsaacLab), and [RSL-RL](https://github.com/leggedrobotics/rsl_rl). See [LICENSE](LICENSE), [third-party notices](docs/licenses/), and [Go1 asset provenance](source/go1_rl_ctsmoe/go1_rl_ctsmoe/assets/SOURCES.md).
