# go1_rl_moects

`go1_rl_moects` trains Unitree Go1 locomotion policies in Isaac Lab 3.0, supports interactive playback in Newton GL, and validates exported policies in standalone MuJoCo. This project adapts the upstream Go2 RL Lab `lab3.0` branch and is packaged as a standalone Go1 workspace. [中文](README.zh-CN.md) · [From Go2 to Go1](docs/from_go2_to_go1.md) · [CLI reference](docs/cli.md)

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
./go1_rl_moects.sh --install
./go1_rl_moects.sh --list
```

The installer uses the vendored RSL-RL 3.3.0, installs the task packages in editable mode, and downloads the Go1 USD and legacy actuator asset from the NVIDIA Isaac Sim 6.2 asset collection. To retry the asset step or use an existing local mirror of that collection:

```bash
./go1_rl_moects.sh --fetch-go1-assets
./go1_rl_moects.sh --fetch-go1-assets --asset-root /path/to/Isaac-Sim-6.2-assets
```

The mirror root must contain `Isaac/IsaacLab/`. The NVIDIA assets are cached under `source/go1_rl_moects/go1_rl_moects/assets/`. Go1 STL meshes are tracked with Git LFS.

## Script entry points

Run `./go1_rl_moects.sh <mode> [arguments]` from the repository root. The first argument selects which program handles the remaining arguments.

| Mode | Use |
| --- | --- |
| `--install` / `-i` | Install dependencies and editable packages |
| `--fetch-go1-assets` | Fetch Go1 simulation assets, optionally from a mirror |
| `--generate-vscode-settings` / `-g` | Generate VS Code settings |
| `--list` / `-l` | List registered tasks |
| `--train` / `-t` | Train or resume from a checkpoint |
| `--train-distributed` | Train on multiple GPUs on one host |
| `--play` / `-p` | Replay in Isaac Lab and export the policy |
| `--deploy-mujoco` | Run standalone MuJoCo Sim2Sim |
| `--help` / `-h` | List modes or follow a mode to show its help |

The [full option reference](docs/cli.md) covers training randomization, resume and logging, RoboGauge, replay termination, visualizer ports, video, MuJoCo, and standalone tools.

## Train and replay

| Go1 task | Algorithm | Terrain |
| --- | --- | --- |
| `go1-flat` | PPO | Flat |
| `go1-mixed` | PPO | Mixed |
| `go1-mixed-moe-cts` | MoE-CTS | Mixed |

```bash
# Two-iteration training smoke
./go1_rl_moects.sh --train --task go1-flat --physics newton_mjwarp \
  --viz none --num_envs 32 --max_iterations 2 --logger tensorboard

# Mixed-terrain training
./go1_rl_moects.sh --train --task go1-mixed-moe-cts --physics newton_mjwarp \
  --viz none --num_envs 4096 --max_iterations 50000 agent.save_interval=2000

# Replay a trained checkpoint and export the policy
./go1_rl_moects.sh --play --task go1-mixed-moe-cts --physics newton_mjwarp \
  --interactive --num_envs 2 --checkpoint /path/to/model_2000.pt
```

Training outputs are stored under `logs/rsl_rl/<experiment>/<run>/`. The files `params/env.yaml` and `params/agent.yaml` capture the effective configuration. The resume example runs 50,000 more iterations from the chosen checkpoint and saves every 2,000 iterations. Distributed environment counts are per worker.

```bash
# Resume and save every 2000 iterations
./go1_rl_moects.sh --train --task go1-mixed-moe-cts --resume \
  --checkpoint /path/to/model_50000.pt --physics newton_mjwarp --viz none \
  --num_envs 4096 --max_iterations 50000 agent.save_interval=2000

# Two GPUs with 4096 parallel environments in total
CUDA_VISIBLE_DEVICES=0,1 ./go1_rl_moects.sh --train-distributed \
  --task go1-mixed-moe-cts --num_envs 2048 --viz none
```

Newton GL interactive playback keeps stepping after termination. Use the viewer's `Reset robots` button to reset manually. Before rolling out the policy, replay writes TorchScript `policy.pt`, `policy.onnx`, and the accompanying `config.yaml` under `exported/` beside the checkpoint. To export with the display disabled, replace `--interactive` with `--viz none` and press Ctrl+C after `Exported model configuration to` appears. Both checkpoint and TorchScript files use the `.pt` extension. Pass the exported `exported/policy.pt` to MuJoCo's `--policy`.

A separate RoboGauge server can evaluate policies during training. [RoboGauge setup](docs/cli.md#robogauge)

## MuJoCo Sim2Sim

Built-in terrains are `flat`, `stairs`, `cross_slope`, `cross_stairs`, and `race_track`. Body-frame commands are forward velocity, lateral velocity, and yaw rate in m/s, m/s, and rad/s. The examples show interactive and timed runs.

```bash
# Interactive flat-ground test
./go1_rl_moects.sh --deploy-mujoco --terrain flat --interactive \
  --policy /path/to/exported/policy.pt

# Record a ten-second stair run with a 0.5 m/s forward command
./go1_rl_moects.sh --deploy-mujoco --terrain stairs --no-joystick \
  --policy /path/to/exported/policy.pt --command 0.5 0 0 \
  --headless --duration 10 --save-video --video-path /tmp/go1-stairs.mp4
```

Headless video still needs an offscreen graphics context. Go1 MuJoCo uses PD and fixed torque caps by default. Set `motor.effort_model: training` in a custom runner configuration to select the training effort model from the export metadata. [All MuJoCo options](docs/cli.md#mujoco-sim2sim)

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
| [`source/go1_rl_moects/go1_rl_moects/assets/`](source/go1_rl_moects/go1_rl_moects/assets/) | Go1 articulation and actuator definitions, URDF, and asset provenance |
| [`source/go1_rl_moects/go1_rl_moects/tasks/`](source/go1_rl_moects/go1_rl_moects/tasks/) | Go1 registration, flat and mixed task configurations, actuator randomization, and reward settings |
| [`source/locomotion_rl_lab/locomotion_rl_lab/`](source/locomotion_rl_lab/locomotion_rl_lab/) | shared environment, velocity command, terrain, observation, reward, curriculum, physics, and symmetry code |
| [`source/rsl_rl/rsl_rl/`](source/rsl_rl/rsl_rl/) | vector environment wrapper, PPO, MoE-CTS, rollout and logging, export, and RoboGauge integration |
| [`deploy/deploy_mujoco/`](deploy/deploy_mujoco/) | standalone Go1 simulation, actuator and runner config, scene XMLs, input controls, and rendering |
| [`docs/`](docs/) | CLI reference, robot migration guide, and third-party notices |

## Credits

This repository builds on [Go2 RL Lab](https://github.com/wty-yy/go2_rl_lab/tree/lab3.0), [Isaac Lab](https://github.com/isaac-sim/IsaacLab), and [RSL-RL](https://github.com/leggedrobotics/rsl_rl). See [LICENSE](LICENSE), [third-party notices](docs/licenses/), and [Go1 asset provenance](source/go1_rl_moects/go1_rl_moects/assets/SOURCES.md).
