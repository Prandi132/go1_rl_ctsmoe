# go1_rl_moects

`go1_rl_moects` trains Unitree Go1 locomotion policies in Isaac Lab 3.0, supports interactive playback in Newton GL, and validates exported policies in standalone MuJoCo. This project adapts the upstream Go2 RL Lab `lab3.0` branch and is packaged as a standalone Go1 workspace. [中文](README.zh-CN.md) · [From Go2 to Go1](docs/from_go2_to_go1.md)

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

Training writes to `logs/rsl_rl/`. To resume, pass `--resume --checkpoint /path/to/model.pt` with the same task. For export without a viewer, use `--viz none` in place of `--interactive`. Playback writes `policy.pt`, `policy.onnx`, and `config.yaml` to `exported/` next to the checkpoint. Keep the exported model and its YAML together.

## MuJoCo Sim2Sim

```bash
./go1_rl_moects.sh --deploy-mujoco --robot go1 --terrain flat \
  --interactive --policy /path/to/exported/policy.pt
```

Choose `flat`, `stairs`, `cross_slope`, `cross_stairs`, or `race_track`. Use `--command VX VY YAW_RATE` for a fixed command and `--headless --duration 10` for a bounded headless run. Go1 Sim2Sim defaults to fixed torque limits. Set `motor.effort_model: training` in a custom MuJoCo config to select the training effort model.

## What changed for Go1

- **Standing support reward.** The mixed-terrain tasks can penalize each foot for insufficient upward support after the robot has received a near-zero command for 0.2 s. Each foot below 5 N contributes to the penalty on all terrain types. This targets the observed one-foot lift while standing. The B experiments enabled it with `env.rewards.still_foot_support.weight=-0.5`. Its default weight is zero.
- **Go1 actuator adaptation.** The Go1 DC torque–speed envelope and joint limits replace the Go2 motor model. Nominal gains change from Kp 25 and Kd 0.5 to Kp 20 and Kd 0.5. The reset-time randomizations are inherited from Go2: ±10% gain variation, 0–4 physics steps of command delay, and up to ±0.035 rad of per-joint target offset.
- **Observation history and curriculum scaling.** Go1 retains 45 observations per frame and 12 joint-position outputs. It uses 5 history frames instead of 10 and defaults to 4,096 parallel environments. It inherits the upstream curricula and scales iteration-based milestones by rollout sample count.
- **Sim2Sim.** The Go1 MuJoCo runner provides interactive commands and an effort-model setting for comparing fixed torque caps with the training envelope.

The [migration guide](docs/from_go2_to_go1.md#adding-another-robot) covers how to add a robot asset, define its policy interface, model its actuator, and register and verify a training task.

## Source and credits

Go1 tasks and assets are in `source/go1_rl_moects/`. Reusable locomotion modules are in `source/locomotion_rl_lab/`, and the vendored algorithms are in `source/rsl_rl/`. Entrypoints are in `scripts/` and standalone simulation is in `deploy/deploy_mujoco/`.

This repository builds on [Go2 RL Lab](https://github.com/wty-yy/go2_rl_lab/tree/lab3.0), [Isaac Lab](https://github.com/isaac-sim/IsaacLab), and [RSL-RL](https://github.com/leggedrobotics/rsl_rl). See [LICENSE](LICENSE), [third-party notices](docs/licenses/), and [Go1 asset provenance](source/go1_rl_moects/go1_rl_moects/assets/SOURCES.md).
