# CLI reference

[中文](cli.zh-CN.md)

Run commands from the repository root after activating the environment in the [README](../README.md). Put one shell mode first, then its options. Use `PYTHON_EXE=/path/to/python ./go1_rl_moects.sh …` to select an interpreter explicitly. The script adds the three local packages under `source/` to the Python import path.

## Shell entry points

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
./go1_rl_moects.sh --help
./go1_rl_moects.sh --train --help
./go1_rl_moects.sh --play --help
./go1_rl_moects.sh --deploy-mujoco --help
./go1_rl_moects.sh --fetch-go1-assets --help
./go1_rl_moects.sh --generate-vscode-settings --help
```

Distributed training uses the same help as `--train`. Its launcher checks `CUDA_VISIBLE_DEVICES` before starting workers.

## Shared training and replay options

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

### Isaac Lab launcher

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

## Training options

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

### RoboGauge

Start a separate RoboGauge server with the Go1 evaluation task registered and install its Python client in the training environment. Use the server’s exact task prefix, which is separate from the Isaac Lab `--task` ID. To enable evaluation during training, append the following, replacing `GO1_TASK_PREFIX`. Results are stored under the training run’s `robogauge_results/` directory.

```bash
--robogauge --robogauge_port 9973 agent.robogauge.task_name=GO1_TASK_PREFIX
```

## Replay options

| Option | Description |
| --- | --- |
| `--interactive` | Enable Newton GL sliders and a follow camera. Selects `newton_gl` and real-time pacing. Defaults to two environments, which is also the minimum for interactive MoE-CTS. |
| `--hold-on-termination` | Shortcut for interactive playback with manual resets. Simulation keeps stepping after termination. |
| `--pause-on-termination` | Enable interactive mode and pause when termination triggers. Use the viewer reset button to resume. |
| `--auto-reset`, `--no-hold-on-termination` | Automatically reset terminated environments when combined with `--interactive`. |
| `--real-time` | Pace playback against the simulator time step when possible. |
| `--disable_fabric` | Use USD I/O in place of Fabric for a compatible runtime. |

Interactive playback keeps simulating after termination and waits for manual resets by default. Choose at most one termination override. The Isaac Lab and MuJoCo sliders use limits of ±4 m/s for forward velocity, ±2 m/s for lateral velocity, and ±3 rad/s for yaw.

Replay writes `exported/policy.pt`, `exported/policy.onnx`, and `exported/config.yaml` beside the training checkpoint before starting its rollout. For export with the display disabled, use `--viz none` and stop the replay after the export finishes.

## MuJoCo Sim2Sim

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

## Standalone tools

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
