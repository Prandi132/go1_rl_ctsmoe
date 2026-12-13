# go1_rl_ctsmoe

`go1_rl_ctsmoe` 用于在 Isaac Lab 3.0 中训练 Unitree Go1 行走策略，用 Newton GL 交互回放，并在独立 MuJoCo 中验证导出的策略。本项目由 Go2 RL Lab 的 `lab3.0` 分支适配而来，发布仓库仅提供 Go1 任务。[English](README.md) · [从 Go2 到 Go1](docs/from_go2_to_go1.zh-CN.md) · [命令行参考](#命令行参考)

## 项目介绍

主任务 `go1-mixed-cts-moe` 训练 Unitree Go1 在混合地形上跟踪机身坐标系下的前向速度、横向速度和偏航角速度。仓库同时提供平地与混合地形 PPO 基线、Isaac Lab 训练和回放、TorchScript 与 ONNX 导出，以及独立 MuJoCo Sim2Sim。Go1 适配包含机器人模型、电机限值、域随机化，以及静止时鼓励四脚承重的可选奖励。

## CTS-MoE 网络结构

**CTS-MoE** 将并行教师–学生强化学习（Concurrent Teacher–Student，CTS）与学生编码器中的稠密专家混合（Mixture of Experts，MoE）结合。本仓库沿用 Go2 RL Lab 的训练实现，部署时通过机器人本体观测和速度指令历史生成动作。[CTS 论文](https://arxiv.org/abs/2405.10830) · [Go2 RL Lab 实现](https://github.com/wty-yy/go2_rl_lab/tree/lab3.0)

| 网络 | 输入 | 输出 |
| --- | --- | --- |
| 教师编码器 | 仿真特权观测，包括机身线速度、足端接触力和地形高度 | 32 维教师潜变量 |
| 学生编码器 | 最近 5 帧，每帧 45 维，包含机身角速度、投影重力、速度指令、关节相对位置与速度、上一时刻动作 | 32 维学生潜变量 |
| 共享 Actor | 最新一帧 45 维观测，拼接当前分支的 32 维潜变量 | 训练时 12 维关节位置动作分布的均值，推理时直接使用该均值 |
| 共享 Critic | 仿真特权观测，拼接停止梯度的教师或学生潜变量 | PPO 使用的标量价值估计 |

学生编码器由共享 MLP 主干和 8 个专家输出头组成，每个专家生成一个 32 维向量。门控网络读取同一段观测历史，经 softmax 为 8 个专家分配权重。编码器将所有专家输出加权求和并做 L2 归一化，再把结果与当前帧观测交给共享 Actor。专家混合发生在特征层，动作由共享 Actor 统一生成。

### 怎么训练

1. **教师和学生同时采样。** Go1 默认运行 4096 个并行环境，每轮每个环境采样 24 步。默认 75% 的环境使用教师潜变量、25% 使用学生潜变量，两组都通过同一个 Actor 生成动作。
2. **用 PPO 更新 Actor、Critic 和教师编码器。** 训练器用两组轨迹计算回报和优势。PPO 阶段切断学生潜变量的梯度，学生编码器由下一步单独更新。
3. **在学生走到的状态上蒸馏潜变量。** 教师读取这些状态对应的特权观测，生成学生的监督目标。另一个 Adam 优化器用潜变量均方误差和专家负载均衡损失更新学生主干、专家头和门控网络。
4. **导出学生策略。** 部署运行学生编码器和共享 Actor。TorchScript 内部维护 5 帧历史，ONNX 接收展平后的 225 维观测历史。12 维动作经 0.25 缩放后作为默认关节角的偏移量，送入位置控制器。教师编码器和 Critic 用于训练。

[Go1 任务配置](source/go1_rl_ctsmoe/go1_rl_ctsmoe/tasks/mixed/)定义环境与训练器，[CTS-MoE 算法源码](source/rsl_rl/rsl_rl/cts_moe/)包含网络、PPO 更新、蒸馏和导出。

## 安装

Isaac Lab 训练使用 Linux、Python 3.12 和 NVIDIA GPU。默认物理后端为 Newton MuJoCo-Warp。Isaac Sim PhysX 使用 Isaac Sim 6.2。独立 MuJoCo 回放在 CPU 上执行策略推理。

克隆前安装 Git 和 Git LFS。进入 Go1 仓库后拉取 LFS 资产。

```bash
sudo apt install git git-lfs python3-tk
git lfs install
git lfs pull
```

`python3-tk` 用于 MuJoCo 互动滑块。如果面板无法启动，可在所选 Python 环境中运行 `python -m tkinter` 检查。

### 用 uv 安装本地环境

本项目开发环境使用 Python 3.12、PyTorch 2.11.0（CUDA 12.8）、Isaac Lab 3.0.0 和 Isaac Sim 6.2。安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 后，在项目根目录运行：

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

[Isaac Lab 安装及发布版依赖覆盖文件](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html)

### 安装本项目

```bash
./go1_rl_ctsmoe.sh --install
./go1_rl_ctsmoe.sh --list
```

安装脚本以可编辑方式安装任务包和仓库内的 RSL-RL 3.3.0，并从 NVIDIA Isaac Sim 6.2 资产库下载 Go1 USD 和旧版执行器权重。下载失败可单独重试，也可以指定已有的本地资产镜像：

```bash
./go1_rl_ctsmoe.sh --fetch-go1-assets
./go1_rl_ctsmoe.sh --fetch-go1-assets --asset-root /path/to/Isaac-Sim-6.2-assets
```

镜像根目录应包含 `Isaac/IsaacLab/`。下载的 NVIDIA 资产缓存在 `source/go1_rl_ctsmoe/go1_rl_ctsmoe/assets/`。Go1 的 STL 网格使用 Git LFS 管理。

## 训练和回放

| Go1 任务 | 算法 | 地形 |
| --- | --- | --- |
| `go1-flat` | PPO | 平地 |
| `go1-mixed` | PPO | 混合地形 |
| `go1-mixed-cts-moe` | CTS-MoE | 混合地形 |

```bash
# 两轮训练冒烟检查
./go1_rl_ctsmoe.sh --train --task go1-flat --physics newton_mjwarp \
  --viz none --num_envs 32 --max_iterations 2 --logger tensorboard

# 混合地形训练
./go1_rl_ctsmoe.sh --train --task go1-mixed-cts-moe --physics newton_mjwarp \
  --viz none --num_envs 4096 --max_iterations 50000 agent.save_interval=2000

# 回放 checkpoint 并导出
./go1_rl_ctsmoe.sh --play --task go1-mixed-cts-moe --physics newton_mjwarp \
  --interactive --num_envs 2 --checkpoint /path/to/model_2000.pt
```

训练产物保存在 `logs/rsl_rl/<experiment>/<run>/`，其中 `params/env.yaml` 和 `params/agent.yaml` 记录实际运行配置。下面的续训从所选 checkpoint 再训练 50,000 轮，每 2,000 轮保存。多卡命令中的环境数按 GPU 进程计算。

```bash
# 继续训练，每 2000 轮保存
./go1_rl_ctsmoe.sh --train --task go1-mixed-cts-moe --resume \
  --checkpoint /path/to/model_50000.pt --physics newton_mjwarp --viz none \
  --num_envs 4096 --max_iterations 50000 agent.save_interval=2000

# 两张 GPU，总共 4096 个并行环境
CUDA_VISIBLE_DEVICES=0,1 ./go1_rl_ctsmoe.sh --train-distributed \
  --task go1-mixed-cts-moe --num_envs 2048 --viz none
```

Newton GL 互动回放默认在触发终止后继续仿真，通过界面的 `Reset robots` 手动重置。回放开始前会在 checkpoint 旁的 `exported/` 下生成 TorchScript `policy.pt`、`policy.onnx` 和配套 `config.yaml`。只需要导出时，把 `--interactive` 换成 `--viz none`，看到 `Exported model configuration to` 后即可按 Ctrl+C。训练 checkpoint 和导出策略都使用 `.pt` 扩展名，MuJoCo 的 `--policy` 应指向导出的 `exported/policy.pt`。

训练期间也可用独立的 RoboGauge 服务评估策略。[RoboGauge 配置](#robogauge)

读取改名前生成的 checkpoint 时，选择 `go1-mixed-cts-moe`，并通过 `--checkpoint` 传入已有模型的绝对路径。若想按运行名在旧实验目录里查找，可用 `--experiment_name` 指定原实验目录名。

## MuJoCo Sim2Sim

可选地形为 `flat`、`stairs`、`cross_slope`、`cross_stairs` 和 `race_track`。速度指令按机身坐标系排列为前向、横向和偏航，单位依次为 m/s、m/s、rad/s。下列命令分别用于互动测试和定时复现。

```bash
# 平地互动测试
./go1_rl_ctsmoe.sh --deploy-mujoco --terrain flat --interactive \
  --policy /path/to/exported/policy.pt

# 以 0.5 m/s 前进，运行 10 秒并录制
./go1_rl_ctsmoe.sh --deploy-mujoco --terrain stairs --no-joystick \
  --policy /path/to/exported/policy.pt --command 0.5 0 0 \
  --headless --duration 10 --save-video --video-path /tmp/go1-stairs.mp4
```

无窗口录像仍需要可用的离屏渲染环境。Go1 MuJoCo 默认使用 PD 和固定力矩限幅。自定义运行器配置中可设置 `motor.effort_model: training`，按导出元数据选择训练力矩模型。[MuJoCo 全部参数](#mujoco-sim2sim-参数)

## Go1 真机部署

将同一次导出的 `exported/policy.onnx` 和配套的 `exported/config.yaml` 交给独立的 Go1 C++ 部署程序，即可按该仓库的说明在 Go1 机载电脑上安装策略并进行离线检查。新导出的 `go1-mixed-cts-moe` 策略需要使用支持该任务 ID 的控制器版本。[Go1 C++ 中文部署指南](https://github.com/Prandi132/go1_cpp_deploy/blob/main/README.zh-CN.md)

## 相对原 Go2 项目的修改

- **静止四脚承重奖励。** 针对零指令下某只脚悬空的问题，混合地形任务新增 `still_foot_support`。近零速度指令持续至少 0.2 秒后，对每只脚低于 5 N 的向上支撑力施加惩罚，所有地形适用。B 组用 `env.rewards.still_foot_support.weight=-0.5` 启用，默认权重为 0。
- **Go1 执行器适配。** 用 Go1 的力矩–转速包络和关节限值替换 Go2 电机模型，标称 Kp 从 25 调为 20，Kd 为 0.5。回合重置时的三项随机化沿用原 Go2 的设置，包括 ±10% PD 增益、0～4 个物理步的动作延迟和每个关节 ±0.035 rad 的目标角零偏。
- **观测历史与课程调整。** 每帧仍为 45 维观测，输出仍为 12 个关节位置偏移。历史长度从 Go2 的 10 帧缩短到 5 帧，Go1 默认使用 4096 个并行环境。训练沿用 Go2 的课程内容，按每轮采集的样本数换算迭代里程碑。
- **互动回放与 Sim2Sim。** Go1 MuJoCo 支持速度滑块，并可对照固定力矩限幅和训练时使用的力矩包络。

[从 Go2 到 Go1](docs/from_go2_to_go1.zh-CN.md)还介绍了如何为新机器人接入资产、约定策略输入输出、建模执行器并验证训练和回放。

## 工作区目录

| 目录 | 用途 |
| --- | --- |
| [`scripts/rsl_rl/`](scripts/rsl_rl/) | 训练与回放入口、参数解析、录像、互动控制与终止处理 |
| [`scripts/utils/`](scripts/utils/) | 任务发现、依赖检查、Go1 资产下载、VS Code 设置 |
| [`scripts/tools/`](scripts/tools/) | URDF 转 USD 和 GPU 利用率辅助工具 |
| [`source/go1_rl_ctsmoe/go1_rl_ctsmoe/assets/`](source/go1_rl_ctsmoe/go1_rl_ctsmoe/assets/) | Go1 机器人与执行器定义、URDF 和资产来源 |
| [`source/go1_rl_ctsmoe/go1_rl_ctsmoe/tasks/`](source/go1_rl_ctsmoe/go1_rl_ctsmoe/tasks/) | Go1 任务注册、平地与混合地形配置、执行器随机化和奖励设置 |
| [`source/locomotion_rl_lab/locomotion_rl_lab/`](source/locomotion_rl_lab/locomotion_rl_lab/) | 共用环境、速度指令、地形、观测、奖励、课程、物理后端和对称映射 |
| [`source/rsl_rl/rsl_rl/`](source/rsl_rl/rsl_rl/) | 向量环境封装、PPO、CTS-MoE、采样与日志、导出及 RoboGauge 对接 |
| [`deploy/deploy_mujoco/`](deploy/deploy_mujoco/) | 独立 Go1 仿真、执行器与运行配置、场景 XML、指令输入和渲染 |
| [`docs/`](docs/) | 命令行参考、机器人迁移指南和第三方许可 |

## 命令行参考

激活 Python 环境后，从仓库根目录执行命令。先写一个 Shell 模式，再接该模式的参数。可用 `PYTHON_EXE=/path/to/python ./go1_rl_ctsmoe.sh …` 指定解释器。脚本会把 `source/` 下的三个本地包加入 Python 导入路径。

### 脚本入口

| 参数 | 用途 |
| --- | --- |
| `-i`, `--install` | 安装可编辑源码包与可选视频依赖，下载 Isaac Lab Go1 资产并生成 VS Code 设置。此模式无额外参数。 |
| `--fetch-go1-assets` | 单独下载 NVIDIA 资产。`--asset-root PATH_OR_URL` 指定镜像，也可设 `ISAACSIM_ASSET_ROOT`，命令行优先。 |
| `-g`, `--generate-vscode-settings` | 为当前 Python 环境生成 VS Code 设置。用 `--verbose` 输出 Isaac Lab 路径查找过程。 |
| `-l`, `--list` | 列出 Gym 任务 ID、环境入口和配置入口。此模式无选项。 |
| `-t`, `--train` | 启动或继续 Isaac Lab 训练。 |
| `--train-distributed` | 单机多卡训练。每张 `CUDA_VISIBLE_DEVICES` 中的 GPU 启动一个进程，接收全部训练选项并自动加 `--distributed`。 |
| `-p`, `--play` | 在 Isaac Lab 中回放训练 checkpoint 并导出策略。 |
| `--deploy-mujoco` | 在独立 MuJoCo 中运行已导出策略。进入 Python 程序前检查 MuJoCo、手柄和视频依赖。 |
| `-h`, `--help` | 显示 Shell 入口概览。接在训练、回放、MuJoCo、资产下载和 VS Code 设置模式后可查看对应帮助。 |

```bash
./go1_rl_ctsmoe.sh --help
./go1_rl_ctsmoe.sh --train --help
./go1_rl_ctsmoe.sh --play --help
./go1_rl_ctsmoe.sh --deploy-mujoco --help
./go1_rl_ctsmoe.sh --fetch-go1-assets --help
./go1_rl_ctsmoe.sh --generate-vscode-settings --help
```

分布式训练使用和 `--train` 相同的帮助。入口会先检查 `CUDA_VISIBLE_DEVICES` 再启动训练进程。

### 训练与回放共用参数

训练和回放共用下列参数。日志和评估选项来自共用的运行器参数解析器，主要用于训练。

| 参数 | 用途 |
| --- | --- |
| `--task TASK` | Gym 任务 ID，默认 `go1-flat`。回放和续训时应与 checkpoint 的原任务一致。 |
| `--physics BACKEND` | 选 `newton_mjwarp`（默认）或 `isaacsim_physx`。 |
| `--num_envs N` | 并行环境数。默认由任务配置决定。分布式训练中是每个进程的环境数。 |
| `--checkpoint FILE` | 显式指定训练 checkpoint。续训时和 `--resume` 一起用，回放时直接读取。 |
| `--experiment_name NAME`, `--load_run PATTERN` | 从 `logs/rsl_rl/` 选择实验目录和运行目录以查找 checkpoint。`--experiment_name` 也决定训练日志的实验目录名。 |
| `--resume` | 加载之前的训练状态后继续训练。回放本身就会加载 checkpoint。 |
| `--run_name NAME` | 给带时间戳的训练目录附加后缀。 |
| `--logger LOGGER`, `--log_project_name NAME` | 日志后端可选 `tensorboard`、`wandb`、`swanlab`。项目名适用于 W&B 和 SwanLab。 |
| `--log_interval N` | 每 N 个学习迭代记录一次日志。训练 checkpoint 保存间隔由 `agent.save_interval` 控制。 |
| `--robogauge`, `--robogauge_port PORT` | 开启异步评估或指定本地服务端口（默认 9973）。见 [RoboGauge 配置](#robogauge)。 |
| `--video`, `--video_length N` | 开启 Isaac Lab 录像，每段默认 200 个环境步。自动录像使用离屏 Newton GL，显式选 Kit 录像时走 Kit 路径。 |
| `--rerun_web_port PORT`, `--rerun-web-port PORT` | Rerun 网页端口，默认 9090。通过 `--viz rerun` 启用。 |
| `--rerun_grpc_port PORT`, `--rerun-grpc-port PORT` | Rerun gRPC 端口，默认 9876。 |

#### Isaac Lab 启动器

以下选项来自当前安装的 Isaac Lab 启动器。Kit 专用设置在运行时启动 Kit 时生效。

| 参数 | 用途 |
| --- | --- |
| `--device DEVICE` | 指定仿真设备，例如 `cuda:0`。支持 CPU 的后端也可用 `cpu`。 |
| `--viz NAME[,NAME...]`, `--visualizer NAME[,NAME...]` | 选择一个或多个可视化器，例如 `newton_gl`、`newton_rtx`、`rerun`、`viser`、`kit`。用 `none` 关闭显示。 |
| `--max_visible_envs N` | 限制可视化显示的环境数。 |
| `--verbose`, `--info` | 启用 SimulationApp 的详细或信息级日志。 |
| `--livestream {0,1,2}`, `--xr` | 设置 Kit 直播模式或启用 XR。 |
| `--experience FILE` | 指定 Kit experience 文件，相对路径从 Isaac Sim 和 Isaac Lab 的 `apps` 目录查找。 |
| `--kit_args STRING` | 把多个 Kit 参数放进同一个带引号的字符串。单个参数也可写成 `--kit_args=--ext-folder=/path/to/extensions`。 |
| `--deterministic` | 要求 Kit 使用确定性渲染。 |
| `--anim_recording_enabled` | 对 Isaac Lab PhysX 启用按时间采样的 USD 动画记录。 |
| `--anim_recording_start_time T`, `--anim_recording_stop_time T` | 设置 USD 动画记录的起止时间。仿真需要越过结束时间才能完成写入。 |

### 训练专用参数

| 参数 | 用途 |
| --- | --- |
| `--max_iterations N` | 本次执行的学习迭代数。续训时从 checkpoint 的迭代编号开始再跑 N 轮。 |
| `--seed SEED` | 指定环境与训练种子，传 `-1` 随机选种子。 |
| `--video_interval N` | 训练录像间隔，单位为环境步，默认 2000。 |
| `--original-curriculum` | 采用原 Go2 课程迭代里程碑。Go1 默认按照每轮采集的样本数换算里程碑。 |
| `--randomize-pd-gains`, `--no-randomize-pd-gains` | 启用或关闭重置时 ±10% 的 PD 增益随机化，默认启用。 |
| `--randomize-action-delay`, `--no-randomize-action-delay` | 启用或关闭重置时的动作延迟随机化。默认启用，延迟范围为 0～4 个物理步。 |
| `--randomize-motor-zero-offset`, `--no-randomize-motor-zero-offset` | 启用或关闭重置时每个关节最大 ±0.035 rad 的目标角零偏随机化，默认启用。 |
| `--distributed` | 在训练进程中启用分布式模式。单机多卡用 Shell 的 `--train-distributed` 来启动各个进程。 |

训练选项后可加 Hydra 覆盖，例如 `agent.save_interval=2000` 表示每 2000 轮保存，`env.rewards.still_foot_support.weight=-0.5` 启用混合地形的静止承重惩罚。每轮采样数等于每进程环境数 × 进程数 × 每环境 rollout 步数。调整 Go1 课程或 GPU 数量时，以整体采样数作为参考。

#### RoboGauge

先启动独立的 RoboGauge 服务，注册 Go1 评估任务，并在训练环境安装其 Python 客户端。使用服务端实际注册的任务前缀，它与 Isaac Lab 的 `--task` 独立。在训练命令后追加下列参数并替换 `GO1_TASK_PREFIX`。结果保存在训练目录的 `robogauge_results/`。

```bash
--robogauge --robogauge_port 9973 agent.robogauge.task_name=GO1_TASK_PREFIX
```

### 回放专用参数

| 参数 | 用途 |
| --- | --- |
| `--interactive` | 启用 Newton GL 互动滑块与跟随相机，同时启用实时节奏。默认两个环境，CTS-MoE 互动回放至少需要两个。 |
| `--hold-on-termination` | 手动重置互动模式的兼容入口。触发终止后继续推进仿真。 |
| `--pause-on-termination` | 启动互动回放，在触发终止时暂停。用界面重置按钮恢复。 |
| `--auto-reset`, `--no-hold-on-termination` | 和 `--interactive` 一起用时，环境触发终止后自动重置。 |
| `--real-time` | 计算速度允许时，按仿真时间步控制回放节奏。 |
| `--disable_fabric` | 在兼容的运行时中改用 USD I/O 进行数据读写。 |

互动回放默认在检测到终止后继续仿真，由用户手动重置。三个终止行为开关最多选一个。Isaac Lab 和 MuJoCo 的滑块上限均为前向 ±4 m/s、横向 ±2 m/s、偏航 ±3 rad/s。

回放先在 checkpoint 旁写入 `exported/policy.pt`、`exported/policy.onnx` 和 `exported/config.yaml`，再进入仿真循环。只导出时用 `--viz none`，确认导出完成后结束回放。

### MuJoCo Sim2Sim 参数

| 参数 | 用途 |
| --- | --- |
| `--robot go1` | 选择机器人。此发布仓库仅注册 Go1，默认即为 Go1。 |
| `--policy FILE` | 在 CPU 上加载导出的 TorchScript `policy.pt`。将导出元数据 `config.yaml` 放在同目录。 |
| `--config FILE` | 替换运行器配置，默认是 `deploy/deploy_mujoco/go1/config.yaml`，用于设置仿真与执行器。 |
| `--terrain NAME` | 从运行器配置选择地形。内置 `flat`（默认）、`stairs`、`cross_slope`、`cross_stairs`、`race_track`。 |
| `--xml FILE` | 加载自定义场景 XML。场景需要提供运行器预期的刚体和关节。 |
| `--command VX VY YAW_RATE` | 设置机身坐标系下的固定速度指令或滑块初值，单位依次为 m/s、m/s、rad/s。固定指令默认 `0.5 0.0 0.0`，互动滑块未指定初值时从零开始。 |
| `--interactive`, `--joystick`, `--no-joystick` | 分别使用互动滑块、手柄或固定指令（默认）。三个参数互斥。 |
| `--duration SECONDS` | 设置实际运行时长。省略时会运行到关闭窗口或中断进程。 |
| `--no-real-time`, `--headless` | 分别关闭实时节奏、关闭 Viewer。无窗口模式使用固定指令或手柄。 |
| `--inference-threads N`, `--viewer-fps FPS` | 设置 CPU 推理线程数（默认 1）或 Viewer 刷新率上限（默认 60 FPS）。 |
| `--save-video`, `--video-path FILE` | 开启录像并可指定 MP4 输出路径。默认写入 `deploy/deploy_mujoco/videos/`。 |

如果省略 `--policy` 且运行器配置的 `policy_path` 为空，MuJoCo 会查找最新的 Go1 导出模型。找不到时，默认配置允许在固定指令模式且未显式传入非零指令时进入站姿预览。做可复现对比时应明确指定 TorchScript 路径。仓库自带的运行器配置采用 `motor.effort_model: fixed`。若要比较训练时的包络，复制配置，将该项改为 `training`，再通过 `--config` 指定副本，并保持策略、地形和指令相同。

### 独立工具

这些 Python 工具独立运行。URDF 转换工具也接受上表中的 Isaac Lab 启动参数。

```bash
python scripts/tools/convert_urdf.py --help
python scripts/tools/maintain_utilization.py --help
```

| 参数 | 用途 |
| --- | --- |
| `INPUT.urdf OUTPUT.usd` | `convert_urdf.py` 的两个位置参数，分别指定源 URDF 和输出 USD。 |
| `--merge-fixed-joints`, `--no-merge-fixed-joints` | 控制转换时是否合并固定关节，默认启用。 |
| `--self-collision`, `--no-self-collision` | 控制转出的 USD 是否启用机器人自碰撞，默认启用。 |
| `--ros-package NAME=PATH` | 解析 URDF 中的 `package://` 地址。多个 ROS 包可以重复传参。 |
| `--pid PID`, `--user USER`, `--all` | 在 `maintain_utilization.py` 中直接指定待监控进程，或调整用于交互选择的进程列表。 |
| `--gpu IDS`, `--reserve-mb MB`, `--slack-mb MB`, `--poll-interval SECONDS` | 设定显卡利用率工具的后备 GPU 列表（逗号分隔）、保留显存、额外余量和轮询间隔。 |

## 致谢

本项目基于 [Go2 RL Lab](https://github.com/wty-yy/go2_rl_lab/tree/lab3.0)、[Isaac Lab](https://github.com/isaac-sim/IsaacLab) 和 [RSL-RL](https://github.com/leggedrobotics/rsl_rl)。见 [LICENSE](LICENSE)、[第三方许可](docs/licenses/)和 [Go1 资产来源](source/go1_rl_ctsmoe/go1_rl_ctsmoe/assets/SOURCES.md)。
