# go1_rl_moects

`go1_rl_moects` 用于在 Isaac Lab 3.0 中训练 Unitree Go1 行走策略，用 Newton GL 交互回放，并在独立 MuJoCo 中验证导出的策略。本项目由 Go2 RL Lab 的 `lab3.0` 分支适配而来，发布仓库仅提供 Go1 任务。[English](README.md) · [从 Go2 到 Go1](docs/from_go2_to_go1.zh-CN.md) · [命令行参考](docs/cli.zh-CN.md)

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
./go1_rl_moects.sh --install
./go1_rl_moects.sh --list
```

安装脚本以可编辑方式安装任务包和仓库内的 RSL-RL 3.3.0，并从 NVIDIA Isaac Sim 6.2 资产库下载 Go1 USD 和旧版执行器权重。下载失败可单独重试，也可以指定已有的本地资产镜像：

```bash
./go1_rl_moects.sh --fetch-go1-assets
./go1_rl_moects.sh --fetch-go1-assets --asset-root /path/to/Isaac-Sim-6.2-assets
```

镜像根目录应包含 `Isaac/IsaacLab/`。下载的 NVIDIA 资产缓存在 `source/go1_rl_moects/go1_rl_moects/assets/`。Go1 的 STL 网格使用 Git LFS 管理。

## 脚本入口

在仓库根目录运行 `./go1_rl_moects.sh <模式> [参数]`。最前面的模式决定后续参数由哪个程序处理。

| 模式 | 用途 |
| --- | --- |
| `--install` / `-i` | 安装依赖和项目源码包 |
| `--fetch-go1-assets` | 下载 Go1 仿真资产，可指定资产镜像 |
| `--generate-vscode-settings` / `-g` | 生成 VS Code 设置 |
| `--list` / `-l` | 列出已注册的任务 |
| `--train` / `-t` | 训练或从 checkpoint 续训 |
| `--train-distributed` | 单机多卡训练 |
| `--play` / `-p` | Isaac Lab 回放并导出策略 |
| `--deploy-mujoco` | 独立 MuJoCo Sim2Sim |
| `--help` / `-h` | 查看入口，或接在具体模式后查看帮助 |

[完整参数表](docs/cli.zh-CN.md)包含训练随机化、续训、日志、RoboGauge、回放终止行为、可视化端口、录像、MuJoCo 和独立工具。

## 训练和回放

| Go1 任务 | 算法 | 地形 |
| --- | --- | --- |
| `go1-flat` | PPO | 平地 |
| `go1-mixed` | PPO | 混合地形 |
| `go1-mixed-moe-cts` | MoE-CTS | 混合地形 |

```bash
# 两轮训练冒烟检查
./go1_rl_moects.sh --train --task go1-flat --physics newton_mjwarp \
  --viz none --num_envs 32 --max_iterations 2 --logger tensorboard

# 混合地形训练
./go1_rl_moects.sh --train --task go1-mixed-moe-cts --physics newton_mjwarp \
  --viz none --num_envs 4096 --max_iterations 50000 agent.save_interval=2000

# 回放 checkpoint 并导出
./go1_rl_moects.sh --play --task go1-mixed-moe-cts --physics newton_mjwarp \
  --interactive --num_envs 2 --checkpoint /path/to/model_2000.pt
```

训练产物保存在 `logs/rsl_rl/<experiment>/<run>/`，其中 `params/env.yaml` 和 `params/agent.yaml` 记录实际运行配置。下面的续训从所选 checkpoint 再训练 50,000 轮，每 2,000 轮保存。多卡命令中的环境数按 GPU 进程计算。

```bash
# 继续训练，每 2000 轮保存
./go1_rl_moects.sh --train --task go1-mixed-moe-cts --resume \
  --checkpoint /path/to/model_50000.pt --physics newton_mjwarp --viz none \
  --num_envs 4096 --max_iterations 50000 agent.save_interval=2000

# 两张 GPU，总共 4096 个并行环境
CUDA_VISIBLE_DEVICES=0,1 ./go1_rl_moects.sh --train-distributed \
  --task go1-mixed-moe-cts --num_envs 2048 --viz none
```

Newton GL 互动回放默认在触发终止后继续仿真，通过界面的 `Reset robots` 手动重置。回放开始前会在 checkpoint 旁的 `exported/` 下生成 TorchScript `policy.pt`、`policy.onnx` 和配套 `config.yaml`。只需要导出时，把 `--interactive` 换成 `--viz none`，看到 `Exported model configuration to` 后即可按 Ctrl+C。训练 checkpoint 和导出策略都使用 `.pt` 扩展名，MuJoCo 的 `--policy` 应指向导出的 `exported/policy.pt`。

训练期间也可用独立的 RoboGauge 服务评估策略。[RoboGauge 配置](docs/cli.zh-CN.md#robogauge)

## MuJoCo Sim2Sim

可选地形为 `flat`、`stairs`、`cross_slope`、`cross_stairs` 和 `race_track`。速度指令按机身坐标系排列为前向、横向和偏航，单位依次为 m/s、m/s、rad/s。下列命令分别用于互动测试和定时复现。

```bash
# 平地互动测试
./go1_rl_moects.sh --deploy-mujoco --terrain flat --interactive \
  --policy /path/to/exported/policy.pt

# 以 0.5 m/s 前进，运行 10 秒并录制
./go1_rl_moects.sh --deploy-mujoco --terrain stairs --no-joystick \
  --policy /path/to/exported/policy.pt --command 0.5 0 0 \
  --headless --duration 10 --save-video --video-path /tmp/go1-stairs.mp4
```

无窗口录像仍需要可用的离屏渲染环境。Go1 MuJoCo 默认使用 PD 和固定力矩限幅。自定义运行器配置中可设置 `motor.effort_model: training`，按导出元数据选择训练力矩模型。[MuJoCo 全部参数](docs/cli.zh-CN.md#mujoco-sim2sim)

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
| [`source/go1_rl_moects/go1_rl_moects/assets/`](source/go1_rl_moects/go1_rl_moects/assets/) | Go1 机器人与执行器定义、URDF 和资产来源 |
| [`source/go1_rl_moects/go1_rl_moects/tasks/`](source/go1_rl_moects/go1_rl_moects/tasks/) | Go1 任务注册、平地与混合地形配置、执行器随机化和奖励设置 |
| [`source/locomotion_rl_lab/locomotion_rl_lab/`](source/locomotion_rl_lab/locomotion_rl_lab/) | 共用环境、速度指令、地形、观测、奖励、课程、物理后端和对称映射 |
| [`source/rsl_rl/rsl_rl/`](source/rsl_rl/rsl_rl/) | 向量环境封装、PPO、MoE-CTS、采样与日志、导出及 RoboGauge 对接 |
| [`deploy/deploy_mujoco/`](deploy/deploy_mujoco/) | 独立 Go1 仿真、执行器与运行配置、场景 XML、指令输入和渲染 |
| [`docs/`](docs/) | 命令行参考、机器人迁移指南和第三方许可 |

## 致谢

本项目基于 [Go2 RL Lab](https://github.com/wty-yy/go2_rl_lab/tree/lab3.0)、[Isaac Lab](https://github.com/isaac-sim/IsaacLab) 和 [RSL-RL](https://github.com/leggedrobotics/rsl_rl)。见 [LICENSE](LICENSE)、[第三方许可](docs/licenses/)和 [Go1 资产来源](source/go1_rl_moects/go1_rl_moects/assets/SOURCES.md)。
