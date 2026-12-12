# go1_rl_moects

`go1_rl_moects` 用于在 Isaac Lab 3.0 中训练 Unitree Go1 行走策略，用 Newton GL 交互回放，并在独立 MuJoCo 中验证导出的策略。本项目由 Go2 RL Lab 的 `lab3.0` 分支适配而来，发布仓库仅提供 Go1 任务。[English](README.md) · [从 Go2 到 Go1](docs/from_go2_to_go1.zh-CN.md)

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

训练写入 `logs/rsl_rl/`。续训时选择相同任务，并传入 `--resume --checkpoint /path/to/model.pt`。仅导出时可将 `--interactive` 换成 `--viz none`。回放会在 checkpoint 旁的 `exported/` 下生成 `policy.pt`、`policy.onnx` 和 `config.yaml`，导出模型和 YAML 应成对使用。

## MuJoCo Sim2Sim

```bash
./go1_rl_moects.sh --deploy-mujoco --robot go1 --terrain flat \
  --interactive --policy /path/to/exported/policy.pt
```

可选地形为 `flat`、`stairs`、`cross_slope`、`cross_stairs` 和 `race_track`。用 `--command VX VY YAW_RATE` 输入固定指令，用 `--headless --duration 10` 做指定时长的无窗口测试。Go1 独立 MuJoCo 默认使用固定力矩限幅。自定义 MuJoCo 配置中可以设置 `motor.effort_model: training`，按训练元数据选择力矩模型。

## 相对原 Go2 项目的修改

- **静止四脚承重奖励。** 针对零指令下某只脚悬空的问题，混合地形任务新增 `still_foot_support`。近零速度指令持续至少 0.2 秒后，对每只脚低于 5 N 的向上支撑力施加惩罚，所有地形适用。B 组用 `env.rewards.still_foot_support.weight=-0.5` 启用，默认权重为 0。
- **Go1 执行器适配。** 用 Go1 的力矩–转速包络和关节限值替换 Go2 电机模型，标称 Kp 从 25 调为 20，Kd 为 0.5。回合重置时的三项随机化沿用原 Go2 的设置，包括 ±10% PD 增益、0～4 个物理步的动作延迟和每个关节 ±0.035 rad 的目标角零偏。
- **观测历史与课程调整。** 每帧仍为 45 维观测，输出仍为 12 个关节位置偏移。历史长度从 Go2 的 10 帧缩短到 5 帧，Go1 默认使用 4096 个并行环境。训练沿用 Go2 的课程内容，按每轮采集的样本数换算迭代里程碑。
- **互动回放与 Sim2Sim。** Go1 MuJoCo 支持速度滑块，并可对照固定力矩限幅和训练时使用的力矩包络。

[从 Go2 到 Go1](docs/from_go2_to_go1.zh-CN.md)还介绍了如何为新机器人接入资产、约定策略输入输出、建模执行器并验证训练和回放。

## 源码与致谢

Go1 资产与任务位于 `source/go1_rl_moects/`。可复用环境模块位于 `source/locomotion_rl_lab/`，算法实现位于 `source/rsl_rl/`。`scripts/` 提供命令入口，`deploy/deploy_mujoco/` 提供独立仿真。

本项目基于 [Go2 RL Lab](https://github.com/wty-yy/go2_rl_lab/tree/lab3.0)、[Isaac Lab](https://github.com/isaac-sim/IsaacLab) 和 [RSL-RL](https://github.com/leggedrobotics/rsl_rl)。见 [LICENSE](LICENSE)、[第三方许可](docs/licenses/)和 [Go1 资产来源](source/go1_rl_moects/go1_rl_moects/assets/SOURCES.md)。
