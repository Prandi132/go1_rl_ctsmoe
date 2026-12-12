# 从 Go2 到 Go1

`go1_rl_ctsmoe` 以 [Go2 RL Lab 的 `lab3.0` 分支](https://github.com/wty-yy/go2_rl_lab/tree/lab3.0)的 `6c95d9f` 为适配起点。Go1 与 Go2 共用速度指令接口、地形定义、奖励基础设施和仓库内的 PPO、CTS-MoE 训练器。[English](from_go2_to_go1.md)

| 模块 | Go1 适配 |
| --- | --- |
| 机器人 | 使用 Go1 USD，躯干链接为 `trunk`。提供 Go1 URDF 和 MuJoCo XML 用于检查与仿真。 |
| 观测 | 策略每帧仍为 45 维，历史由 Go2 的 10 帧缩短为 Go1 的 5 帧。训练用特权观测另行处理。 |
| 动作 | 12 维关节位置偏移，缩放系数 0.25。策略周期 20 ms，物理步长 5 ms。 |
| 训练执行器 | 使用 Go1 的力矩–转速包络和关节限值。标称 Kp 从 25 调为 20，Kd 为 0.5。回合重置时沿用 Go2 的 ±10% PD 增益、0～4 个物理步动作延迟和各关节 ±0.035 rad 目标角零偏。 |
| 训练课程 | Go1 默认 4096 个并行环境。继承 Go2 的课程内容，按每轮样本数换算迭代课程节点。使用 `--original-curriculum` 可采用上游节点。 |
| 任务 | Go1 支持平地 PPO、混合地形 PPO 和混合地形 CTS-MoE。 |
| 独立 MuJoCo | 默认使用 Go1 标称 PD 和固定力矩限幅，也可通过评估配置根据导出元数据选择训练时的力矩模型。 |

Go1 混合地形额外提供可选的静止承重奖励 `env.rewards.still_foot_support.weight`。设为负值时，对持续近零速度指令下单脚承重不足进行惩罚。

Go1 的 TorchScript 策略在内部维护 5 帧历史。ONNX 接收展平后的 225 维策略观测，配套 YAML 记录观测和动作接口。回放和部署时要选与 checkpoint 匹配的任务和机器人。

安装环境、列出任务、冒烟训练和 Sim2Sim 的命令见 [README](../README.zh-CN.md)。[Go1 资产来源](../source/go1_rl_ctsmoe/go1_rl_ctsmoe/assets/SOURCES.md) · [完整命令行参数](../README.zh-CN.md#命令行参考)

## 接入其他机器人

Go1 是当前的参考实现。结构相近的力矩控制四足可以复用速度指令、地形和训练器。关节拓扑、传感器或动作类型不同时，需要为该机器人编写对应的任务和部署适配。

### 1. 导入模型并绑定机器人

在 `source/` 下建立机器人自己的包。已有兼容的 USD 可以直接使用；只有 URDF 时，可先用项目的转换脚本生成 USD：

```bash
python scripts/tools/convert_urdf.py path/to/robot.urdf /tmp/robot.usd --viz none
```

如果 URDF 使用 `package://` 引用，添加 `--ros-package NAME=PATH`。先检查链接和关节名称、单位、转轴、惯量、碰撞体和关节限位，再用 Isaac Lab 的 `ArticulationCfg` 设置机器人资产、初始机身高度和标称站姿。在环境配置里调用 `bind_robot(robot_cfg, base_link_name="你的基座链接")`，并更新足端和接触体的名称。参考 [Go1 资产配置](../source/go1_rl_ctsmoe/go1_rl_ctsmoe/assets/go1.py) 和 [机器人绑定](../source/go1_rl_ctsmoe/go1_rl_ctsmoe/tasks/robot_cfg.py)。

### 2. 约定策略输入输出

| 项目 | 接入时需要定义 |
| --- | --- |
| 指令 | 顺序、参考系、单位和缩放。共享速度任务使用机身坐标系下的前后速度、横移速度和偏航角速度。 |
| 策略观测 | 观测项顺序、关节顺序、默认偏移、缩放、裁剪和历史帧排布。明确部署时各个量如何测得。 |
| 特权观测 | 明确只给 critic 或 teacher 的训练信息，如地形高度，部署时单独处理策略输入。 |
| 动作 | 输出维度、关节顺序、单位、缩放、上下限和参考姿态。位置控制需要明确输出如何换算成关节目标角。 |
| 时序 | 物理步长、每个策略步包含的物理步数、执行器更新频率，以及动作延迟的计量单位。 |

当前[共享速度环境](../source/locomotion_rl_lab/locomotion_rl_lab/envs/velocity.py)按 12 关节四足和指定足端名配置。新机器人名字、关节数或布局不同时，要重配动作和观测项、奖励与终止条件中的关节和接触体选择，以及对称增强映射。建议先用 PPO 验证基本任务，等新的对称映射核对通过再启用对称增强。

### 3. 建立执行器模型

按关节组配置执行器，决定底层接收的是位置、速度还是力矩，并明确目标值如何变成施加的力或力矩。按机器人自身参数设置增益、限幅和延迟，域随机化范围根据已知变化设定。[Go1 执行器](../source/go1_rl_ctsmoe/go1_rl_ctsmoe/assets/go1_actuator.py)展示了如何组合带延迟的关节位置 PD 和力矩–转速包络。

### 4. 注册任务并逐层验证

1. 参考 [Go1 Gym 注册](../source/go1_rl_ctsmoe/go1_rl_ctsmoe/tasks/mixed/__init__.py)，为新任务配置训练环境、回放环境和训练器三个入口。
2. 将新任务包加入[任务注册器](../source/locomotion_rl_lab/locomotion_rl_lab/task_registry.py)，并更新 `go1_rl_ctsmoe.sh` 的安装和导入路径。用 `--list` 确认能找到新任务。
3. 用少量并行环境训练两轮，检查站立重置、足端接触、关节运动方向、有限的 rollout 数据和 checkpoint。然后用相同的任务 ID 回放并导出。
4. 如需 MuJoCo，在 `deploy/deploy_mujoco/` 增加机器人 XML、配置和执行器工厂，并在 [deploy.py](../deploy/deploy_mujoco/deploy.py) 注册。目前公共运行器要求三轴机身速度指令，单帧观测维度为 `9 + 3 × 关节数`。策略采用其他观测或动作接口时，需增加相应适配。先用一组已知输入核对观测和目标角，再比较仿真结果。
