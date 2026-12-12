"""Register the Go1 mixed-terrain PPO and CTS-MoE tasks."""

import gymnasium as gym


gym.register(
    id="go1-mixed",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "go1_rl_ctsmoe.tasks.mixed.env_cfg:Go1MixedEnvCfg",
        "play_env_cfg_entry_point": "go1_rl_ctsmoe.tasks.mixed.env_cfg:Go1MixedPlayEnvCfg",
        "rsl_rl_cfg_entry_point": "go1_rl_ctsmoe.tasks.mixed.rsl_rl_cfg:Go1MixedPPORunnerCfg",
    },
)

gym.register(
    id="go1-mixed-cts-moe",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "go1_rl_ctsmoe.tasks.mixed.env_cfg:Go1MixedEnvCfg",
        "play_env_cfg_entry_point": "go1_rl_ctsmoe.tasks.mixed.env_cfg:Go1MixedPlayEnvCfg",
        "rsl_rl_cfg_entry_point": "go1_rl_ctsmoe.tasks.mixed.rsl_rl_cfg:Go1MixedCTSMoERunnerCfg",
    },
)
