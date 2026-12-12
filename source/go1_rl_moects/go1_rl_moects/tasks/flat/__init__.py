"""Register the Go1 flat-ground velocity locomotion task."""

import gymnasium as gym


gym.register(
    id="go1-flat",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "go1_rl_moects.tasks.flat.env_cfg:Go1FlatEnvCfg",
        "play_env_cfg_entry_point": "go1_rl_moects.tasks.flat.env_cfg:Go1FlatPlayEnvCfg",
        "rsl_rl_cfg_entry_point": "go1_rl_moects.tasks.flat.rsl_rl_cfg:Go1FlatPPORunnerCfg",
    },
)
