"""Bind the shared mixed-terrain task to Unitree Go1."""

from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.utils.configclass import configclass

from go1_rl_moects.tasks.mixed.rewards import StillFootSupport
from go1_rl_moects.tasks.robot_cfg import GO1_TRAIN_NUM_ENVS, configure_go1
from locomotion_rl_lab.envs.velocity import FOOT_LINK_NAMES, RewardsCfg, RobotEnvCfg, RobotPlayEnvCfg


@configclass
class Go1MixedRewardsCfg(RewardsCfg):
    """Expose an opt-in all-terrain standing reward for Go1 training."""

    still_foot_support = RewardTermCfg(
        func=StillFootSupport,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_LINK_NAMES, preserve_order=True),
            "minimum_support_force": 5.0,
            "linear_command_threshold": 0.03,
            "yaw_command_threshold": 0.05,
            "settle_time": 0.2,
        },
    )


@configclass
class Go1MixedEnvCfg(RobotEnvCfg):
    """Train a Go1 velocity policy on mixed terrain."""

    rewards: Go1MixedRewardsCfg = Go1MixedRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        configure_go1(self, training=True)
        self.scene.num_envs = GO1_TRAIN_NUM_ENVS


@configclass
class Go1MixedPlayEnvCfg(RobotPlayEnvCfg):
    """Play a Go1 velocity policy on the mixed-terrain scene."""

    def __post_init__(self):
        super().__post_init__()
        configure_go1(self)
