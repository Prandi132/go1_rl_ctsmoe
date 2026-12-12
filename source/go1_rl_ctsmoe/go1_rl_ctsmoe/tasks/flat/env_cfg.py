"""Bind the shared flat-ground task to Unitree Go1."""

from isaaclab.utils.configclass import configclass

from go1_rl_ctsmoe.tasks.robot_cfg import GO1_TRAIN_NUM_ENVS, configure_go1
from locomotion_rl_lab.envs.flat import FlatVelocityRobotEnvCfg, FlatVelocityRobotPlayEnvCfg


@configclass
class Go1FlatEnvCfg(FlatVelocityRobotEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_go1(self, training=True)
        self.scene.num_envs = GO1_TRAIN_NUM_ENVS


@configclass
class Go1FlatPlayEnvCfg(FlatVelocityRobotPlayEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_go1(self)
