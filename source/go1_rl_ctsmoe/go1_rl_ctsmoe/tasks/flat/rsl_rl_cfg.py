"""RSL-RL PPO configuration for the Go1 flat-ground task."""

from isaaclab.utils.configclass import configclass

from locomotion_rl_lab.envs.rsl_rl_cfg import VelocityPPORunnerCfg


@configclass
class Go1FlatPPORunnerCfg(VelocityPPORunnerCfg):
    """Use the reference flat-task PPO hyperparameters for Go1."""
