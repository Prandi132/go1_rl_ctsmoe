"""RSL-RL runner configurations for the Go1 mixed-terrain tasks."""

from isaaclab.utils.configclass import configclass

from locomotion_rl_lab.envs.rsl_rl_cfg import VelocityCTSMoERunnerCfg, VelocityPPORunnerCfg


@configclass
class Go1MixedPPORunnerCfg(VelocityPPORunnerCfg):
    """Use the reference mixed-terrain PPO settings for Go1."""


@configclass
class Go1MixedCTSMoERunnerCfg(VelocityCTSMoERunnerCfg):
    """Use the reference mixed-terrain CTS-MoE settings for Go1."""
