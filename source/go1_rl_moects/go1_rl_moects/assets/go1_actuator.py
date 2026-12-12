"""Go1 Isaac Lab actuator models for new training and checkpoint playback."""

from pathlib import Path

import torch
from isaaclab.actuators import DelayedPDActuator, DelayedPDActuatorCfg
from isaaclab.actuators.actuator_net import ActuatorNetMLP
from isaaclab.actuators.actuator_net_cfg import ActuatorNetMLPCfg
from isaaclab.utils import DelayBuffer
from isaaclab.utils.configclass import configclass
from isaaclab_assets.robots.unitree import GO1_ACTUATOR_CFG as ISAACLAB_GO1_ACTUATOR_CFG

from . import (
    DELAY_STEPS,
    EFFORT_LIMIT,
    KD,
    KP,
    STRENGTH_SCALE,
    VELOCITY_LIMIT,
    clip_effort,
    clip_fixed_effort,
    clip_legacy_effort,
)


class Go1DelayedPDActuator(DelayedPDActuator):
    """Apply the original Go1 DC envelope to the joint torque."""

    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.strength_scale = torch.ones_like(self.stiffness)

    def reset(self, env_ids):
        super().reset(env_ids)
        selection = slice(None) if env_ids is None else env_ids
        low, high = self.cfg.strength_scale_range
        self.strength_scale[selection] = torch.empty_like(self.strength_scale[selection]).uniform_(low, high)

    def _clip_effort(self, effort, joint_vel):
        nominal = clip_legacy_effort(effort, joint_vel, self.actuator_effort_limit, self.actuator_velocity_limit)
        return self.strength_scale * nominal


class Go1PiecewisePDActuator(Go1DelayedPDActuator):
    """Apply the Go2-style piecewise envelope to the Go1 joint torque."""

    def _clip_effort(self, effort, joint_vel):
        nominal = clip_effort(effort, joint_vel, self.actuator_effort_limit, self.actuator_velocity_limit)
        return self.strength_scale * nominal


class Go1FixedEffortPDActuator(Go1DelayedPDActuator):
    """Apply a speed-independent effort limit to the delayed position PD torque."""

    def _clip_effort(self, effort, joint_vel):
        nominal = clip_fixed_effort(effort, joint_vel, self.actuator_effort_limit, self.actuator_velocity_limit)
        return self.strength_scale * nominal


GO1_PD_ACTUATOR_TYPES = {
    actuator.__name__: actuator
    for actuator in (Go1DelayedPDActuator, Go1PiecewisePDActuator, Go1FixedEffortPDActuator)
}


@configclass
class Go1DelayedPDActuatorCfg(DelayedPDActuatorCfg):
    class_type: type = Go1DelayedPDActuator
    strength_scale_range: tuple[float, float] = STRENGTH_SCALE


GO1_ACTUATOR_CFG = Go1DelayedPDActuatorCfg(
    joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
    stiffness=KP,
    damping=KD,
    actuator_effort_limit={f".*_{kind}_joint": value for kind, value in EFFORT_LIMIT.items()},
    actuator_velocity_limit={f".*_{kind}_joint": value for kind, value in VELOCITY_LIMIT.items()},
    # The explicit motor model applies limits, including the sampled strength.
    joint_effort_limit=1.0e9,
    min_delay=0,
    max_delay=0,
    strength_scale_range=(1.0, 1.0),
)

LEGACY_GO1_ACTUATOR_CFG = ISAACLAB_GO1_ACTUATOR_CFG.replace(
    network_file=str(Path(__file__).resolve().parent / "actuators" / "unitree_go1.pt"),
)


class Go1ActuatorNetMLP(ActuatorNetMLP):
    """Use Isaac Lab's Go1 network with simulated command delay and motor strength variation."""

    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.position_targets = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        self.strength_scale = torch.ones((self._num_envs, 1), device=self._device)

    def reset(self, env_ids):
        selection = slice(None) if env_ids is None else env_ids
        super().reset(selection)
        strength = self.strength_scale[selection]
        low, high = self.cfg.strength_scale_range
        self.strength_scale[selection] = torch.empty_like(strength).uniform_(low, high)
        delays = torch.randint(
            self.cfg.min_delay, self.cfg.max_delay + 1, (strength.shape[0],),
            dtype=torch.int, device=self._device,
        )
        self.position_targets.set_time_lag(delays, selection)
        self.position_targets.reset(selection)

    def compute(self, control_action, joint_pos, joint_vel):
        control_action.joint_positions = self.position_targets.compute(control_action.joint_positions)
        return super().compute(control_action, joint_pos, joint_vel)

    def _clip_effort(self, effort, joint_vel):
        return self.strength_scale * super()._clip_effort(effort, joint_vel)


@configclass
class Go1ActuatorNetMLPCfg(ActuatorNetMLPCfg):
    class_type: type = Go1ActuatorNetMLP
    min_delay: int = DELAY_STEPS[0]
    max_delay: int = DELAY_STEPS[1]
    strength_scale_range: tuple[float, float] = STRENGTH_SCALE


LEGACY_GO1_DELAYED_MLP_ACTUATOR_CFG = Go1ActuatorNetMLPCfg(**{
    name: getattr(LEGACY_GO1_ACTUATOR_CFG, name)
    for name in (
        "joint_names_expr", "network_file", "pos_scale", "vel_scale", "torque_scale", "input_order", "input_idx",
        "actuator_effort_limit", "actuator_velocity_limit", "saturation_effort",
    )
}, joint_effort_limit=1.0e9)
