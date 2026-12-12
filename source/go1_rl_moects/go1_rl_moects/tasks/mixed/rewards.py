"""Additional rewards for mixed-terrain Go1 training."""

import math

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor


class StillFootSupport(ManagerTermBase):
    """Penalize insufficient upward foot support under sustained near-zero commands."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._near_zero_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        gravity = torch.tensor(env.sim.cfg.gravity, device=env.device)
        self._up = -gravity / gravity.norm()

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self._near_zero_steps[slice(None) if env_ids is None else env_ids] = 0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        sensor_cfg: SceneEntityCfg,
        minimum_support_force: float,
        linear_command_threshold: float,
        yaw_command_threshold: float,
        settle_time: float,
    ) -> torch.Tensor:
        command = env.command_manager.get_command(command_name)
        near_zero = (command[:, :2].abs() < linear_command_threshold).all(dim=1)
        near_zero &= command[:, 2].abs() < yaw_command_threshold
        self._near_zero_steps.add_(1).masked_fill_(~near_zero, 0)
        settle_steps = max(1, math.ceil(settle_time / env.step_dt))
        settled = self._near_zero_steps >= settle_steps

        contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
        forces = contact_sensor.data.net_forces_w_history.torch[:, :, sensor_cfg.body_ids]
        upward_force = forces.mean(dim=1) @ self._up
        shortfall = (1.0 - upward_force / minimum_support_force).clamp(0.0, 1.0)
        return shortfall.mean(dim=1) * settled
