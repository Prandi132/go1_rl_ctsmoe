"""Go1 position PD and compatibility with policies trained using the MLP actuator."""

from pathlib import Path

import numpy as np
import torch

from common.actuation import PositionTargetDelay
from common.mujoco import load_config, resolve_policy_path
from go1_rl_moects.assets import EFFORT_LIMIT, KD, KP, VELOCITY_LIMIT, clip_effort, clip_fixed_effort, clip_legacy_effort


def build_actuator(config: dict, config_path: Path, joint_names: list[str], policy_path: Path | None):
    """Use nominal PD unless the deployment config explicitly selects a network."""
    motor = config["motor"]
    if "network_path" in motor:
        network_path = resolve_policy_path(motor["network_path"], config_path)
        return Go1NetworkActuator(network_path, joint_names, motor)

    effort_model = motor.get("effort_model", "training")
    if effort_model == "fixed":
        return Go1PDActuator(joint_names, motor, clip_fixed_effort)
    if effort_model != "training":
        raise ValueError(f"Unknown Go1 motor.effort_model {effort_model!r}. Expected 'fixed' or 'training'.")

    effort_clip = clip_effort
    if policy_path is not None:
        metadata_path = policy_path.with_name("config.yaml")
        if metadata_path.is_file():
            parameters = load_config(metadata_path).get("training_parameters") or {}
            env = parameters.get("environment") or {}
            robot = env.get("scene", {}).get("robot") or {}
            actuator = robot.get("actuators", {}).get("base_legs") or {}
            actuator_name = actuator.get("class_type", "").rsplit(":", 1)[-1]
            if actuator_name in {"Go1DelayedPDActuator", "Go1ActuatorNetMLP", "ActuatorNetMLP"}:
                effort_clip = clip_legacy_effort
            elif actuator_name == "Go1FixedEffortPDActuator":
                effort_clip = clip_fixed_effort
    return Go1PDActuator(joint_names, motor, effort_clip)


def _joint_limits(joint_names: list[str], motor: dict) -> tuple[np.ndarray, np.ndarray]:
    joint_types = [name.removesuffix("_joint").rsplit("_", 1)[-1] for name in joint_names]
    efforts = motor.get("effort_limit", EFFORT_LIMIT)
    velocities = motor.get("velocity_limit", VELOCITY_LIMIT)
    return (
        np.array([efforts[kind] for kind in joint_types], dtype=np.float32),
        np.array([velocities[kind] for kind in joint_types], dtype=np.float32),
    )


class Go1PDActuator:
    """Apply nominal position PD and the selected Go1 effort limit."""

    def __init__(self, joint_names: list[str], motor: dict, effort_clip=clip_effort) -> None:
        self.kp = float(motor.get("kp", KP))
        self.kd = float(motor.get("kd", KD))
        self.effort_limit, self.velocity_limit = _joint_limits(joint_names, motor)
        self.effort_clip = effort_clip
        delay = int(motor.get("delay_steps", 0))
        self.delay = PositionTargetDelay(delay, len(joint_names))
        limit = "fixed torque caps" if effort_clip is clip_fixed_effort else "torque-speed envelope"
        self.description = f"Go1 PD (Kp={self.kp:g}, Kd={self.kd:g}, delay={delay} physics steps, {limit})"

    def reset(self) -> None:
        self.delay.reset()

    def effort(self, target: np.ndarray, position: np.ndarray, velocity: np.ndarray) -> np.ndarray:
        effort = self.kp * (self.delay.apply(target) - position) - self.kd * velocity
        return self.effort_clip(effort, velocity, self.effort_limit, self.velocity_limit)


class Go1NetworkActuator:
    """Predict torque from three samples of position error and joint velocity."""

    def __init__(self, network_path: Path, joint_names: list[str], motor: dict) -> None:
        self.network = torch.jit.load(str(network_path), map_location="cpu").eval()
        self.effort_limit, self.velocity_limit = _joint_limits(joint_names, motor)
        self.history = np.zeros((len(joint_names), 6), dtype=np.float32)
        self.description = f"Go1 actuator network ({network_path.name})"

    def reset(self) -> None:
        self.history.fill(0.0)

    def effort(self, target: np.ndarray, position: np.ndarray, velocity: np.ndarray) -> np.ndarray:
        self.history[:, 1:3] = self.history[:, :2]
        self.history[:, 4:6] = self.history[:, 3:5]
        # Isaac Lab scales its target-minus-position history by -1 for this network.
        self.history[:, 0] = position - target
        self.history[:, 3] = velocity
        with torch.inference_mode():
            effort = self.network(torch.from_numpy(self.history)).reshape(-1).numpy()

        return clip_legacy_effort(effort, velocity, self.effort_limit, self.velocity_limit)
