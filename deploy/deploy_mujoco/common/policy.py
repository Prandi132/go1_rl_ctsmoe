"""Resolve TorchScript exports for the selected robot."""

import math
from pathlib import Path

import numpy as np
import torch

from .mujoco import REPOSITORY_ROOT, load_config, resolve_policy_path


def load_policy(
    path_override: str | None,
    config: dict,
    config_path: Path,
    robot_dir: Path,
    *,
    num_obs: int,
    num_actions: int,
    control_dt: float,
) -> tuple[Path, torch.jit.ScriptModule] | None:
    """Load an explicit, configured, or most recently exported policy for this robot."""
    robot = robot_dir.name
    path = path_override or config.get("policy_path")
    if path:
        policy_path = resolve_policy_path(path, config_path)
        if not policy_path.is_file():
            raise FileNotFoundError(f"Policy does not exist: {policy_path}")
    else:
        bundled = robot_dir / "exported/policy.pt"
        candidates = [bundled] if bundled.is_file() else []
        for candidate in (REPOSITORY_ROOT / "logs/rsl_rl").glob("*/*/exported/policy.pt"):
            config_file = candidate.with_name("config.yaml")
            if config_file.is_file() and _task_for_policy(candidate).startswith(f"{robot}-"):
                candidates.append(candidate)
        if not candidates:
            return None
        policy_path = max(candidates, key=lambda candidate: candidate.stat().st_mtime_ns)

    metadata_path = policy_path.with_name("config.yaml")
    if metadata_path.is_file():
        metadata = load_config(metadata_path)
        task = metadata.get("metadata", {}).get("task", "") or ""
        if task and not task.startswith(f"{robot}-"):
            raise ValueError(f"Policy task {task!r} does not match --robot {robot}.")
        model_cfg = metadata.get("deployment_model", {})
        for key, expected in (("single_observation_size", num_obs), ("action_size", num_actions)):
            if key in model_cfg and model_cfg[key] != expected:
                raise ValueError(f"Policy {key} is {model_cfg[key]}, expected {expected}.")
        if "control_dt" in model_cfg and not math.isclose(model_cfg["control_dt"], control_dt, abs_tol=1e-7):
            raise ValueError(f"Policy control_dt is {model_cfg['control_dt']}, expected {control_dt}.")
        _validate_controls(metadata, config)

    try:
        policy = torch.jit.load(str(policy_path), map_location="cpu").eval()
    except RuntimeError as error:
        raise ValueError(f"Could not load {policy_path} as TorchScript. Export policy.pt with --play first.") from error
    return policy_path, policy


def _task_for_policy(path: Path) -> str:
    return load_config(path.with_name("config.yaml")).get("metadata", {}).get("task", "") or ""


def _validate_controls(metadata: dict, config: dict) -> None:
    """Check the training interface when the export includes a config snapshot."""
    model_cfg = metadata.get("deployment_model", {})
    if model_cfg.get("command_kind", config["command_kind"]) != config["command_kind"]:
        raise ValueError("Policy command_kind does not match the deployment config.")
    command_elements = ["lin_vel_x", "lin_vel_y", "ang_vel_z"]
    if model_cfg.get("command_elements", command_elements) != command_elements:
        raise ValueError("Policy velocity commands must use the order vx, vy, yaw rate.")
    command_scale = model_cfg.get("command_observation_scale")
    if command_scale is not None and not np.allclose(command_scale, config["command_scale"]):
        raise ValueError("Policy command observation scale does not match command_scale in the deployment config.")

    parameters = metadata.get("training_parameters", {})
    env = parameters.get("environment") or {}
    action = env.get("actions", {}).get("joint_pos") or {}
    joint_names = action.get("joint_names")
    if joint_names is not None and joint_names != config["policy_joint_names"]:
        raise ValueError("Policy joint order does not match policy_joint_names in the deployment config.")
    scale = action.get("scale")
    if scale is not None:
        scales = list(scale.values()) if isinstance(scale, dict) else [scale]
        if not np.allclose(scales, config["action_scale"]):
            raise ValueError("Policy joint-position scale does not match action_scale in the deployment config.")
    if "clip" in action:
        limits = action["clip"]
        target_limits = config.get("target_angle_clip", [-100.0, 100.0])
        if limits is None or not np.allclose(list(limits.values()), target_limits):
            raise ValueError("Policy joint target limits do not match target_angle_clip in the deployment config.")
    agent = parameters.get("agent") or {}
    if "clip_actions" in agent and agent["clip_actions"] != config.get("action_clip"):
        raise ValueError("Policy raw action clipping does not match action_clip in the deployment config.")
