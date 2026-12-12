"""Load the robot task packages used by the project CLI."""

from importlib import import_module
from types import ModuleType


DEFAULT_TASK = "go1-flat"
ROBOT_TASK_PACKAGES = ("go1_rl_moects.tasks",)


def register_robot_tasks() -> tuple[ModuleType, ...]:
    """Import each robot's Gymnasium task registrations."""
    return tuple(import_module(package) for package in ROBOT_TASK_PACKAGES)
