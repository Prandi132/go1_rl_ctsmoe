"""List the training environments registered by this project."""

import ast
from pathlib import Path

import gymnasium as gym
from locomotion_rl_lab.task_registry import register_robot_tasks


def discover_task_ids(tasks_dir: Path) -> list[str]:
    """Discover literal Gym task IDs declared in task package initializers."""
    task_ids: list[str] = []

    for init_path in sorted(tasks_dir.rglob("__init__.py")):
        syntax_tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
        for node in ast.walk(syntax_tree):
            if not isinstance(node, ast.Call):
                continue
            is_register_call = (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "gym"
                and node.func.attr == "register"
            )
            if not is_register_call:
                continue

            for keyword in node.keywords:
                if keyword.arg == "id" and isinstance(keyword.value, ast.Constant) and isinstance(
                    keyword.value.value, str
                ):
                    task_id = keyword.value.value
                    if task_id not in task_ids:
                        task_ids.append(task_id)

    return task_ids


def main() -> None:
    """Print registered tasks and their configuration entry points."""
    task_ids = dict.fromkeys(
        task_id
        for package in register_robot_tasks()
        for task_id in discover_task_ids(Path(package.__file__).resolve().parent)
    )
    for task_id in task_ids:
        task_spec = gym.spec(task_id)
        print(f"Task:        {task_spec.id}")
        print(f"Entry point: {task_spec.entry_point}")
        print(f"Config:      {task_spec.kwargs['env_cfg_entry_point']}")
        print()


if __name__ == "__main__":
    main()
