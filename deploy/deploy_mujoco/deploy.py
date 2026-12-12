"""Run a Go1 velocity policy in MuJoCo."""

from pathlib import Path

from common.runner import VelocityDeployment, build_arg_parser
from go1.actuator import build_actuator


def main() -> None:
    """Select robot-specific assets and actuation for the common runner."""
    actuators = {"go1": build_actuator}
    args = build_arg_parser("go1", tuple(actuators)).parse_args()
    robot_dir = Path(__file__).resolve().parent / args.robot
    config_path = args.config or robot_dir / "config.yaml"
    actuator = actuators[args.robot]
    VelocityDeployment(args, config_path.expanduser().resolve(), robot_dir, actuator).run()


if __name__ == "__main__":
    main()
