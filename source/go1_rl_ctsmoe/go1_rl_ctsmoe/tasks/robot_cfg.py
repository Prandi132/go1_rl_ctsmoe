"""Robot binding and domain randomization for the Go1 tasks."""

from go1_rl_ctsmoe.assets import DELAY_STEPS
from go1_rl_ctsmoe.assets.go1 import GO1_BASE_LINK_NAME, GO1_CFG
from locomotion_rl_lab.envs.velocity import EventCfg, RobotEnvCfg

GO1_TRAIN_NUM_ENVS = 4096
_REFERENCE_ENVS = 8192
_REFERENCE_ROLLOUT_STEPS = 24


def configure_go1(cfg: RobotEnvCfg, *, training: bool = False) -> None:
    """Bind the Go1 and apply its observation and randomization settings."""
    cfg.bind_robot(GO1_CFG, base_link_name=GO1_BASE_LINK_NAME)
    cfg.observations.policy.history_length = 5
    configure_go1_actuator_randomization(cfg, pd_gains=training, action_delay=training, motor_zero_offset=training)
    for physics in (cfg.sim.physics.default, cfg.sim.physics.newton_mjwarp):
        buckets = physics.solver_cfg.body_com_buckets
        buckets.x_offset_range = (-0.03, 0.03)
        buckets.y_offset_range = (-0.03, 0.03)
        buckets.z_offset_range = (-0.03, 0.03)


def configure_go1_actuator_randomization(
    cfg: RobotEnvCfg,
    *,
    pd_gains: bool | None = None,
    action_delay: bool | None = None,
    motor_zero_offset: bool | None = None,
) -> None:
    """Apply explicitly selected actuator randomization settings."""
    if pd_gains is not None or motor_zero_offset is not None:
        original_events = EventCfg()
        if pd_gains is not None:
            cfg.events.randomize_actuator_gains = original_events.randomize_actuator_gains if pd_gains else None
        if motor_zero_offset is not None:
            cfg.events.randomize_motor_zero_offset = (
                original_events.randomize_motor_zero_offset if motor_zero_offset else None
            )
    if action_delay is not None:
        min_delay, max_delay = DELAY_STEPS if action_delay else (0, 0)
        actuator = cfg.scene.robot.actuators["base_legs"]
        cfg.scene.robot.actuators["base_legs"] = actuator.replace(min_delay=min_delay, max_delay=max_delay)


def configure_go1_training_schedule(cfg: RobotEnvCfg, *, rollout_steps: int, world_size: int) -> None:
    """Convert the upstream curriculum milestones to the resolved rollout size."""
    samples_per_iteration = cfg.scene.num_envs * world_size * rollout_steps
    if samples_per_iteration <= 0:
        raise ValueError("The training rollout must collect at least one sample per iteration.")

    def scale_iteration(iteration: int) -> int:
        samples = iteration * _REFERENCE_ENVS * _REFERENCE_ROLLOUT_STEPS
        return (samples + samples_per_iteration - 1) // samples_per_iteration

    commands = cfg.commands.base_velocity
    commands.num_steps_per_iter = rollout_steps
    for stages in (commands.command_range_curriculum, commands.limit_vel_curriculum):
        for stage in stages:
            stage["iter"] = scale_iteration(stage["iter"])
    zero_command = commands.zero_command_curriculum
    if zero_command is not None:
        start = scale_iteration(zero_command["start_iter"])
        end = scale_iteration(zero_command["end_iter"])
        zero_command.update(start_iter=start, end_iter=max(start + 1, end))

    for term in (cfg.curriculum.base_linear_velocity_z, cfg.curriculum.base_height):
        if term is not None:
            start = scale_iteration(term.params["start_it"])
            end = scale_iteration(term.params["end_it"])
            term.params.update(start_it=start, end_it=max(start + 1, end), num_steps_per_iter=rollout_steps)
