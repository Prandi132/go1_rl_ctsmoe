"""Unitree Go1 assets and motor parameters shared by training and deployment."""

KP = 20.0
KD = 0.5
DELAY_STEPS = (0, 4)
STRENGTH_SCALE = (0.8, 1.2)

# Joint-side Go1 limits, including the additional knee reduction.
EFFORT_LIMIT = {"hip": 23.7, "thigh": 23.7, "calf": 35.55}
VELOCITY_LIMIT = {"hip": 30.1, "thigh": 30.1, "calf": 20.06}

# Use the Go2 curve shape as a normalized approximation for Go1.
_FULL_TORQUE_SPEED_RATIO = 13.5 / 30.0
_DRIVE_TORQUE_RATIO = 20.2 / 23.4


def clip_fixed_effort(effort, _velocity, effort_limit, _velocity_limit):
    """Apply the same symmetric torque limits at every joint speed."""
    return effort.clip(-effort_limit, effort_limit)


def clip_effort(effort, velocity, effort_limit, velocity_limit):
    """Apply a full-torque plateau and a linear roll-off using Go1 joint limits."""
    full_torque_speed = velocity_limit * _FULL_TORQUE_SPEED_RATIO
    speed_fraction = (
        (velocity_limit - abs(velocity)) / (velocity_limit - full_torque_speed)
    ).clip(0.0, 1.0)
    peak_fraction = 1.0 - (1.0 - _DRIVE_TORQUE_RATIO) * ((velocity * effort) > 0.0)
    limit = effort_limit * peak_fraction * speed_fraction
    return effort.clip(-limit, limit)


def clip_legacy_effort(effort, velocity, effort_limit, velocity_limit):
    """Apply the original DC envelope for previously exported Go1 policies."""
    speed_ratio = (velocity / velocity_limit).clip(-2.0, 2.0)
    lower = (effort_limit * (-1.0 - speed_ratio)).clip(-effort_limit, None)
    upper = (effort_limit * (1.0 - speed_ratio)).clip(None, effort_limit)
    return effort.clip(lower, upper)
