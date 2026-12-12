"""Shared position targets and command delay for MuJoCo controllers."""

import numpy as np


class PositionTargetDelay:
    """Delay targets by a fixed number of physics steps."""

    def __init__(self, steps: int, num_joints: int) -> None:
        if steps < 0:
            raise ValueError("motor.delay_steps must be nonnegative.")
        self.targets = np.empty((steps + 1, num_joints), dtype=np.float32)
        self.reset()

    def reset(self) -> None:
        self.initialized = False

    def apply(self, target: np.ndarray) -> np.ndarray:
        if self.initialized:
            self.targets[1:] = self.targets[:-1]
            self.targets[0] = target
        else:
            self.targets[:] = target
            self.initialized = True
        return self.targets[-1]
