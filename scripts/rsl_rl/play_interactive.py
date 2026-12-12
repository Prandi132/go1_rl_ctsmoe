"""Newton GL controls for `./go1_rl_moects.sh --play --interactive`."""

from __future__ import annotations

from math import isclose

import torch
from pyglet.math import Vec3

from isaaclab.envs.mdp import UniformVelocityCommand, UniformVelocityCommandCfg


_STOP = (0.0, 0.0, 0.0)
_SLIDERS = (("vx (m/s)", 4.0), ("vy (m/s)", 2.0), ("wz (rad/s)", 3.0))
_CAMERA_OFFSET = Vec3(3.0, -3.0, 1.7)


class InteractiveVelocityCommand(UniformVelocityCommand):
    """Keep UI commands in the standard base-frame velocity command buffer."""

    def _resample_command(self, env_ids) -> None:
        """Keep the user's command through resampling and episode resets."""

    def set_target(self, env_id: int, target: list[float], *, control_all: bool) -> None:
        command = self.command
        value = command.new_tensor(target)
        if control_all:
            command[:] = value
        else:
            command.zero_()
            command[env_id] = value


def configure_interactive_play(env_cfg) -> None:
    """Configure a manual command source for this playback session."""
    env_cfg.commands.base_velocity = UniformVelocityCommandCfg(
        class_type=InteractiveVelocityCommand,
        asset_name="robot",
        resampling_time_range=(5.0, 5.0),
        heading_command=False,
        rel_standing_envs=0.0,
        ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 0.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0)
        ),
    )
    env_cfg.terminations.time_out = None


class PlaybackControls:
    """Select the observed robot, adjust its command, and follow it with the camera."""

    def __init__(self, env, camera, robot_name: str, *, manual_reset: bool) -> None:
        self.robot = env.scene["robot"]
        self.command_term = env.command_manager.get_term("base_velocity")
        self.camera = camera
        self.robot_name = robot_name
        self.labels = [f"{robot_name} {index}" for index in range(env.num_envs)]
        self.selected = 0
        self.control_all = False
        self.follow = True
        self.target = list(_STOP)
        self.measured = _STOP
        self.manual_reset = manual_reset
        self.reset_requested = False
        self.hold_message = ""
        self.termination_message = ""
        self._follow_target: Vec3 | None = None
        self._follow_angles: tuple[float, float] | None = None

    def draw(self, imgui) -> None:
        """Render sliders and apply changed targets in the viewer's UI callback."""
        imgui.separator()
        imgui.text(f"{self.robot_name} Controls")
        changed_robot, self.selected = imgui.combo("Robot", self.selected, self.labels)
        changed_scope, self.control_all = imgui.checkbox("Control all robots", self.control_all)
        _, self.follow = imgui.checkbox("Follow selected robot", self.follow)
        if self.manual_reset and imgui.button("Reset and resume" if self.hold_message else "Reset robots"):
            self.reset_requested = True
        if self.hold_message:
            imgui.text_wrapped(f"Paused after termination ({self.hold_message})")
            return
        if self.termination_message:
            imgui.text_wrapped(f"Last termination ({self.termination_message})")
        changed = changed_robot or changed_scope
        for index, (label, limit) in enumerate(_SLIDERS):
            edited, value = imgui.slider_float(label, self.target[index], -limit, limit, "%.2f")
            if edited:
                self.target[index] = value
                changed = True
        if imgui.button("Zero velocity"):
            self.target[:] = _STOP
            changed = True
        if changed:
            self.command_term.set_target(self.selected, self.target, control_all=self.control_all)
        vx, vy, wz = self.measured
        imgui.text(f"Actual vx / vy / wz: {vx:+.2f} / {vy:+.2f} / {wz:+.2f}")

    def clear_command(self) -> None:
        """Return all robots to zero velocity command before a manual restart."""
        self.target[:] = _STOP
        self.command_term.set_target(self.selected, self.target, control_all=True)

    def update_view(self) -> None:
        """Refresh measured velocities and keep the active camera aimed at the robot."""
        data = self.robot.data
        index = self.selected
        linear = data.root_lin_vel_b.torch[index, :2]
        yaw_rate = data.root_ang_vel_b.torch[index, 2:3]
        if not self.follow:
            self.measured = tuple(torch.cat((linear, yaw_rate)).tolist())
            self._follow_target = None
            return

        state = torch.cat((linear, yaw_rate, data.root_pos_w.torch[index])).tolist()
        self.measured = tuple(state[:3])
        x, y, z = state[3:]
        target = Vec3(x, y, z + 0.25)
        camera = self.camera
        if self._follow_angles is None:
            camera.pos = target + _CAMERA_OFFSET
        elif self._follow_target is None or not (
            isclose(camera.yaw, self._follow_angles[0], abs_tol=1e-6)
            and isclose(camera.pitch, self._follow_angles[1], abs_tol=1e-6)
        ):
            camera.pos = target - camera.get_front() * camera.pivot_distance
        else:
            camera.translate(target - self._follow_target)
        camera.look_at(target)
        self._follow_target = target
        self._follow_angles = (camera.yaw, camera.pitch)


def attach_interactive_controls(env, task: str, *, manual_reset: bool) -> PlaybackControls:
    """Attach controls after the on-screen Newton GL visualizer has started."""
    visualizer = next(
        (viz for viz in env.sim.visualizers if viz.cfg.visualizer_type == "newton_gl"), None
    )
    camera = getattr(getattr(visualizer, "_viewer", None), "camera", None)
    if camera is None:
        raise RuntimeError("Interactive playback requires an initialized on-screen Newton OpenGL viewer.")
    robot_name = task.split(":")[-1].split("-", 1)[0].capitalize()
    controls = PlaybackControls(env, camera, robot_name, manual_reset=manual_reset)
    visualizer.register_ui_callback(controls.draw, position="panel")
    print(f"[INFO] Use {robot_name} Controls in the Newton Viewer panel to select and control a robot.")
    return controls
