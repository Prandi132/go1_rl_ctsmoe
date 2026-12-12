"""Run an exported quadruped velocity policy in MuJoCo.

The policy consumes one 45-dimensional proprioceptive frame and maintains its
observation history internally. Commands are body-frame linear
velocities and yaw rate [vx, vy, yaw_rate] in [m/s, m/s, rad/s]. The gamepad's
left stick controls forward/lateral velocity and its right stick controls yaw.
Fixed commands are the default. Use --interactive for velocity sliders,
--joystick for gamepad control, or --headless --no-real-time for batch runs.
Set MUJOCO_GL=egl when recording an offscreen video.
CPU inference uses one thread by default; tune it with --inference-threads.
The interactive viewer refreshes at --viewer-fps (default 60) independently of physics.
"""

from __future__ import annotations

import argparse
import copy
import math
import threading
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import torch

from .mujoco import (
    DEPLOY_DIR,
    configure_mujoco,
    extract_policy_action,
    get_gravity_orientation,
    get_joint_indices,
    get_velocity_joystick_command,
    initialize_joystick,
    load_config,
    quat_rotate_inverse,
    resolve_model_path,
)
from .policy import load_policy
from .render_utils import MujocoRenderUtils


def build_arg_parser(default_robot: str, robots: tuple[str, ...] = ("go1",)) -> argparse.ArgumentParser:
    """Build the velocity deployment command-line arguments."""
    parser = argparse.ArgumentParser(description="Run an exported robot velocity policy in MuJoCo.")
    parser.add_argument("--robot", choices=robots, default=default_robot, help=f"Robot (default: {default_robot}).")
    parser.add_argument("--config", type=Path, help="Override the selected robot's deployment config.")
    parser.add_argument("--policy", type=str, default=None, help="Override config policy_path.")
    parser.add_argument("--terrain", type=str, default=None, help="Terrain name from the config.")
    parser.add_argument("--xml", type=str, default=None, help="Use a custom MuJoCo scene XML.")
    parser.add_argument(
        "--command",
        type=float,
        nargs=3,
        metavar=("VX", "VY", "YAW_RATE"),
        help="Body-frame velocity [vx, vy, yaw_rate] in [m/s, m/s, rad/s].",
    )
    parser.add_argument("--duration", type=float, help="Optional wall-clock limit in seconds. Runs until stopped by default.")
    command_mode = parser.add_mutually_exclusive_group()
    command_mode.add_argument("--interactive", action="store_true", help="Open sliders for live velocity commands.")
    command_mode.add_argument("--joystick", action="store_true", help="Read live velocity commands from a gamepad.")
    command_mode.add_argument("--no-joystick", action="store_true", help="Use a fixed velocity command (default).")
    parser.add_argument("--no-real-time", action="store_true")
    parser.add_argument("--inference-threads", type=int, default=1, help="CPU threads for policy inference.")
    parser.add_argument("--viewer-fps", type=float, default=60.0, help="Maximum interactive viewer refresh rate.")
    parser.add_argument("--headless", action="store_true", help="Run without the interactive MuJoCo viewer.")
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--video-path", type=Path, default=None)
    return parser


class VelocityDeployment:
    """Run an exported proprioceptive velocity policy with the training motor model."""

    def __init__(self, args: argparse.Namespace, config_path: Path, robot_dir: Path, actuator_factory) -> None:
        """Retain the deployment arguments and configuration path."""
        self.args = args
        self.config_path = config_path
        self.robot_dir = robot_dir
        self.actuator_factory = actuator_factory

    def run(self) -> None:
        """Run physics and policy control with independently paced visualization."""
        args = self.args
        if args.inference_threads < 1:
            raise ValueError("inference_threads must be at least one")
        if not math.isfinite(args.viewer_fps) or args.viewer_fps <= 0.0:
            raise ValueError("viewer_fps must be finite and positive")
        if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0.0):
            raise ValueError("duration must be finite and positive")
        if args.interactive and args.headless:
            raise ValueError("--interactive requires the MuJoCo viewer; omit --headless.")
        torch.set_num_threads(args.inference_threads)
        config = load_config(self.config_path)
        command_kind = str(config.get("command_kind", ""))
        if command_kind != "command/body/velocity":
            raise ValueError(f"Expected command_kind=command/body/velocity, got {command_kind!r}.")
        configured_command = np.asarray(
            args.command if args.command is not None else config["command"], dtype=np.float32
        )
        maximum_velocity_command = np.asarray(config["max_velocity_command"], dtype=np.float32)
        for name, value in (
            ("command", configured_command),
            ("max_velocity_command", maximum_velocity_command),
        ):
            if value.shape != (3,) or not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must contain three finite values")
        if np.any(maximum_velocity_command < 0.0):
            raise ValueError("max_velocity_command must contain nonnegative velocity limits")

        terrain = args.terrain or config["terrain"]
        xml_path = resolve_model_path(config, self.robot_dir / "assets", terrain, args.xml)
        if not xml_path.is_file():
            raise FileNotFoundError(f"MuJoCo model does not exist: {xml_path}")

        model = mujoco.MjModel.from_xml_path(str(xml_path))
        data = mujoco.MjData(model)
        configure_mujoco(model, config)

        num_actions = int(config["num_actions"])
        num_observations = int(config["num_obs"])
        if num_observations != 9 + 3 * num_actions:
            raise ValueError("Expected num_obs = 9 + 3 * num_actions for the current policy observation layout")

        control_decimation = int(config["control_decimation"])
        if control_decimation < 1:
            raise ValueError("control_decimation must be at least one")
        control_dt = model.opt.timestep * control_decimation
        selection = load_policy(
            args.policy, config, self.config_path, self.robot_dir,
            num_obs=num_observations, num_actions=num_actions, control_dt=control_dt,
        )
        if selection is None:
            if args.interactive or not config.get("allow_standing_preview", False) or (
                args.command is not None and np.any(configured_command)
            ):
                raise ValueError("No policy found. Export a matching checkpoint with --play or pass --policy PATH.")
            policy_path, policy = None, None
            configured_command.fill(0.0)
        else:
            policy_path, policy = selection

        mujoco_joint_names = list(config["mujoco_joint_names"])
        policy_joint_names = list(config["policy_joint_names"])
        if (
            len(mujoco_joint_names) != num_actions
            or len(policy_joint_names) != num_actions
            or len(set(mujoco_joint_names)) != num_actions
            or set(mujoco_joint_names) != set(policy_joint_names)
        ):
            raise ValueError("MuJoCo and policy joint-name lists must contain the same num_actions joints")

        policy_from_mujoco = np.array([mujoco_joint_names.index(name) for name in policy_joint_names])
        mujoco_from_policy = np.array([policy_joint_names.index(name) for name in mujoco_joint_names])
        qpos_indices, qvel_indices, actuator_indices = get_joint_indices(model, mujoco_joint_names)

        actuator = self.actuator_factory(config, self.config_path, mujoco_joint_names, policy_path)
        default_position_policy = np.asarray(config["default_angles"], dtype=np.float32)
        if default_position_policy.shape != (num_actions,):
            raise ValueError(f"default_angles must contain {num_actions} values")
        default_position_mujoco = default_position_policy[mujoco_from_policy]
        data.qpos[qpos_indices] = default_position_mujoco
        mujoco.mj_forward(model, data)

        if hasattr(policy, "reset"):
            policy.reset()

        command_scale = np.asarray(config["command_scale"], dtype=np.float32)
        if command_scale.shape != (3,) or not np.all(np.isfinite(command_scale)):
            raise ValueError("command_scale must contain three finite values.")
        observation_scale = np.asarray(
            [float(config["ang_vel_scale"])] * 3 + [1.0] * 3 + list(command_scale)
            + [float(config["dof_pos_scale"])] * num_actions
            + [float(config["dof_vel_scale"])] * num_actions + [1.0] * num_actions,
            dtype=np.float32,
        )
        observation_clip = config.get("observation_clip", 100.0)
        raw_action_clip = config.get("action_clip")
        target_angle_clip = config.get("target_angle_clip", (-100.0, 100.0))

        action = np.zeros(num_actions, dtype=np.float32)
        target_position_mujoco = default_position_mujoco.copy()
        observation = np.zeros(num_observations, dtype=np.float32)
        observation_tensor = torch.from_numpy(observation).unsqueeze(0)
        # Compile/warm the stateful export before starting the simulation clock.
        # Restore history so warmup observations cannot affect the first action.
        if hasattr(policy, "reset"):
            with torch.inference_mode():
                for _ in range(getattr(policy, "history_len", 10)):
                    policy(observation_tensor)
                policy.reset()

        real_time = bool(config["real_time"]) and not args.no_real_time
        pygame, joystick = initialize_joystick(policy is not None and args.joystick)
        panel = None
        command_source = "joystick" if joystick is not None else "fixed"
        if args.interactive:
            command_source = "interactive"

        def update_command() -> np.ndarray:
            """Read the selected body-frame velocity command."""
            if panel is not None:
                return panel.command()
            if joystick is None:
                return configured_command
            return get_velocity_joystick_command(pygame, joystick, maximum_velocity_command)

        command = update_command()
        render_utils = MujocoRenderUtils()

        video_renderer = None
        video_writer = None
        video_frame_interval = 1
        if args.save_video:
            import imageio.v2 as imageio

            policy_label = policy_path.stem if policy_path is not None else "standing_preview"
            video_path = args.video_path or DEPLOY_DIR / "videos" / f"{args.robot}_{policy_label}_{terrain}.mp4"
            video_path = video_path.expanduser().resolve()
            video_path.parent.mkdir(parents=True, exist_ok=True)
            video_renderer = mujoco.Renderer(model, height=360, width=640)
            video_fps = 50
            video_frame_interval = max(1, round(1.0 / (model.opt.timestep * video_fps)))
            video_writer = imageio.get_writer(video_path, fps=video_fps)
            print(f"[INFO] Recording video to: {video_path}")

        print(f"[INFO] Robot: {args.robot}")
        if policy_path is None:
            print("[INFO] No Go1 policy found. Standing preview only; use --policy PATH for policy inference.")
        else:
            print(f"[INFO] Policy: {policy_path}")
        print(f"[INFO] Terrain: {terrain} ({xml_path})")
        print(f"[INFO] Command kind: {command_kind}")
        print(f"[INFO] Command source: {command_source}")
        print(f"[INFO] Physics dt: {model.opt.timestep:.4f} s, control dt: {control_dt:.4f} s")
        print(f"[INFO] Actuator: {actuator.description}")
        print(f"[INFO] CPU inference threads: {torch.get_num_threads()}, viewer limit: {args.viewer_fps:g} Hz")

        def _reset_deployment_episode() -> None:
            """Reset simulation, policy history and cached command inputs together."""
            mujoco.mj_resetData(model, data)
            data.qpos[qpos_indices] = default_position_mujoco
            data.ctrl.fill(0.0)
            mujoco.mj_forward(model, data)

            action.fill(0.0)
            target_position_mujoco[:] = default_position_mujoco
            observation.fill(0.0)
            actuator.reset()
            with torch.inference_mode():
                if hasattr(policy, "reset"):
                    policy.reset()

        counter = 0
        previous_sim_time = float(data.time)
        viewer_interval = 1.0 / args.viewer_fps
        maximum_catchup = max(0.1, control_dt)
        viewer = None
        viewer_threads: list[threading.Thread] = []
        try:
            if args.interactive:
                from .interactive import VelocityCommandPanel

                initial_command = configured_command if args.command is not None else np.zeros_like(configured_command)
                slider_limits = np.array((4.0, 2.0, 3.0), dtype=np.float32)
                panel = VelocityCommandPanel(initial_command, slider_limits)
                command = panel.command()
            if not args.headless:
                existing_threads = set(threading.enumerate())
                viewer = mujoco.viewer.launch_passive(model, data)
                viewer_threads = [
                    thread for thread in threading.enumerate()
                    if thread not in existing_threads and thread.name.endswith(" (_launch_internal)")
                ]
                with viewer.lock():
                    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                    viewer.cam.trackbodyid = mujoco.mj_name2id(
                        model, mujoco.mjtObj.mjOBJ_BODY, config.get("base_body", "base")
                    )
                    viewer.cam.distance = 2.0
                    viewer.cam.elevation = -20.0
                    viewer.cam.azimuth = 60.0

            start_time = time.perf_counter()
            deadline = start_time + args.duration if args.duration is not None else None
            next_step_time = start_time
            next_viewer_time = start_time
            next_status_time = start_time
            while (viewer is None or viewer.is_running()) and (
                deadline is None or time.perf_counter() < deadline
            ):
                if policy is not None and counter % control_decimation == 0:
                    command = update_command()
                    joint_position_policy = data.qpos[qpos_indices][policy_from_mujoco]
                    joint_velocity_policy = data.qvel[qvel_indices][policy_from_mujoco]
                    observation[0:3] = data.qvel[3:6]
                    observation[3:6] = get_gravity_orientation(data.qpos[3:7])
                    observation[6:9] = command
                    observation[9 : 9 + num_actions] = joint_position_policy - default_position_policy
                    observation[9 + num_actions : 9 + 2 * num_actions] = joint_velocity_policy
                    observation[9 + 2 * num_actions : 9 + 3 * num_actions] = action
                    np.clip(observation, -observation_clip, observation_clip, out=observation)
                    observation *= observation_scale

                    with torch.inference_mode():
                        policy_output = policy(observation_tensor)
                    action = extract_policy_action(policy_output).detach().cpu().numpy().reshape(-1)
                    if action.shape != (num_actions,) or not np.all(np.isfinite(action)):
                        raise ValueError(f"Policy must return {num_actions} finite actions, got shape {action.shape}.")
                    if raw_action_clip is not None:
                        action = np.clip(action, -raw_action_clip, raw_action_clip)
                    target_position_policy = default_position_policy + action * float(config["action_scale"])
                    target_position_policy = np.clip(target_position_policy, *target_angle_clip)
                    target_position_mujoco = target_position_policy[mujoco_from_policy]

                joint_position = data.qpos[qpos_indices]
                joint_velocity = data.qvel[qvel_indices]
                effort = actuator.effort(target_position_mujoco, joint_position, joint_velocity)
                data.ctrl[actuator_indices] = effort
                mujoco.mj_step(model, data)
                post_step_time = float(data.time)

                render_utils.update(command, data)
                if viewer is not None and time.perf_counter() >= next_viewer_time:
                    if panel is not None and not panel.update():
                        break
                    with viewer.lock():
                        render_utils.update_external_rendering(viewer, target="viewer")
                    viewer.sync()
                    next_viewer_time += viewer_interval
                    if next_viewer_time < time.perf_counter():
                        next_viewer_time = time.perf_counter() + viewer_interval

                # The native viewer's Reset button rewinds data.time. Detect a
                # reset whether it occurred before mj_step or during viewer.sync().
                reset_detected = (
                    post_step_time + 1.0e-9 < previous_sim_time
                    or float(data.time) + 1.0e-9 < post_step_time
                )
                if reset_detected:
                    _reset_deployment_episode()
                    command = update_command()
                    counter = 0
                    previous_sim_time = float(data.time)
                    next_step_time = time.perf_counter()
                    next_viewer_time = next_step_time
                    print("\n[INFO] Viewer reset: simulation, policy state and command source restored.")
                    continue

                if video_writer is not None and video_renderer is not None and counter % video_frame_interval == 0:
                    camera = -1
                    if viewer is not None:
                        with viewer.lock():
                            camera = copy.copy(viewer.cam)
                    video_renderer.update_scene(data, camera=camera)
                    render_utils.update_external_rendering(video_renderer, target="renderer")
                    video_writer.append_data(video_renderer.render())

                counter += 1
                if time.perf_counter() >= next_status_time:
                    next_status_time = time.perf_counter() + 0.2
                    quaternion = data.qpos[3:7]
                    local_velocity = quat_rotate_inverse(quaternion, data.qvel[:3])
                    qw, qx, qy, qz = quaternion
                    heading = math.atan2(
                        2.0 * (qw * qz + qx * qy),
                        1.0 - 2.0 * (qy * qy + qz * qz),
                    )
                    print(
                        f"\r{command_source} command "
                        f"[{command[0]:+.2f}, {command[1]:+.2f}, {command[2]:+.2f}]  "
                        f"Velocity [{local_velocity[0]:+.2f}, {local_velocity[1]:+.2f}]  "
                        f"Heading {math.degrees(heading):+6.1f} deg",
                        end="",
                    )

                previous_sim_time = float(data.time)

                if real_time:
                    next_step_time += model.opt.timestep
                    now = time.perf_counter()
                    # Recover from ordinary overruns without accumulating drift;
                    # discard excessive backlog after pauses or long GUI stalls.
                    if now - next_step_time > maximum_catchup:
                        next_step_time = now
                    remaining = next_step_time - now
                    if remaining > 0.0:
                        time.sleep(remaining)
        except KeyboardInterrupt:
            pass
        finally:
            print()
            if panel is not None:
                panel.close()
            if viewer is not None:
                viewer.close()
                # close() only requests exit on MuJoCo 3.12. Wait for the
                # passive render thread before GLFW's interpreter-exit handler.
                for thread in viewer_threads:
                    thread.join()
            if video_writer is not None:
                video_writer.close()
            if video_renderer is not None:
                video_renderer.close()
            if pygame is not None:
                pygame.quit()
