"""Disable automatic resets in `./go1_rl_moects.sh --play --interactive`."""

import torch
from tensordict import TensorDict

from rsl_rl.base.env import RslRlVecEnvWrapper


class ManualResetPlaybackEnv(RslRlVecEnvWrapper):
    """Keep the manager's termination signals while bypassing playback auto-resets."""

    def __init__(self, *args, pause_on_termination: bool, **kwargs):
        super().__init__(*args, **kwargs)
        manager = self.unwrapped.termination_manager
        self._compute_terminations = manager.compute
        self._no_auto_reset = torch.zeros_like(manager.terminated)
        self._terminal_mask = self._no_auto_reset
        self.pause_on_termination = pause_on_termination
        self.hold_message = ""
        self.termination_message = ""
        manager.compute = self._compute_without_reset

    def _compute_without_reset(self) -> torch.Tensor:
        # Isaac Lab uses the return value to select reset IDs. Its per-term
        # results and terminated/time_outs buffers still reflect the real step.
        self._terminal_mask = self._compute_terminations()
        return self._no_auto_reset

    def reset(self):
        obs, extras = super().reset()
        self._terminal_mask = self._no_auto_reset
        self.hold_message = ""
        self.termination_message = ""
        return obs, extras

    def step(self, actions):
        if self.clip_actions is not None:
            actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)

        # The standard wrapper resets environments with non-finite outputs.
        previous_terminal = self._terminal_mask
        obs_dict, rewards, terminated, _, extras = self.env.step(actions)
        obs = TensorDict(obs_dict, batch_size=[self.num_envs])
        invalid, invalid_sources = self._find_nonfinite_envs(obs, rewards)
        new_terminal = self._terminal_mask & ~previous_terminal
        report = new_terminal | invalid
        if report.any().item():
            manager = self.unwrapped.termination_manager
            descriptions = []
            for env_id in report.nonzero(as_tuple=True)[0].tolist():
                reasons = [name for name in manager.active_terms if manager.get_term(name)[env_id].item()]
                reasons.extend(f"non-finite {name}" for name, mask in invalid_sources.items() if mask[env_id].item())
                descriptions.append(f"env {env_id}: {', '.join(reasons)}")
            self.termination_message = "; ".join(descriptions)
            if self.pause_on_termination or invalid.any().item():
                self.hold_message = self.termination_message
                print(f"[INFO] Playback paused ({self.hold_message}). Select Reset and resume to continue.")
            else:
                print(f"[INFO] Termination detected ({self.termination_message}). Playback continues.")
        # Keep policy state across a termination. Viewer-requested resets can still
        # set the environment's terminated flag independently of the manager result.
        dones = (terminated & ~self._terminal_mask).to(dtype=torch.long)
        return obs, rewards, dones, extras
