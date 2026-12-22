"""A front-loading washing machine that must reach goal points using only its own drum.

There are no legs or wheels, just one motor that spins a drum with a soggy lump of laundry stuck to the
wall. The off-axis lump turns the drum into a rotating out-of-balance force of m * r * w^2 in the
cabinet's left/up plane, plus a reaction torque whenever the drum speeds up or slows down. A steady spin
only rattles the machine in place. To actually go somewhere, the policy has to shape the spin (speed up
or slow down at particular drum angles, reverse it) so that the feet unload while the shove points the
way it wants to go, and so that one end of the cabinet pivots around the other to change heading.
That's the classic unbalanced spin cycle that walks across the laundry room, except here the wandering
has a destination.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_apply_inverse, quat_from_euler_xyz, sample_uniform

if TYPE_CHECKING:
    from .env_cfg import WasherWalkEnvCfg


class WasherWalkEnv(DirectRLEnv):
    cfg: WasherWalkEnvCfg

    def __init__(self, cfg: WasherWalkEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self.robot = self.scene["robot"]
        self.goal_markers = self.scene["goal_marker"] if self.cfg.debug_vis else None

        joint_ids, _ = self.robot.find_joints([self.cfg.joint_name])
        self._joint_ids = torch.tensor(joint_ids, device=self.device, dtype=torch.long)

        n = self.num_envs
        self.actions = torch.zeros(n, 1, device=self.device)
        self.prev_actions = torch.zeros_like(self.actions)
        self.speed_cmd = torch.zeros(n, 1, device=self.device)  # drum speed target as a fraction of the cap
        self.goal_w = torch.zeros(n, 3, device=self.device)  # world frame, z unused
        self.prev_dist = torch.zeros(n, device=self.device)
        self.goals_reached = torch.zeros(n, device=self.device)

    # ------------------------------------------------------------------ actions
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.prev_actions.copy_(self.actions)
        self.actions = actions.clamp(-1.0, 1.0)
        # The action turns a speed knob (it ramps the target) rather than setting the speed directly. Zero-mean
        # exploration noise then random-walks the drum through the whole speed range instead of dithering
        # around a standstill, and walking only happens above ~33 rad/s. The ramp (up to ~4 rad/s per 120 Hz step)
        # is faster than the 60 N m motor can follow (~1.7 rad/s per step), so it doesn't limit phase tricks.
        self.speed_cmd = (self.speed_cmd + self.cfg.speed_knob_rate * self.actions).clamp(-1.0, 1.0)
        self.robot.actuators.target_command.set_velocity_index(
            value=self.speed_cmd * self.cfg.drum_max_speed, joint_ids=self._joint_ids
        )

    def _apply_action(self) -> None:
        pass  # the speed target persists in the actuator command buffer across decimation substeps

    # ------------------------------------------------------------------ helpers
    def _goal_delta(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Planar vector to the goal in world frame and its length."""
        delta = self.goal_w - self.robot.data.root_pos_w.torch
        delta[:, 2] = 0.0
        return delta, torch.linalg.norm(delta[:, :2], dim=-1)

    def _sample_goals(self, env_ids: torch.Tensor, base: torch.Tensor | None = None) -> None:
        k = len(env_ids)
        r = sample_uniform(*self.cfg.goal_distance_range, (k,), self.device)
        th = sample_uniform(-math.pi, math.pi, (k,), self.device)
        if base is None:
            base = self.robot.data.root_pos_w.torch[env_ids]
        # keep goals inside the arena so "lost" never becomes the only way to reach them
        origin = self.scene.env_origins[env_ids, :2]
        lim = self.cfg.max_wander - self.cfg.goal_distance_range[1] * 0.5
        gx = torch.clamp(base[:, 0] + r * torch.cos(th), origin[:, 0] - lim, origin[:, 0] + lim)
        gy = torch.clamp(base[:, 1] + r * torch.sin(th), origin[:, 1] - lim, origin[:, 1] + lim)
        self.goal_w[env_ids, 0] = gx
        self.goal_w[env_ids, 1] = gy
        self.goal_w[env_ids, 2] = 0.006
        self.prev_dist[env_ids] = torch.hypot(gx - base[:, 0], gy - base[:, 1])

    # ------------------------------------------------------------------ MDP
    def _get_observations(self) -> dict:
        d = self.robot.data
        quat = d.root_quat_w.torch
        delta, dist = self._goal_delta()
        goal_b = quat_apply_inverse(quat, delta)[:, :2]
        q = d.joint_pos.torch[:, self._joint_ids]
        qd = d.joint_vel.torch[:, self._joint_ids]
        obs = torch.cat(
            (
                goal_b,
                dist.unsqueeze(-1),
                d.root_lin_vel_b.torch * self.cfg.lin_vel_scale,
                d.root_ang_vel_b.torch * self.cfg.ang_vel_scale,
                d.projected_gravity_b.torch,
                torch.sin(q),
                torch.cos(q),
                qd / self.cfg.drum_max_speed,
                self.speed_cmd,
                self.actions,
            ),
            dim=-1,
        )
        if self.goal_markers is not None:
            self.goal_markers.visualize(translations=self.goal_w)
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        d = self.robot.data
        _, dist = self._goal_delta()
        closing_speed = (self.prev_dist - dist) / self.step_dt
        up_proj = -d.projected_gravity_b.torch[:, 2]
        tilt_rate = torch.sum(torch.square(d.root_ang_vel_b.torch[:, :2]), dim=-1)
        hop = torch.clamp(d.root_pos_w.torch[:, 2] - self.cfg.hop_free_height, min=0.0)
        action_rate = torch.sum(torch.square(self.actions - self.prev_actions), dim=-1)
        drum_speed = d.joint_vel.torch[:, self._joint_ids[0]].abs()
        idle = torch.clamp(1.0 - drum_speed / self.cfg.idle_speed, min=0.0)

        reached = dist < self.cfg.goal_reached_radius
        tipped = self.reset_terminated

        rew = self.step_dt * (
            self.cfg.rew_progress * closing_speed
            + self.cfg.rew_upright * (1.0 - up_proj)
            + self.cfg.rew_tilt_rate * tilt_rate
            + self.cfg.rew_hop * hop
            + self.cfg.rew_idle * idle
            + self.cfg.rew_action_rate * action_rate / self.step_dt
        )
        rew = rew + self.cfg.rew_goal_bonus * reached.float() + self.cfg.rew_tipped * tipped.float()

        log = self.extras.setdefault("log", {})
        log["Metrics/closing_speed_cm_s"] = 100.0 * closing_speed.mean()
        log["Metrics/goal_dist_m"] = dist.mean()
        log["Metrics/goals_reached_per_ep"] = self.goals_reached.mean()
        log["Metrics/drum_speed_abs"] = drum_speed.mean()
        log["Metrics/idle_frac"] = (drum_speed < 5.0).float().mean()
        log["Metrics/ride_height_cm"] = 100.0 * d.root_pos_w.torch[:, 2].mean()

        self.prev_dist = dist
        # new goal for anyone who made it; progress term restarts from the new distance
        if torch.any(reached):
            ids = reached.nonzero(as_tuple=False).squeeze(-1)
            self.goals_reached[ids] += 1.0
            self._sample_goals(ids)
        return rew

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        d = self.robot.data
        up_proj = -d.projected_gravity_b.torch[:, 2]
        wander = torch.linalg.norm(d.root_pos_w.torch[:, :2] - self.scene.env_origins[:, :2], dim=-1)
        tipped = up_proj < self.cfg.min_up_proj
        lost = wander > self.cfg.max_wander
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return tipped, time_out | lost

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        super()._reset_idx(env_ids)

        k = len(env_ids)
        root_pose = self.robot.data.default_root_pose.torch[env_ids].clone()
        root_pose[:, :3] += self.scene.env_origins[env_ids]
        yaw = sample_uniform(*self.cfg.initial_yaw_range, (k,), self.device)
        zeros = torch.zeros_like(yaw)
        root_pose[:, 3:7] = quat_from_euler_xyz(zeros, zeros, yaw)
        self.robot.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
        self.robot.write_root_velocity_to_sim_index(
            root_velocity=self.robot.data.default_root_vel.torch[env_ids], env_ids=env_ids
        )
        jp = self.robot.data.default_joint_pos.torch[env_ids].clone()
        jp[:, self._joint_ids] = sample_uniform(-math.pi, math.pi, (k, 1), self.device)  # laundry lands anywhere
        # start some episodes mid-spin, so the walking regime is seen from the first iteration
        spin = sample_uniform(-1.0, 1.0, (k, 1), self.device)
        spin = torch.where(torch.rand(k, 1, device=self.device) < self.cfg.init_spin_prob, spin, torch.zeros_like(spin))
        jv = torch.zeros_like(jp)
        jv[:, self._joint_ids] = spin * self.cfg.drum_max_speed
        self.robot.write_joint_state_to_sim_index(position=jp, velocity=jv, env_ids=env_ids)
        self.speed_cmd[env_ids] = spin

        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self.goals_reached[env_ids] = 0.0
        # goals relative to the freshly reset pose (root_pos_w isn't refreshed until the next step)
        self._sample_goals(env_ids, base=root_pose[:, :3])
