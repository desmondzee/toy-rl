"""A bed-slinger 3D printer that must reach goal points on the desk using only its printer axes.

There are no legs or wheels. Locomotion has to come from momentum and stick-slip friction:
fling the bed or toolhead hard one way (feet slip), ease it back slowly (feet stick), and
drop the gantry to briefly unload the feet. It's the same reason real bed-slingers creep
across tables during fast prints, except here the creeping is the goal.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_apply_inverse, quat_from_euler_xyz, sample_uniform

if TYPE_CHECKING:
    from .env_cfg import BedslingerWalkEnvCfg


class BedslingerWalkEnv(DirectRLEnv):
    cfg: BedslingerWalkEnvCfg

    def __init__(self, cfg: BedslingerWalkEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self.robot = self.scene["robot"]
        self.goal_markers = self.scene["goal_marker"] if self.cfg.debug_vis else None

        joint_ids, _ = self.robot.find_joints(list(self.cfg.joint_names), preserve_order=True)
        self._joint_ids = torch.tensor(joint_ids, device=self.device, dtype=torch.long)
        limits = self.robot.data.soft_joint_pos_limits.torch[0, self._joint_ids]
        self._lo, self._hi = limits[:, 0].clone(), limits[:, 1].clone()

        n = self.num_envs
        self.actions = torch.zeros(n, 3, device=self.device)
        self.prev_actions = torch.zeros_like(self.actions)
        self.targets = torch.zeros_like(self.actions)
        self.goal_w = torch.zeros(n, 3, device=self.device)  # world frame, z unused
        self.prev_dist = torch.zeros(n, device=self.device)
        self.goals_reached = torch.zeros(n, device=self.device)
        self.just_reached = torch.zeros(n, dtype=torch.bool, device=self.device)

    # ------------------------------------------------------------------ actions
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.prev_actions.copy_(self.actions)
        self.actions = actions.clamp(-1.0, 1.0)
        target = self._lo + 0.5 * (self.actions + 1.0) * (self._hi - self._lo)
        a = self.cfg.action_smoothing
        self.targets = a * self.targets + (1.0 - a) * target
        self.robot.actuators.target_command.set_position_index(value=self.targets, joint_ids=self._joint_ids)

    def _apply_action(self) -> None:
        pass  # targets persist in the actuator command buffer across decimation substeps

    # ------------------------------------------------------------------ helpers
    def _goal_delta(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Planar vector to the goal in world frame and its length."""
        delta = self.goal_w - self.robot.data.root_pos_w.torch
        delta[:, 2] = 0.0
        return delta, torch.linalg.norm(delta[:, :2], dim=-1)

    def _sample_goals(self, env_ids: torch.Tensor) -> None:
        k = len(env_ids)
        r = sample_uniform(*self.cfg.goal_distance_range, (k,), self.device)
        th = sample_uniform(-math.pi, math.pi, (k,), self.device)
        base = self.robot.data.root_pos_w.torch[env_ids]
        self.goal_w[env_ids, 0] = base[:, 0] + r * torch.cos(th)
        self.goal_w[env_ids, 1] = base[:, 1] + r * torch.sin(th)
        self.goal_w[env_ids, 2] = 0.025
        _, dist = self._goal_delta()
        self.prev_dist[env_ids] = dist[env_ids]

    # ------------------------------------------------------------------ MDP
    def _get_observations(self) -> dict:
        d = self.robot.data
        quat = d.root_quat_w.torch
        delta, dist = self._goal_delta()
        goal_b = quat_apply_inverse(quat, delta)[:, :2]
        jp = d.joint_pos.torch[:, self._joint_ids]
        jp_scaled = 2.0 * (jp - self._lo) / (self._hi - self._lo) - 1.0
        jv = d.joint_vel.torch[:, self._joint_ids]
        obs = torch.cat(
            (
                goal_b,
                dist.unsqueeze(-1),
                d.root_lin_vel_b.torch * self.cfg.lin_vel_scale,
                d.root_ang_vel_b.torch * self.cfg.ang_vel_scale,
                d.projected_gravity_b.torch,
                jp_scaled,
                jv * self.cfg.joint_vel_scale,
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
        ang_vel = torch.sum(torch.square(d.root_ang_vel_b.torch), dim=-1)
        action_rate = torch.sum(torch.square(self.actions - self.prev_actions), dim=-1)

        reached = dist < self.cfg.goal_reached_radius
        tipped = self.reset_terminated

        rew = self.step_dt * (
            self.cfg.rew_progress * closing_speed
            + self.cfg.rew_upright * (1.0 - up_proj)
            + self.cfg.rew_ang_vel * ang_vel
            + self.cfg.rew_action_rate * action_rate / self.step_dt
        )
        rew = rew + self.cfg.rew_goal_bonus * reached.float() + self.cfg.rew_tipped * tipped.float()

        log = self.extras.setdefault("log", {})
        log["Metrics/closing_speed_cm_s"] = 100.0 * closing_speed.mean()
        log["Metrics/goal_dist_m"] = dist.mean()
        log["Metrics/goals_reached_per_ep"] = self.goals_reached.mean()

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
        jv = torch.zeros_like(jp)
        self.robot.write_joint_state_to_sim_index(position=jp, velocity=jv, env_ids=env_ids)

        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self.targets[env_ids] = jp[:, self._joint_ids]
        self.goals_reached[env_ids] = 0.0

        # goals relative to the freshly reset pose (root_pos_w isn't refreshed until the next step)
        r = sample_uniform(*self.cfg.goal_distance_range, (k,), self.device)
        th = sample_uniform(-math.pi, math.pi, (k,), self.device)
        self.goal_w[env_ids, 0] = root_pose[:, 0] + r * torch.cos(th)
        self.goal_w[env_ids, 1] = root_pose[:, 1] + r * torch.sin(th)
        self.goal_w[env_ids, 2] = 0.025
        self.prev_dist[env_ids] = r
