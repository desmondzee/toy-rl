"""A motorised fridge that must reach goal points on the kitchen floor.

Actuators: the door hinge and four motorised levelling feet. There are no wheels. To get anywhere
it has to rock onto a corner, pivot or shuffle (door swings throw a big yaw reaction), and set
down, all without passing its tipping angle. Episodes end if it tilts past ``max_tilt``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import quat_apply_inverse, quat_from_euler_xyz, sample_uniform

if TYPE_CHECKING:
    from .env_cfg import FridgeWalkEnvCfg


class FridgeWalkEnv(DirectRLEnv):
    cfg: FridgeWalkEnvCfg

    def __init__(self, cfg: FridgeWalkEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self.robot = self.scene["robot"]
        self.goal_markers = self.scene["goal_marker"] if self.cfg.debug_vis else None

        joint_ids, _ = self.robot.find_joints(list(self.cfg.joint_names), preserve_order=True)
        self._joint_ids = torch.tensor(joint_ids, device=self.device, dtype=torch.long)
        limits = self.robot.data.soft_joint_pos_limits.torch[0, self._joint_ids]
        self._lo, self._hi = limits[:, 0].clone(), limits[:, 1].clone()
        self._cos_max_tilt = math.cos(self.cfg.max_tilt)

        n, a = self.num_envs, len(self.cfg.joint_names)
        self.actions = torch.zeros(n, a, device=self.device)
        self.prev_actions = torch.zeros_like(self.actions)
        self.goal_w = torch.zeros(n, 3, device=self.device)
        self.prev_dist = torch.zeros(n, device=self.device)
        self.goals_reached = torch.zeros(n, device=self.device)

    # ------------------------------------------------------------------ actions
    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.prev_actions.copy_(self.actions)
        self.actions = actions.clamp(-1.0, 1.0)
        target = self._lo + 0.5 * (self.actions + 1.0) * (self._hi - self._lo)
        self.robot.actuators.target_command.set_position_index(value=target, joint_ids=self._joint_ids)

    def _apply_action(self) -> None:
        pass

    # ------------------------------------------------------------------ helpers
    def _goal_delta(self) -> tuple[torch.Tensor, torch.Tensor]:
        delta = self.goal_w - self.robot.data.root_pos_w.torch
        delta[:, 2] = 0.0
        return delta, torch.linalg.norm(delta[:, :2], dim=-1)

    def _place_goals(self, env_ids: torch.Tensor, base_xy: torch.Tensor) -> torch.Tensor:
        k = len(env_ids)
        r = sample_uniform(*self.cfg.goal_distance_range, (k,), self.device)
        th = sample_uniform(-math.pi, math.pi, (k,), self.device)
        self.goal_w[env_ids, 0] = base_xy[:, 0] + r * torch.cos(th)
        self.goal_w[env_ids, 1] = base_xy[:, 1] + r * torch.sin(th)
        self.goal_w[env_ids, 2] = 0.003
        return r

    def _tilt(self) -> torch.Tensor:
        up = (-self.robot.data.projected_gravity_b.torch[:, 2]).clamp(-1.0, 1.0)
        return torch.acos(up)

    # ------------------------------------------------------------------ MDP
    def _get_observations(self) -> dict:
        d = self.robot.data
        delta, dist = self._goal_delta()
        goal_b = quat_apply_inverse(d.root_quat_w.torch, delta)[:, :2]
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
        tilt = self._tilt()
        tilt_excess = (tilt - self.cfg.tilt_free).clamp(min=0.0)
        ang_vel = torch.sum(torch.square(d.root_ang_vel_b.torch), dim=-1)
        door_pos = d.joint_pos.torch[:, self._joint_ids[0]]
        door_vel = d.joint_vel.torch[:, self._joint_ids[0]]
        slam = torch.where(door_pos < math.radians(10.0), (-door_vel).clamp(min=0.0) ** 2, 0.0)
        action_rate = torch.sum(torch.square(self.actions - self.prev_actions), dim=-1)

        reached = dist < self.cfg.goal_reached_radius
        toppled = self.reset_terminated

        rew = self.step_dt * (
            self.cfg.rew_progress * closing_speed
            + self.cfg.rew_tilt * tilt_excess**2
            + self.cfg.rew_ang_vel * ang_vel
            + self.cfg.rew_door_slam * slam
            + self.cfg.rew_action_rate * action_rate / self.step_dt
        )
        rew = rew + self.cfg.rew_goal_bonus * reached.float() + self.cfg.rew_toppled * toppled.float()

        log = self.extras.setdefault("log", {})
        log["Metrics/closing_speed_cm_s"] = 100.0 * closing_speed.mean()
        log["Metrics/goal_dist_m"] = dist.mean()
        log["Metrics/goals_reached_per_ep"] = self.goals_reached.mean()
        log["Metrics/tilt_deg"] = torch.rad2deg(tilt).mean()
        log["Metrics/door_open_deg"] = torch.rad2deg(door_pos).mean()

        self.prev_dist = dist
        if torch.any(reached):
            ids = reached.nonzero(as_tuple=False).squeeze(-1)
            self.goals_reached[ids] += 1.0
            self._place_goals(ids, d.root_pos_w.torch[ids, :2])
            _, new_dist = self._goal_delta()
            self.prev_dist[ids] = new_dist[ids]
        return rew

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        d = self.robot.data
        up_proj = -d.projected_gravity_b.torch[:, 2]
        wander = torch.linalg.norm(d.root_pos_w.torch[:, :2] - self.scene.env_origins[:, :2], dim=-1)
        toppled = up_proj < self._cos_max_tilt
        lost = wander > self.cfg.max_wander
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return toppled, time_out | lost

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
        self.robot.write_joint_state_to_sim_index(position=jp, velocity=torch.zeros_like(jp), env_ids=env_ids)

        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0
        self.goals_reached[env_ids] = 0.0
        self.prev_dist[env_ids] = self._place_goals(env_ids, root_pose[:, :2])
