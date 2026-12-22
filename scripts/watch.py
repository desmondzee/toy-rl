"""Run an exported policy, follow one printer with the camera, and report how it is moving.

    python scripts/watch.py --policy logs/rsl_rl/bedslinger_walk/<run>/exported/policy.pt --seconds 20 --video

Hop/slide stats answer "is it really stick-slip walking, or is it cheating by hopping?".
"""

import argparse
import os
import sys

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import toy_rl.tasks  # noqa: F401
from isaaclab_rl.entrypoints.common import apply_video_recording, enable_cameras_for_video, pre_launch_video_config
from isaaclab_tasks.utils import resolve_task_config

parser = argparse.ArgumentParser()
parser.add_argument("--policy", required=True)
parser.add_argument("--task", default="Toy-Bedslinger-Walk")
parser.add_argument("--num_envs", type=int, default=64, help="stats are over all envs; camera follows env 0")
parser.add_argument("--seconds", type=float, default=20.0)
parser.add_argument("--video", action="store_true")
parser.add_argument("--video_length", type=int, default=None)
parser.add_argument("--cam_offset", type=float, nargs=3, default=(0.55, -0.55, 0.35))
add_launcher_args(parser)
args = parser.parse_args()
sys.argv = sys.argv[:1]  # resolve_task_config runs Hydra, which re-parses argv
enable_cameras_for_video(args)

env_cfg, _ = resolve_task_config(args.task, "")
env_cfg.scene.num_envs = args.num_envs
env_cfg.seed = 0
args.device = env_cfg.sim.device
steps = int(args.seconds / (env_cfg.sim.dt * env_cfg.decimation))
if args.video:
    from isaaclab_visualizers.kit import KitVisualizerCfg

    # chase cam that tracks env 0's printer (eye/lookat are offsets from its root)
    env_cfg.sim.visualizer_cfgs = [
        KitVisualizerCfg(
            headless=True,
            origin_type="asset",
            origin_track_path="robot",
            origin_env_index=0,
            eye=tuple(args.cam_offset),
            lookat=(0.0, 0.0, 0.12),
            focal_length=18.0,
        )
    ]
    args.video_length = args.video_length or steps
    pre_launch_video_config(env_cfg, args)

with launch_simulation(env_cfg, args):
    if args.video:
        out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(args.policy))), "videos", "watch")
        apply_video_recording(env_cfg, out, args, subdir="")
    env = gym.make(args.task, cfg=env_cfg)
    u = env.unwrapped
    policy = torch.jit.load(args.policy, map_location=u.device).eval()
    obs, _ = env.reset()
    robot = u.robot

    airborne = slide = 0.0
    max_z = 0.0
    dist_travelled = torch.zeros(u.num_envs, device=u.device)
    prev = robot.data.root_pos_w.torch.clone()
    # "airborne" = lowest body point lifted >3 mm above where it rested at the start (works for any robot)
    ground0 = robot.data.body_pos_w.torch[..., 2].min(dim=1).values.clone()
    prev_goals = u.goals_reached.clone()
    goals = 0.0
    toppled = 0.0
    for i in range(steps):
        with torch.inference_mode():
            obs, _, term, trunc, _ = env.step(policy(obs["policy"]))
        pos = robot.data.root_pos_w.torch
        z = pos[:, 2]
        moved = torch.linalg.norm((pos - prev)[:, :2], dim=-1)
        done = term | trunc
        toppled += term.float().sum().item()
        dist_travelled += torch.where(done, 0.0, moved)
        prev = pos.clone()
        lowest = robot.data.body_pos_w.torch[..., 2].min(dim=1).values
        airborne += (lowest - ground0 > 0.003).float().mean().item()
        goals += (u.goals_reached - prev_goals).clamp(min=0).sum().item()
        prev_goals = u.goals_reached.clone()
        slide += (moved / u.step_dt > 0.01).float().mean().item()
        max_z = max(max_z, (lowest - ground0).max().item())

    print("\n===== watch summary =====")
    print(f"envs={u.num_envs}  seconds={args.seconds}")
    print(f"time airborne (lowest point > 3 mm up): {100 * airborne / steps:.1f}%   max lift: {100 * max_z:.1f} cm")
    print(f"time sliding (> 1 cm/s):       {100 * slide / steps:.1f}%")
    print(f"mean path speed: {100 * dist_travelled.mean().item() / args.seconds:.2f} cm/s")
    print(f"goals reached: {goals:.0f}  -> {goals / u.num_envs / args.seconds * 60:.1f} per robot-minute")
    print(f"early terminations (toppled/fell): {toppled:.0f}  -> {toppled / u.num_envs / args.seconds * 60:.2f} per robot-minute")
    env.close()
