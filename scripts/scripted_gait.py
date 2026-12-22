"""Sanity check: can a hand-written stick-slip gait move the printer at all?

Drives the bed with an asymmetric sawtooth (slow push, violent snap back) and reports how far
the base travelled. If this doesn't move, RL won't either.

    python scripts/scripted_gait.py --num_envs 16 --seconds 10 [--viz kit]
"""

import argparse
import math

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import toy_rl.tasks  # noqa: F401  (registers the task)
from isaaclab_tasks.utils import resolve_task_config

TASK = "Toy-Bedslinger-Walk"

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--seconds", type=float, default=10.0)
parser.add_argument("--period", type=float, default=0.25, help="sawtooth period [s]")
parser.add_argument("--axis", choices=["bed", "head", "both"], default="bed")
add_launcher_args(parser)
args = parser.parse_args()
import sys
sys.argv = sys.argv[:1]  # resolve_task_config runs Hydra, which re-parses argv

env_cfg, _ = resolve_task_config(TASK, "")
env_cfg.scene.num_envs = args.num_envs
env_cfg.initial_yaw_range = (0.0, 0.0)
env_cfg.episode_length_s = args.seconds + 5.0
env_cfg.max_wander = 100.0
args.device = env_cfg.sim.device

with launch_simulation(env_cfg, args):
    env = gym.make(TASK, cfg=env_cfg)
    env.reset()
    u = env.unwrapped
    robot = u.robot
    start = robot.data.root_pos_w.torch.clone()
    steps = int(args.seconds / u.step_dt)
    act = torch.zeros(u.num_envs, 3, device=u.device)
    for i in range(steps):
        phase = (i * u.step_dt / args.period) % 1.0
        # 85% of the period easing forward, 15% snapping back
        saw = -1.0 + 2.0 * phase / 0.85 if phase < 0.85 else 1.0 - 2.0 * (phase - 0.85) / 0.15
        act.zero_()
        if args.axis in ("bed", "both"):
            act[:, 0] = saw
        if args.axis in ("head", "both"):
            act[:, 2] = saw
        act[:, 1] = -1.0 if phase > 0.85 else 0.0  # drop gantry during the snap to unload the feet
        with torch.inference_mode():
            env.step(act)
        if i % int(1.0 / u.step_dt) == 0:
            d = robot.data.root_pos_w.torch - start
            up = -robot.data.projected_gravity_b.torch[:, 2]
            print(
                f"t={i * u.step_dt:5.2f}s  mean dx={d[:, 0].mean():+.4f} dy={d[:, 1].mean():+.4f} "
                f"z={robot.data.root_pos_w.torch[:, 2].mean():.4f}  up={up.mean():.3f}  "
                f"joints={robot.data.joint_pos.torch[0].tolist()}"
            )
    d = robot.data.root_pos_w.torch - start
    print(f"\nFINAL after {args.seconds}s: dx={d[:, 0].mean():+.4f} m  dy={d[:, 1].mean():+.4f} m  "
          f"speed={math.hypot(d[:, 0].mean(), d[:, 1].mean()) / args.seconds * 100:.2f} cm/s")
    env.close()
