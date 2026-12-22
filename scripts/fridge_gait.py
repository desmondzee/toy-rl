"""Sanity check for the fridge: a hand-written "rock and swing" gait, plus a look at the visuals.

Rocks onto the left feet, swings the door to throw a yaw kick, sets down, rocks onto the right
feet, swings back. Reports displacement, yaw and tilt.

    python scripts/fridge_gait.py --num_envs 8 --seconds 10 [--video]
"""

import argparse
import math
import sys

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import toy_rl.tasks  # noqa: F401
from isaaclab_rl.entrypoints.common import enable_cameras_for_video
from isaaclab_tasks.utils import resolve_task_config
from isaaclab.utils.math import euler_xyz_from_quat
from toy_rl.video import attach_recorder, setup_chase_cam

TASK = "Toy-Fridge-Walk"
parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--seconds", type=float, default=10.0)
parser.add_argument("--period", type=float, default=1.6, help="full rock cycle [s]")
parser.add_argument("--mode", choices=["rock", "still", "door", "feet"], default="rock")
parser.add_argument("--video", action="store_true")
parser.add_argument("--feet_effort", type=float, default=None)
parser.add_argument("--feet_vel", type=float, default=None)
parser.add_argument("--video_length", type=int, default=None)
add_launcher_args(parser)
args = parser.parse_args()
sys.argv = sys.argv[:1]
enable_cameras_for_video(args)

env_cfg, _ = resolve_task_config(TASK, "")
env_cfg.scene.num_envs = args.num_envs
env_cfg.initial_yaw_range = (0.0, 0.0)
env_cfg.episode_length_s = args.seconds + 5.0
env_cfg.max_wander = 100.0
env_cfg.max_tilt = math.radians(80.0)
if args.feet_effort is not None:
    env_cfg.scene.robot.actuators["feet"].joint_effort_limit = args.feet_effort
if args.feet_vel is not None:
    env_cfg.scene.robot.actuators["feet"].joint_velocity_limit = args.feet_vel
args.device = env_cfg.sim.device
steps = int(args.seconds / (env_cfg.sim.dt * env_cfg.decimation))
if args.video:
    args.video_length = args.video_length or steps
    setup_chase_cam(env_cfg, args, eye=(2.6, 2.2, 1.5), lookat=(0.0, 0.0, 0.8), focal_length=20.0)

with launch_simulation(env_cfg, args):
    if args.video:
        attach_recorder(env_cfg, args, "logs/fridge_gait")
    env = gym.make(TASK, cfg=env_cfg)
    env.reset()
    u = env.unwrapped
    robot = u.robot
    start = robot.data.root_pos_w.torch.clone()
    act = torch.zeros(u.num_envs, 5, device=u.device)
    max_tilt = 0.0
    dd = robot.data
    for nm in ("body_mass", "body_com_pos_b", "body_inertia"):
        if hasattr(dd, nm):
            v = getattr(dd, nm).torch[0]
            print(nm, robot.body_names, [[round(float(y), 3) for y in x.flatten()[:3]] if x.dim() else round(float(x), 2) for x in v])
    # action layout: door, fl, fr, rl, rr.  foot action +1 = retracted, -1 = fully extended (pushes corner up)
    for i in range(steps):
        t = i * u.step_dt
        ph = (t / args.period) % 1.0
        act.zero_()
        act[:, 1:] = 0.0  # all feet half out
        if args.mode == "rock":
            left = ph < 0.5
            lift = -1.0 if (ph % 0.5) < 0.3 else 0.0  # push the near side's feet down to rock onto the far side
            if left:
                act[:, 2] = lift; act[:, 4] = lift  # right feet push -> weight onto left feet
                act[:, 0] = 1.0 if (ph % 0.5) > 0.1 else -1.0  # fling door open while rocked
            else:
                act[:, 1] = lift; act[:, 3] = lift
                act[:, 0] = -1.0 if (ph % 0.5) > 0.1 else 1.0  # slam... gently, it's a test
        elif args.mode == "feet":
            act[:, 1:] = -1.0 if t > 1.0 else 1.0  # all feet fully out after 1 s
        elif args.mode == "door":
            act[:, 0] = 1.0 if ph < 0.5 else -1.0
        with torch.inference_mode():
            env.step(act)
        tilt = torch.rad2deg(torch.acos((-robot.data.projected_gravity_b.torch[:, 2]).clamp(-1, 1)))
        max_tilt = max(max_tilt, tilt.max().item())
        if i % int(1.0 / u.step_dt) == 0:
            d = robot.data.root_pos_w.torch - start
            _, _, yaw = euler_xyz_from_quat(robot.data.root_quat_w.torch)
            print(f"t={t:5.2f}s dx={d[:, 0].mean():+.4f} dy={d[:, 1].mean():+.4f} z={robot.data.root_pos_w.torch[:, 2].mean():.4f} "
                  f"yaw={math.degrees(yaw.mean().item()):+6.1f}deg tilt={tilt.mean():.2f}deg "
                  f"q={[round(x, 3) for x in robot.data.joint_pos.torch[0].tolist()]} "
                  f"tau={[round(x, 1) for x in robot.data.applied_torque.torch[0].tolist()]}")
    d = robot.data.root_pos_w.torch - start
    _, _, yaw = euler_xyz_from_quat(robot.data.root_quat_w.torch)
    print(f"\nFINAL {args.mode} {args.seconds}s: |d|={torch.linalg.norm(d[:, :2], dim=-1).mean() * 100:.1f} cm "
          f"yaw={math.degrees(yaw.abs().mean().item()):.1f}deg  max tilt={max_tilt:.1f}deg  joint order={robot.joint_names}")
    env.close()
