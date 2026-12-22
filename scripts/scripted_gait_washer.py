"""Sanity check: does an unbalanced drum make the washing machine wander at all, and how wildly?

Every env runs a different hand-written drum program, so one run is a whole sweep:

    --mode spin    constant drum speed, from -1 to +1 of the cap across the envs
    --mode phase   pulsed speed: base speed, plus a boost while the laundry is in a chosen quarter of
                   the drum. The quarter (phase) varies across envs. If the walking direction follows the
                   phase, the policy has a steering wheel.

    python scripts/scripted_gait_washer.py --mode spin --num_envs 16 --seconds 10
    python scripts/scripted_gait_washer.py --mode phase --num_envs 16 --seconds 10 --base 0.6 --boost 0.4
"""

import argparse
import math
import sys

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import toy_rl.tasks  # noqa: F401  (registers the task)
from isaaclab_tasks.utils import resolve_task_config

TASK = "Toy-Washer-Walk"

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--seconds", type=float, default=10.0)
parser.add_argument("--mode", choices=["spin", "phase"], default="spin")
parser.add_argument("--min_speed", type=float, default=-1.0, help="spin: lowest speed fraction")
parser.add_argument("--max_speed", type=float, default=1.0, help="spin: highest speed fraction")
parser.add_argument("--base", type=float, default=0.6, help="phase: base speed fraction")
parser.add_argument("--boost", type=float, default=0.4, help="phase: extra speed fraction inside the window")
parser.add_argument("--cap", type=float, default=None, help="override the drum speed cap [rad/s]")
parser.add_argument("--video", action="store_true")
parser.add_argument("--video_env", type=int, default=0)
add_launcher_args(parser)
args = parser.parse_args()
sys.argv = sys.argv[:1]  # resolve_task_config runs Hydra, which re-parses argv

env_cfg, _ = resolve_task_config(TASK, "")
env_cfg.scene.num_envs = args.num_envs
env_cfg.initial_yaw_range = (0.0, 0.0)
env_cfg.episode_length_s = args.seconds + 5.0
env_cfg.max_wander = 100.0
env_cfg.min_up_proj = -2.0  # never terminate, we want to see it fall over
env_cfg.scene.env_spacing = 8.0
args.device = env_cfg.sim.device
if args.cap is not None:
    env_cfg.drum_max_speed = args.cap
    env_cfg.scene.robot.actuators["drum"].joint_velocity_limit = args.cap
if args.video:
    from isaaclab_rl.entrypoints.common import apply_video_recording, enable_cameras_for_video
    from isaaclab_visualizers.kit import KitVisualizerCfg

    enable_cameras_for_video(args)
    env_cfg.sim.visualizer_cfgs = [KitVisualizerCfg(headless=True, eye=(2.5, -1.5, 1.4), lookat=(0, 0, 0.45))]
    args.video_length = int(args.seconds / (env_cfg.sim.dt * env_cfg.decimation))

with launch_simulation(env_cfg, args):
    if args.video:
        apply_video_recording(env_cfg, "logs/washer_scripted", args, subdir="")
    env = gym.make(TASK, cfg=env_cfg)
    env.reset()
    u = env.unwrapped
    robot = u.robot
    n = u.num_envs
    dev = u.device
    jid = u._joint_ids
    # undo the random reset of the laundry position and goals so every env starts identically
    jp = robot.data.joint_pos.torch.clone()
    jp[:] = 0.0
    robot.write_joint_state_to_sim_index(position=jp, velocity=torch.zeros_like(jp))
    u.speed_cmd.zero_()

    start = robot.data.root_pos_w.torch.clone()
    steps = int(args.seconds / u.step_dt)
    if args.mode == "spin":
        speed = torch.linspace(args.min_speed, args.max_speed, n, device=dev)
    else:
        phase = torch.linspace(0, 2 * math.pi, n + 1, device=dev)[:-1]
    max_z = torch.zeros(n, device=dev)
    air = torch.zeros(n, device=dev)
    yaw0 = None
    yaw_prev = None
    yaw_acc = torch.zeros(n, device=dev)
    min_up = torch.ones(n, device=dev)
    for i in range(steps):
        q = robot.data.joint_pos.torch[:, jid[0]]
        if args.mode == "spin":
            act = speed.clone()
        else:
            # boost while the laundry (at angle q from straight down) is within +/-45 deg of `phase`
            in_window = torch.cos(q - phase) > math.cos(math.pi / 4)
            act = args.base + args.boost * in_window.float()
        # bypass the policy's speed knob and set the drum speed target directly
        with torch.inference_mode():
            u.speed_cmd[:, 0] = act.clamp(-1, 1)
            env.step(torch.zeros(n, 1, device=dev))
        if args.video:
            p = robot.data.root_pos_w.torch[args.video_env].tolist()
            u.sim.visualizers[0].set_camera_view((p[0] + 2.1, p[1] - 0.7, 1.05), (p[0], p[1], 0.42))
        pos = robot.data.root_pos_w.torch
        quat = robot.data.root_quat_w.torch  # x y z w
        yaw = torch.atan2(2 * (quat[:, 3] * quat[:, 2] + quat[:, 0] * quat[:, 1]),
                          1 - 2 * (quat[:, 1] ** 2 + quat[:, 2] ** 2))
        if yaw_prev is not None:
            yaw_acc += torch.remainder(yaw - yaw_prev + math.pi, 2 * math.pi) - math.pi
        yaw_prev = yaw
        max_z = torch.maximum(max_z, pos[:, 2])
        air += (pos[:, 2] > 0.002).float()
        min_up = torch.minimum(min_up, -robot.data.projected_gravity_b.torch[:, 2])
        if i % int(2.0 / u.step_dt) == 0:
            d = pos - start
            print(f"t={i * u.step_dt:5.2f}s  |d| mean={torch.linalg.norm(d[:, :2], dim=-1).mean():.3f} m  "
                  f"drum[0]={robot.data.joint_vel.torch[0, jid[0]]:.1f} rad/s  z max={max_z.max():.3f}")

    d = robot.data.root_pos_w.torch - start
    print(f"\n===== {args.mode} sweep, {args.seconds}s =====")
    print(" env  command   dx[m]   dy[m]  |d|[cm/s]  yaw[deg]  max z[cm]  airborne%  min up")
    for e in range(n):
        lab = f"{speed[e]:+.2f}" if args.mode == "spin" else f"ph{math.degrees(phase[e]):5.0f}"
        print(f"{e:4d}  {lab:>7s}  {d[e, 0]:+.3f}  {d[e, 1]:+.3f}  {100 * torch.linalg.norm(d[e, :2]) / args.seconds:8.2f}"
              f"  {math.degrees(yaw_acc[e]):+8.1f}  {100 * max_z[e]:8.2f}  {100 * air[e] / steps:8.1f}  {min_up[e]:.3f}")
    env.close()
