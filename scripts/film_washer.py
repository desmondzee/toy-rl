"""Film a trained washer policy with a smooth chase cam that stays on the machine's door side.

watch.py's chase cam uses a fixed world-frame offset, so a washer that yaws ends up showing its back panel.
This one orbits with the machine's heading, low-pass filtered so the shot doesn't jitter with the
vibration, and keeps the porthole (and the laundry inside) in view.

    python scripts/film_washer.py --policy logs/rsl_rl/washer_walk/<run>/exported/policy.pt \
        --seconds 12 --out media/washer_walk.mp4
"""

import argparse
import glob
import math
import os
import shutil
import subprocess
import sys

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import toy_rl.tasks  # noqa: F401
from isaaclab_rl.entrypoints.common import apply_video_recording, enable_cameras_for_video
from isaaclab_tasks.utils import resolve_task_config

TASK = "Toy-Washer-Walk"

parser = argparse.ArgumentParser()
parser.add_argument("--policy", required=True)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--env", type=int, default=0, help="which env to film")
parser.add_argument("--seconds", type=float, default=12.0)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", default="media/washer_walk.mp4")
parser.add_argument("--dist", type=float, default=2.4, help="camera distance [m]")
parser.add_argument("--azimuth", type=float, default=-35.0, help="deg from the door axis (negative = right side)")
parser.add_argument("--height", type=float, default=1.15)
parser.add_argument("--smooth", type=float, default=0.6, help="camera time constant [s]")
parser.add_argument("--focal_length", type=float, default=22.0)
add_launcher_args(parser)
args = parser.parse_args()
sys.argv = sys.argv[:1]  # resolve_task_config runs Hydra, which re-parses argv
args.video = True
enable_cameras_for_video(args)

env_cfg, _ = resolve_task_config(TASK, "")
env_cfg.scene.num_envs = args.num_envs
env_cfg.seed = args.seed
args.device = env_cfg.sim.device
steps = int(args.seconds / (env_cfg.sim.dt * env_cfg.decimation))
args.video_length = steps

from isaaclab_visualizers.kit import KitVisualizerCfg  # noqa: E402

# asset-tracking camera: eye/lookat are offsets from the filmed machine's root, and we re-aim the eye offset
# every step (calling set_camera_view directly gets overridden by the visualizer)
env_cfg.sim.visualizer_cfgs = [
    KitVisualizerCfg(
        headless=True,
        origin_type="asset",
        origin_track_path="robot",
        origin_env_index=args.env,
        eye=(args.dist, 0.0, args.height),
        lookat=(0.0, 0.0, 0.42),
        focal_length=args.focal_length,
    )
]
tmp_dir = os.path.join("logs", "washer_film")
shutil.rmtree(tmp_dir, ignore_errors=True)

with launch_simulation(env_cfg, args):
    apply_video_recording(env_cfg, tmp_dir, args, subdir="")
    env = gym.make(TASK, cfg=env_cfg)
    u = env.unwrapped
    policy = torch.jit.load(args.policy, map_location=u.device).eval()
    obs, _ = env.reset()
    robot = u.robot
    viz = u.sim.visualizers[0]
    k = args.env
    a = 1.0 - math.exp(-u.step_dt / args.smooth)
    cam_yaw = None
    for i in range(steps):
        with torch.inference_mode():
            obs, *_ = env.step(policy(obs["policy"]))
        p = robot.data.root_pos_w.torch[k].tolist()
        q = robot.data.root_quat_w.torch[k].tolist()  # x y z w
        yaw = math.atan2(2 * (q[3] * q[2] + q[0] * q[1]), 1 - 2 * (q[1] ** 2 + q[2] ** 2))
        want = yaw + math.radians(args.azimuth)
        if cam_yaw is None:
            cam_yaw = want
        cam_yaw += a * (math.remainder(want - cam_yaw, 2 * math.pi))
        # root z is the ride height (~0), so the offsets are effectively heights above the floor
        viz.cfg.eye = (args.dist * math.cos(cam_yaw), args.dist * math.sin(cam_yaw), args.height)
    print(f"goals reached by env {k}: {u.goals_reached[k].item():.0f}; all envs: {u.goals_reached.sum().item():.0f}")
    env.close()  # finalises the clip
    # (do this inside the `with`: Kit's shutdown on exit ends the process)
    clips = sorted(glob.glob(os.path.join(tmp_dir, "videos", "*.mp4")))
    if clips:
        import imageio_ffmpeg

        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        # trim the first dark frames while the renderer warms up
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-ss", "0.1", "-i", clips[-1],
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", args.out],
                       check=True)
        print("wrote", args.out, flush=True)
    else:
        print("no clip recorded under", tmp_dir, flush=True)
