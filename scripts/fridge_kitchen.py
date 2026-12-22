"""Showcase: the trained fridge escapes its slot in a real kitchen and wanders around the island.

Loads NVIDIA's replicator kitchen (walls, cabinets, island and floor all have colliders), switches off
the kitchen's own fridge, puts ours in its place, and steers the policy along a route by feeding it
a "carrot" goal ~0.45 m ahead. Films from a fixed corner camera.

    python scripts/fridge_kitchen.py --policy logs/rsl_rl/fridge_walk/<run>/exported/policy.pt --seconds 90
    # then speed it up:  ffmpeg -i <clip> -vf setpts=PTS/4 -r 30 media/fridge_kitchen.mp4
"""

import argparse
import math
import sys
from pathlib import Path

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab.sim as sim_utils
import toy_rl.tasks  # noqa: F401
from isaaclab.assets import AssetBaseCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import quat_from_euler_xyz
from isaaclab_rl.entrypoints.common import enable_cameras_for_video, pre_launch_video_config
from isaaclab_tasks.utils import resolve_task_config
from toy_rl.video import attach_recorder

TASK = "Toy-Fridge-Walk"
KITCHEN = f"{ISAAC_NUCLEUS_DIR}/Environments/replicator_kitchen/kitchen_l_island.usda"
WRAPPER = Path(__file__).resolve().parents[1] / "toy_rl" / "assets" / "kitchen_no_fridge.usda"

# the kitchen's fridge slot (against the west wall, facing +x) and a route around the island
SPAWN_XY, SPAWN_YAW = (-2.45, -1.62), -math.pi / 2  # our fridge's front is +y, so yaw -90 deg faces +x
ROUTE = [(-1.6, -1.6), (-0.2, -1.45), (1.3, -1.35)]  # the full south side of the kitchen

parser = argparse.ArgumentParser()
parser.add_argument("--policy", required=True)
parser.add_argument("--seconds", type=float, default=90.0)
parser.add_argument("--carrot", type=float, default=0.45)
parser.add_argument("--eye", type=float, nargs=3, default=(-2.1, 1.8, 2.35))
parser.add_argument("--lookat", type=float, nargs=3, default=(0.3, -0.8, 0.5))
parser.add_argument("--focal_length", type=float, default=11.0)
parser.add_argument("--no_video", action="store_true")
parser.add_argument("--fixed_cam", action="store_true", help="use --eye/--lookat in world frame instead of the chase cam")
parser.add_argument("--chase_eye", type=float, nargs=3, default=(-1.5, 1.25, 1.55), help="chase-cam offset from the fridge")
add_launcher_args(parser)
args = parser.parse_args()
sys.argv = sys.argv[:1]
args.video = not args.no_video
enable_cameras_for_video(args)

WRAPPER.write_text(
    f"""#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "World" (
    prepend references = @{KITCHEN}@
)
{{
    over "Fridge" (
        active = false
    )
    {{
    }}
}}
"""
)

env_cfg, _ = resolve_task_config(TASK, "")
env_cfg.scene.num_envs = 1
env_cfg.scene.floor = None  # the kitchen floor has its own collider
env_cfg.scene.light = None  # the kitchen brings its own dome + pendant lights
env_cfg.scene.sun = None
# freeze the kitchen's own props (cabinet doors, toaster, fruit...) so only the fridge moves
env_cfg.scene.kitchen = AssetBaseCfg(
    prim_path="/World/Kitchen",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(WRAPPER), rigid_props=[sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True)]
    ),
)
env_cfg.episode_length_s = args.seconds + 10.0
env_cfg.max_wander = 100.0
env_cfg.max_tilt = math.radians(30.0)
env_cfg.goal_reached_radius = 0.0  # we drive the goal ourselves
args.device = env_cfg.sim.device
steps = int(args.seconds / (env_cfg.sim.dt * env_cfg.decimation))

if args.video:
    from isaaclab_visualizers.kit import KitVisualizerCfg

    cam = dict(eye=tuple(args.eye), lookat=tuple(args.lookat))
    if not args.fixed_cam:  # follow the fridge from the island side, world-aligned offset
        cam = dict(origin_type="asset", origin_track_path="robot", eye=tuple(args.chase_eye), lookat=(0.0, 0.0, 0.85))
    env_cfg.sim.visualizer_cfgs = [
        KitVisualizerCfg(headless=True, focal_length=args.focal_length, background_color=None, **cam)
    ]
    args.video_length = steps
    pre_launch_video_config(env_cfg, args)


def carrot(pos_xy: torch.Tensor, seg: int) -> tuple[torch.Tensor, int]:
    """Point ``args.carrot`` metres ahead along the route; advances ``seg`` when close to its end."""
    pts = torch.tensor([SPAWN_XY, *ROUTE], device=pos_xy.device)
    while seg < len(ROUTE) - 1 and torch.linalg.norm(pts[seg + 1] - pos_xy) < 0.35:
        seg += 1
    a, b = pts[seg], pts[seg + 1]
    ab = b - a
    t = ((pos_xy - a) @ ab / (ab @ ab)).clamp(0.0, 1.0)
    proj = a + t * ab
    remaining = torch.linalg.norm(b - proj)
    step = min(args.carrot, remaining.item())
    target = proj + ab / torch.linalg.norm(ab) * step
    if remaining < args.carrot and seg + 1 < len(ROUTE):
        nxt = pts[seg + 2] - b
        target = b + nxt / torch.linalg.norm(nxt) * (args.carrot - remaining)
    return target, seg


with launch_simulation(env_cfg, args):
    if args.video:
        attach_recorder(env_cfg, args, "logs/fridge_kitchen")
    env = gym.make(TASK, cfg=env_cfg)
    u = env.unwrapped
    policy = torch.jit.load(args.policy, map_location=u.device).eval()
    env.reset()
    robot = u.robot

    pose = robot.data.default_root_pose.torch[:1].clone()
    pose[:, 0], pose[:, 1] = SPAWN_XY
    yaw = torch.tensor([SPAWN_YAW], device=u.device)
    pose[:, 3:7] = quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
    ids = torch.tensor([0], device=u.device)
    robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=u.device), env_ids=ids)
    u.goal_w[0, :2] = torch.tensor(ROUTE[0], device=u.device)
    with torch.inference_mode():
        env.step(torch.zeros(1, env_cfg.action_space, device=u.device))

    seg, max_tilt = 0, 0.0
    with torch.inference_mode():  # env buffers become inference tensors once stepped
        for i in range(steps):
            pos = robot.data.root_pos_w.torch[0, :2]
            tgt, seg = carrot(pos, seg)
            u.goal_w[0, :2] = tgt
            u.prev_dist[0] = torch.linalg.norm(tgt - pos)
            obs, _, term, trunc, _ = env.step(policy(u._get_observations()["policy"]))
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, -robot.data.projected_gravity_b.torch[0, 2].item()))))
            max_tilt = max(max_tilt, tilt)
            if i % int(5.0 / u.step_dt) == 0:
                p = robot.data.root_pos_w.torch[0]
                print(f"t={i * u.step_dt:5.1f}s pos=({p[0]:+.2f},{p[1]:+.2f}) seg={seg} tilt={tilt:.1f}deg")
            if bool(term[0]) or bool(trunc[0]):
                print("episode ended (toppled / timeout) at", i * u.step_dt)
                break
            if seg == len(ROUTE) - 1 and torch.linalg.norm(torch.tensor(ROUTE[-1], device=u.device) - pos) < 0.1:
                print("route complete at", i * u.step_dt)
                break
    print(f"max tilt {max_tilt:.1f} deg")
    env.close()
