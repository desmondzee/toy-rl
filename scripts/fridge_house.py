"""Showcase: the trained fridge stomps around a sprung house. Shingles slide off the roof, food falls out.

The house, its roof shingles and the groceries are all simulated (see toy_rl/assets/make_house.py). The
fridge runs the normal Toy-Fridge-Walk policy, steered with a moving "carrot" goal.

Each run films one view through the Kit viewport (Isaac Lab's RTX camera sensors don't draw the fridge
articulation, the viewport does). The simulation is deterministic, so ``--views`` re-runs it once per
view and stitches the clips side by side:

    wide     cut-away view of the whole house (front wall removed)
    fridge   chase cam on the fridge: the door, the shelves and whatever falls out
    roof     the front roof slope and the lawn the shingles land on

    python scripts/fridge_house.py --policy logs/rsl_rl/fridge_walk/<run>/exported/policy.pt --views wide,fridge,roof
    python scripts/fridge_house.py --policy ... --view wide --seconds 5   # a single view
    python scripts/fridge_house.py --policy ... --idle 20 --view none     # fridge switched off: does the roof hold?
"""

import argparse
import math
import subprocess
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--policy", required=True)
parser.add_argument("--seconds", type=float, default=40.0)
parser.add_argument("--idle", type=float, default=0.0, help="just hold the fridge still for this many seconds")
parser.add_argument("--view", default="wide", choices=["wide", "fridge", "roof", "none"])
parser.add_argument("--views", default=None, help="comma list: run once per view, then stitch them")
parser.add_argument("--speed", type=float, default=2.0, help="playback speed-up of the stitched video")
parser.add_argument("--out", default="logs/fridge_house")
parser.add_argument("--no_food", action="store_true", help="empty fridge")
parser.add_argument("--warmup", type=float, default=20.0, help="seconds of rendering before the run (texture streaming)")
args, launcher_argv = parser.parse_known_args()

SETTLE_STEPS = 60  # 1 s at 60 Hz: food lands on the shelves, the house takes the load
out_dir = Path(args.out)


def ffmpeg_exe() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def clip(view: str) -> Path:
    return out_dir / view / "videos" / "clip_0000.mp4"


if args.views:  # driver: one simulation per view, then stitch
    views = args.views.split(",")
    base, skip = [], False
    for a in sys.argv[1:]:  # forward everything except --views
        if skip or a.startswith("--views"):
            skip = a == "--views"
            continue
        base.append(a)
    for v in views:
        print(f"=== filming view '{v}' ===", flush=True)
        subprocess.run([sys.executable, __file__, *base, "--view", v], check=True)
    ff, s = ffmpeg_exe(), args.speed
    trim = f"trim=start={SETTLE_STEPS / 60:.3f},setpts=PTS-STARTPTS"
    if len(views) == 3:  # big main view + two stacked side views -> 1920x720
        graph = (
            f"[0:v]{trim},scale=1280:720[a];[1:v]{trim},scale=640:360[b];[2:v]{trim},scale=640:360[c];"
            f"[b][c]vstack=inputs=2[r];[a][r]hstack=inputs=2,setpts=PTS/{s}[v]"
        )
    else:
        graph = "".join(f"[{i}:v]{trim},scale=960:540[v{i}];" for i in range(len(views)))
        graph += "".join(f"[v{i}]" for i in range(len(views))) + f"hstack=inputs={len(views)},setpts=PTS/{s}[v]"
    final = out_dir / "fridge_house.mp4"
    cmd = [ff, "-y", "-loglevel", "error"]
    for v in views:
        cmd += ["-i", str(clip(v))]
    cmd += ["-filter_complex", graph, "-map", "[v]", "-r", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "19", "-movflags", "+faststart", str(final)]
    subprocess.run(cmd, check=True)
    print("video:", final)
    sys.exit(0)

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

launcher = argparse.ArgumentParser()
add_launcher_args(launcher)
largs = launcher.parse_args(launcher_argv)
for k, v in vars(largs).items():
    setattr(args, k, v)
sys.argv = sys.argv[:1]  # resolve_task_config runs Hydra, which re-parses argv
args.video = args.view != "none"

import isaaclab.sim as sim_utils  # noqa: E402
import toy_rl.tasks  # noqa: E402,F401
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.utils import replace  # noqa: E402
from isaaclab.utils.math import quat_apply_inverse, quat_from_euler_xyz  # noqa: E402
from isaaclab_rl.entrypoints.common import enable_cameras_for_video, pre_launch_video_config  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402
from toy_rl.assets import house_cfg as H  # noqa: E402
from toy_rl.assets.fridge_cfg import hollow_fridge_cfg  # noqa: E402
from toy_rl.route import Carrot  # noqa: E402
from toy_rl.video import attach_recorder  # noqa: E402

enable_cameras_for_video(args)

TASK = "Toy-Fridge-Walk"
SX, SY, SYAW = H.FRIDGE_SPAWN
ROUTE = [(0.0, -1.05), (1.8, -1.05)]  # across the living room, away from whatever it spills
SKY = f"{H.BUCKET}/Assets/Skies/2022_1/Skies/Clear/noon_grass.hdr"
VIEWS = {  # Kit viewport: eye/lookat in world frame, or relative to the fridge for the chase cam
    "wide": dict(eye=(2.0, -12.5, 4.2), lookat=(0.0, 0.0, 2.0)),
    "roof": dict(eye=(-6.8, -8.0, 1.9), lookat=(-0.4, -1.4, 3.2)),
    "fridge": dict(origin_type="asset", origin_track_path="robot", eye=(1.2, -3.4, 1.9), lookat=(0.0, 0.0, 0.95)),
}

# build the house in a separate process (pip's pxr must not be loaded before Kit's)
subprocess.run(
    [sys.executable, "-m", "toy_rl.assets.make_house", *(["--no_food"] if args.no_food else [])],
    check=True,
    stderr=subprocess.DEVNULL,
)

env_cfg, _ = resolve_task_config(TASK, "")
env_cfg.scene.num_envs = 1
robot = hollow_fridge_cfg()
robot = replace(
    robot,
    prim_path="{ENV_REGEX_NS}/Robot",
    init_state=replace(
        robot.init_state, pos=(SX, SY, H.FLOOR_TOP + 0.021), rot=(0.0, 0.0, math.sin(SYAW / 2), math.cos(SYAW / 2))
    ),
)
env_cfg.scene.robot = robot
env_cfg.scene.house = AssetBaseCfg(prim_path="/World/House", spawn=sim_utils.UsdFileCfg(usd_path=str(H.OUT_DEFAULT)))
env_cfg.scene.light = AssetBaseCfg(prim_path="/World/Sky", spawn=sim_utils.DomeLightCfg(intensity=900.0, texture_file=SKY))
env_cfg.scene.sun = AssetBaseCfg(
    prim_path="/World/Sun",
    spawn=sim_utils.DistantLightCfg(intensity=3000.0, angle=0.6, color=(1.0, 0.95, 0.88)),
    init_state=AssetBaseCfg.InitialStateCfg(rot=(0.25, -0.35, -0.2, 0.88)),
)
env_cfg.debug_vis = False
env_cfg.initial_yaw_range = (SYAW, SYAW)
env_cfg.episode_length_s = args.seconds + args.idle + 30.0
env_cfg.max_wander = 100.0
env_cfg.max_tilt = math.radians(30.0)
env_cfg.goal_reached_radius = 0.0  # we drive the goal ourselves
args.device = env_cfg.sim.device
steps = int((args.idle or args.seconds) / (env_cfg.sim.dt * env_cfg.decimation))

if args.video:
    from isaaclab_visualizers.kit import KitVisualizerCfg

    env_cfg.sim.visualizer_cfgs = [KitVisualizerCfg(headless=True, background_color=None, **VIEWS[args.view])]
    args.video_length = SETTLE_STEPS + steps
    pre_launch_video_config(env_cfg, args)

with launch_simulation(env_cfg, args):
    if args.video:
        attach_recorder(env_cfg, args, str(out_dir / args.view))
    env = gym.make(TASK, cfg=env_cfg)
    u = env.unwrapped
    policy = torch.jit.load(args.policy, map_location=u.device).eval()
    if args.video:
        t0 = time.time()
        while time.time() - t0 < args.warmup:  # stream NVIDIA textures in before the clip starts
            u.sim.render()
    env.reset()
    fridge = u.robot
    dev = u.device

    # put the fridge exactly where the groceries were packed
    pose = fridge.data.default_root_pose.torch[:1].clone()
    pose[:, 0], pose[:, 1], pose[:, 2] = SX, SY, H.FLOOR_TOP + 0.021
    yaw = torch.tensor([SYAW], device=dev)
    pose[:, 3:7] = quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
    ids = torch.tensor([0], device=dev)
    fridge.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    fridge.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=dev), env_ids=ids)

    import warp as wp

    view = u.sim.physics_sim_view
    shell_v = view.create_rigid_body_view("/World/House/shell")
    shingle_v = view.create_rigid_body_view("/World/House/shingles/s_*")
    food_v = view.create_rigid_body_view("/World/House/food/*") if not args.no_food else None

    def poses(v):
        return wp.to_torch(v.get_transforms()).clone()

    def tilt_deg(up_z: float) -> float:
        return math.degrees(math.acos(max(-1.0, min(1.0, up_z))))

    hold = torch.tensor([[-1.0, 1.0, 1.0, 1.0, 1.0]], device=dev)  # door shut, feet retracted (the trained start pose)
    with torch.inference_mode():
        for _ in range(SETTLE_STEPS):
            env.step(hold)

    shingles0 = poses(shingle_v)
    shell0 = poses(shell_v)[0]
    carrot = Carrot((SX, SY), ROUTE)
    max_sway = max_tilt_house = max_tilt = 0.0
    # Stall recovery: with lots of groceries aboard the policy can park in a lean with the door flung open and
    # stop moving (rare with the current dozen items). If it hasn't moved 3 cm in 1.5 s, put it back in its start pose (door shut, feet in) for
    # 0.4 s and let the policy try again.
    stall_win, stall_reset = int(1.5 / u.step_dt), int(0.4 / u.step_dt)
    anchor, anchor_i, reset_until, n_resets = None, 0, -1, 0
    with torch.inference_mode():
        for i in range(steps):
            pos = fridge.data.root_pos_w.torch[0, :2]
            if anchor is None or torch.linalg.norm(pos - anchor) > 0.03:
                anchor, anchor_i = pos.clone(), i
            elif not args.idle and i - anchor_i > stall_win and i > reset_until:
                reset_until, anchor_i, n_resets = i + stall_reset, i + stall_reset, n_resets + 1
            if args.idle or i < reset_until:
                act = hold
            else:
                tgt = carrot(pos)
                u.goal_w[0, :2] = tgt
                u.goal_w[0, 2] = H.FLOOR_TOP
                u.prev_dist[0] = torch.linalg.norm(tgt - pos)
                act = policy(u._get_observations()["policy"])
            _, _, term, trunc, _ = env.step(act)

            shell = poses(shell_v)[0]
            max_sway = max(max_sway, torch.linalg.norm(shell[:3] - shell0[:3]).item())
            up = quat_apply_inverse(shell[None, 3:7], torch.tensor([[0.0, 0.0, 1.0]], device=dev))  # xyzw quats
            max_tilt_house = max(max_tilt_house, tilt_deg(up[0, 2].item()))
            tilt = tilt_deg(-fridge.data.projected_gravity_b.torch[0, 2].item())
            max_tilt = max(max_tilt, tilt)
            if i % int(2.5 / u.step_dt) == 0 or i == steps - 1:
                sh = poses(shingle_v)
                fd = poses(food_v) if food_v is not None else torch.zeros(0, 7, device=dev)
                fallen = int((sh[:, 2] < H.WALL_TOP - 0.4).sum())
                slid = int((torch.linalg.norm(sh[:, :3] - shingles0[:, :3], dim=-1) > 0.05).sum())
                spilled = int((fd[:, 2] < H.FLOOR_TOP + 0.25).sum())
                p = fridge.data.root_pos_w.torch[0]
                print(
                    f"t={i * u.step_dt:5.1f}s fridge=({p[0]:+.2f},{p[1]:+.2f}) tilt={tilt:4.1f} max={max_tilt:4.1f}deg | "
                    f"house sway_max={100 * max_sway:.1f}cm tilt_max={max_tilt_house:.2f}deg | "
                    f"shingles moved={slid} fallen={fallen}/{len(sh)} | food on floor={spilled}/{len(fd)}",
                    flush=True,
                )
            if bool(term[0]) or bool(trunc[0]):
                print(f"episode ended at {i * u.step_dt:.1f}s (toppled)")
                break
            if not args.idle and carrot.finished(pos):
                print(f"route complete at {i * u.step_dt:.1f}s")
                break
        print(f"stall recoveries: {n_resets}")
        # keep rolling (fridge parked) so the recorder gets its full length even if the route ends early
        for _ in range(steps - 1 - i):
            env.step(hold)
    env.close()
