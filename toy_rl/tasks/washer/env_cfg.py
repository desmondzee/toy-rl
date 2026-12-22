"""Config for the walking washing-machine task."""

from __future__ import annotations

from isaaclab_physx.physics import PhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass, replace
from isaaclab.visualizers import VisualizerCfg

from toy_rl.assets.washer_cfg import DRUM_MAX_SPEED, FLOOR_USD_PATH, WASHER_CFG

# Laundry-room floor (vinyl / glazed tile). Average-combined with the rubber feet (0.6 / 0.5) this gives
# mu_s = 0.55 and mu_d = 0.45, so a 79 kg machine needs ~425 N of sideways shove to break loose.
FLOOR_CFG = TerrainImporterCfg(
    prim_path="/World/floor",
    terrain_type="plane",
    collision_group=-1,
    physics_material=sim_utils.RigidBodyMaterialCfg(
        friction_combine_mode="average",
        restitution_combine_mode="average",
        static_friction=0.5,
        dynamic_friction=0.4,
        restitution=0.0,
    ),
    visual_material=None,
    debug_vis=False,
)


@configclass
class WasherSceneCfg(InteractiveSceneCfg):
    floor = FLOOR_CFG
    # visual-only tiles, 1 mm above the collision plane so they win the z-fight
    tiles = AssetBaseCfg(
        prim_path="/World/tiles",
        spawn=sim_utils.UsdFileCfg(usd_path=str(FLOOR_USD_PATH)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.001)),
    )
    robot: ArticulationCfg = replace(WASHER_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    goal_marker = VisualizationMarkersCfg(
        prim_path="/Visuals/goal",
        markers={
            "goal": sim_utils.CylinderCfg(
                radius=0.08,
                height=0.01,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.15, 0.6), roughness=0.4),
            ),
        },
    )
    dome = AssetBaseCfg(
        prim_path="/World/Dome", spawn=sim_utils.DomeLightCfg(intensity=900.0, color=(0.92, 0.94, 1.0))
    )
    sun = AssetBaseCfg(
        prim_path="/World/Sun",
        spawn=sim_utils.DistantLightCfg(intensity=2500.0, color=(1.0, 0.96, 0.9), angle=2.0),
        init_state=AssetBaseCfg.InitialStateCfg(rot=(0.2, 0.35, 0.1, 0.91)),
    )


@configclass
class WasherWalkEnvCfg(DirectRLEnvCfg):
    # 240 Hz physics, 120 Hz policy. A real spin cycle runs at up to ~1400 rpm (147 rad/s), which at 240 Hz
    # would be ~35 deg per physics step (badly aliased contact forcing), and with this 2 kg lump it would
    # be a 7 kN shove that launches a 79 kg machine. The drum is capped at DRUM_MAX_SPEED (~570 rpm):
    # ~14 deg/step, 25 steps per revolution, and an out-of-balance force of ~1.5x the machine's weight.
    # The scripted sweep (scripts/scripted_gait_washer.py) shows it creeps forward from ~33 rad/s,
    # crabs sideways and yaws at ~45 rad/s (spin direction picks the side), and starts bouncing (~1 cm
    # hops) above ~50 rad/s. That's the "unbalanced spin cycle" regime real washers walk in.
    decimation = 2
    episode_length_s = 30.0
    action_space = 1  # turns the drum speed knob: target += speed_knob_rate * action (fraction of the cap)
    observation_space = 17
    state_space = 0

    sim: SimulationCfg = SimulationCfg(
        dt=1 / 240,
        render_interval=decimation,
        physics=PhysxCfg(bounce_threshold_velocity=0.2, gpu_max_rigid_patch_count=2**20),
    )

    scene: WasherSceneCfg = WasherSceneCfg(
        num_envs=2048, env_spacing=5.0, replicate_physics=True, clone_in_fabric=True
    )

    joint_name: str = "drum"
    drum_max_speed: float = DRUM_MAX_SPEED
    speed_knob_rate: float = 0.07  # max change of the speed target per policy step, as a fraction of the cap
    init_spin_prob: float = 0.75  # fraction of episodes that start with the drum already spinning (random speed)

    # goals, sampled relative to the machine's current position
    goal_distance_range: tuple[float, float] = (0.25, 0.7)  # [m]
    goal_reached_radius: float = 0.10  # [m]
    max_wander: float = 2.3  # [m] from env origin before we call it lost
    initial_yaw_range: tuple[float, float] = (-3.14159, 3.14159)

    # rewards (continuous terms are per-second, scaled by step_dt)
    rew_progress: float = 40.0  # per m/s of closing speed
    rew_goal_bonus: float = 10.0  # one-off per goal reached
    rew_upright: float = -2.0  # * (1 - up_proj)
    rew_tilt_rate: float = -0.05  # * |roll/pitch rate|^2 (yaw is how it steers, so it's free)
    rew_hop: float = -50.0  # * ride height above hop_free_height [m]: small bounces are fine, kangaroo isn't
    hop_free_height: float = 0.01
    # * (1 - |drum speed| / idle_speed), clipped at 0. Without it, a deterministic policy can park at the
    # symmetric "spin left or right?" fixed point (knob at 0, drum at rest) and never leave.
    rew_idle: float = -1.0
    idle_speed: float = 15.0  # [rad/s]
    rew_action_rate: float = -0.0005
    rew_tipped: float = -10.0

    # termination
    min_up_proj: float = 0.7  # cos(~45 deg)

    # observation scales
    lin_vel_scale: float = 5.0
    ang_vel_scale: float = 0.5

    debug_vis: bool = True

    def __post_init__(self):
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(2.6, -2.2, 1.6), lookat=(0.0, 0.0, 0.4))
