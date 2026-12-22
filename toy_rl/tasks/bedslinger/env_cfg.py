"""Config for the walking bed-slinger task."""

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

from toy_rl.assets.bedslinger_cfg import BEDSLINGER_CFG

# A wooden desk. Average-combined with the rubber feet (0.45 / 0.40) this gives mu_s ~0.47,
# i.e. ~25 N of grip on a 5.4 kg printer, while the bed can shove with up to 45 N.
DESK_CFG = TerrainImporterCfg(
    prim_path="/World/desk",
    terrain_type="plane",
    collision_group=-1,
    physics_material=sim_utils.RigidBodyMaterialCfg(
        friction_combine_mode="average",
        restitution_combine_mode="average",
        static_friction=0.5,
        dynamic_friction=0.4,
        restitution=0.0,
    ),
    debug_vis=False,
)


@configclass
class BedslingerSceneCfg(InteractiveSceneCfg):
    desk = DESK_CFG
    robot: ArticulationCfg = replace(BEDSLINGER_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    goal_marker = VisualizationMarkersCfg(
        prim_path="/Visuals/goal",
        markers={
            "goal": sim_utils.SphereCfg(
                radius=0.025,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.15, 0.6)),
            ),
        },
    )
    light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.85, 0.85, 0.85))
    )


@configclass
class BedslingerWalkEnvCfg(DirectRLEnvCfg):
    # env: 240 Hz physics, 120 Hz policy (stick-slip needs snappy reversals)
    decimation = 2
    episode_length_s = 30.0
    action_space = 3  # bed_y, gantry_z, head_x position targets in [-1, 1] of travel
    observation_space = 21
    state_space = 0

    sim: SimulationCfg = SimulationCfg(
        dt=1 / 240,
        render_interval=decimation,
        physics=PhysxCfg(bounce_threshold_velocity=0.2, gpu_max_rigid_patch_count=2**20),
    )

    scene: BedslingerSceneCfg = BedslingerSceneCfg(
        num_envs=2048, env_spacing=3.0, replicate_physics=True, clone_in_fabric=True
    )

    joint_names: tuple[str, ...] = ("bed_y", "gantry_z", "head_x")
    # exponential smoothing on targets: 0 = raw (jerky, which is the point), 1 = frozen
    action_smoothing: float = 0.0

    # goals, sampled relative to the printer's current position
    goal_distance_range: tuple[float, float] = (0.08, 0.3)  # [m]
    goal_reached_radius: float = 0.04  # [m]
    max_wander: float = 1.3  # [m] from env origin before we call it lost
    initial_yaw_range: tuple[float, float] = (-3.14159, 3.14159)

    # rewards (continuous terms are per-second, scaled by step_dt)
    rew_progress: float = 40.0  # per m/s of closing speed
    rew_goal_bonus: float = 10.0  # one-off per goal reached
    rew_upright: float = -2.0  # * (1 - up_proj)
    rew_ang_vel: float = -0.02  # * |ang_vel|^2, discourages pirouettes
    rew_action_rate: float = -0.0005
    rew_tipped: float = -10.0

    # termination
    min_up_proj: float = 0.6  # cos(~53 deg)

    # observation scales
    lin_vel_scale: float = 5.0
    ang_vel_scale: float = 0.5
    joint_vel_scale: float = 1.0

    debug_vis: bool = True

    def __post_init__(self):
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(1.2, 1.2, 0.9), lookat=(0.0, 0.0, 0.1))
