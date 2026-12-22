"""Config for the walking-fridge task."""

from __future__ import annotations

import math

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

from toy_rl.assets.fridge_cfg import FRIDGE_CFG

# Kitchen tile. Average-combined with the rubber pads (0.8 / 0.7) -> mu ~0.65.
FLOOR_CFG = TerrainImporterCfg(
    prim_path="/World/floor",
    terrain_type="plane",
    collision_group=-1,
    physics_material=sim_utils.RigidBodyMaterialCfg(
        friction_combine_mode="average",
        restitution_combine_mode="average",
        static_friction=0.5,
        dynamic_friction=0.45,
        restitution=0.0,
    ),
    debug_vis=False,
)


@configclass
class FridgeSceneCfg(InteractiveSceneCfg):
    floor = FLOOR_CFG
    robot: ArticulationCfg = replace(FRIDGE_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    goal_marker = VisualizationMarkersCfg(
        prim_path="/Visuals/goal",
        markers={
            "goal": sim_utils.CylinderCfg(
                radius=0.08,
                height=0.005,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.15, 0.6)),
            ),
        },
    )
    light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=1500.0, color=(0.9, 0.9, 0.88))
    )
    sun = AssetBaseCfg(
        prim_path="/World/Sun",
        spawn=sim_utils.DistantLightCfg(intensity=2500.0, angle=1.0),
        init_state=AssetBaseCfg.InitialStateCfg(rot=(-0.1464466, -0.3535534, -0.3535534, 0.8535534)),
    )


@configclass
class FridgeWalkEnvCfg(DirectRLEnvCfg):
    # env: 240 Hz physics, 60 Hz policy
    decimation = 4
    episode_length_s = 40.0
    action_space = 5  # door, foot fl/fr/rl/rr position targets in [-1, 1] of their range
    observation_space = 27
    state_space = 0

    sim: SimulationCfg = SimulationCfg(
        dt=1 / 240,
        render_interval=decimation,
        physics=PhysxCfg(bounce_threshold_velocity=0.2, gpu_max_rigid_patch_count=2**20),
    )

    scene: FridgeSceneCfg = FridgeSceneCfg(num_envs=2048, env_spacing=5.0, replicate_physics=True, clone_in_fabric=True)

    joint_names: tuple[str, ...] = ("door_hinge", "foot_fl", "foot_fr", "foot_rl", "foot_rr")

    # goals, sampled relative to the fridge's current position
    goal_distance_range: tuple[float, float] = (0.15, 0.6)  # [m]
    goal_reached_radius: float = 0.08  # [m]
    max_wander: float = 2.2  # [m] from env origin before we call it lost
    initial_yaw_range: tuple[float, float] = (-math.pi, math.pi)

    # rewards (continuous terms are per-second, scaled by step_dt)
    rew_progress: float = 40.0  # per m/s of closing speed
    rew_goal_bonus: float = 10.0  # one-off per goal reached
    rew_tilt: float = -40.0  # * max(0, tilt - tilt_free)^2 [rad^2]; small rocking is free
    tilt_free: float = math.radians(6.0)
    rew_ang_vel: float = -0.05  # * |ang_vel|^2
    rew_door_slam: float = -0.5  # * closing speed^2 when the door is within ~10 deg of shut
    rew_action_rate: float = -0.002
    rew_toppled: float = -20.0

    # termination: well before the real tipping point (~23 deg front/back) so it learns respect
    max_tilt: float = math.radians(15.0)

    # observation scales
    lin_vel_scale: float = 5.0
    ang_vel_scale: float = 1.0
    joint_vel_scale: float = 0.5

    debug_vis: bool = True

    def __post_init__(self):
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(3.0, 3.0, 2.0), lookat=(0.0, 0.0, 0.8))
