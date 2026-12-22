"""Isaac Lab articulation config for the walking front-loading washing machine."""

from pathlib import Path

from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

HERE = Path(__file__).resolve().parent
USD_PATH = HERE / "washer.usda"
FLOOR_USD_PATH = HERE / "washer_floor.usda"

if not USD_PATH.exists() or not FLOOR_USD_PATH.exists():  # fetch + generate on first use
    from .make_washer import build, build_floor

    build(USD_PATH)
    build_floor(FLOOR_USD_PATH)

# Drum motor: a direct-drive BLDC with a velocity loop (what real washers run). The policy sets the
# drum speed target. The loop is a damping-only PD (torque = D * speed error) clipped to the motor's torque.
DRUM_MAX_SPEED = 60.0  # [rad/s] ~570 rpm; see WasherWalkEnvCfg for why we stop short of a 1400 rpm spin
DRUM_MAX_TORQUE = 60.0  # [N m] at the drum
DRUM_SPEED_GAIN = 6.0  # [N m s/rad]: saturates at a 10 rad/s speed error

WASHER_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(USD_PATH),
        rigid_props=[
            sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
            PhysxRigidBodyCfg(
                max_linear_velocity=20.0,
                max_angular_velocity=6000.0,  # deg/s (!), ~105 rad/s, comfortably above the drum cap
                max_depenetration_velocity=1.0,
                enable_gyroscopic_forces=True,
            ),
        ],
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=1,
                sleep_threshold=0.0,
                stabilization_threshold=0.0,
            ),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.002), joint_pos={"drum": 0.0}),
    actuators={
        "drum": ImplicitActuatorCfg(
            joint_names_expr=["drum"],
            stiffness=0.0,
            damping=DRUM_SPEED_GAIN,
            joint_effort_limit=DRUM_MAX_TORQUE,
            joint_velocity_limit=DRUM_MAX_SPEED,
        ),
    },
)
