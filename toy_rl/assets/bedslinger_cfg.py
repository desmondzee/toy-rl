"""Isaac Lab articulation config for the procedurally generated bed-slinger printer."""

from pathlib import Path

from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

USD_PATH = Path(__file__).resolve().parent / "bedslinger.usda"

if not USD_PATH.exists():  # generate on first use so the repo only has to carry the script
    from .make_bedslinger import build

    build(USD_PATH)

# Steppers on a mini bed-slinger are position controlled. We model each axis as a stiff PD
# loop with a force and speed cap. The caps are "overclocked" relative to a stock printer
# (~0.5 m/s, ~10 m/s^2) so that the stick-slip gait is actually reachable.
BEDSLINGER_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(USD_PATH),
        rigid_props=[
            sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
            PhysxRigidBodyCfg(
                max_linear_velocity=20.0,
                max_angular_velocity=2000.0,  # NB: PhysX units are deg/s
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
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.002),
        joint_pos={"bed_y": 0.0, "gantry_z": 0.0, "head_x": 0.0},
    ),
    actuators={
        "bed": ImplicitActuatorCfg(
            joint_names_expr=["bed_y"],
            stiffness=4000.0,
            damping=90.0,
            joint_effort_limit=45.0,
            joint_velocity_limit=1.2,
        ),
        "gantry": ImplicitActuatorCfg(
            joint_names_expr=["gantry_z"],
            stiffness=4000.0,
            damping=90.0,
            joint_effort_limit=60.0,
            joint_velocity_limit=0.6,
        ),
        "toolhead": ImplicitActuatorCfg(
            joint_names_expr=["head_x"],
            stiffness=3000.0,
            damping=60.0,
            joint_effort_limit=30.0,
            joint_velocity_limit=1.2,
        ),
    },
)
