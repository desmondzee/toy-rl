"""Isaac Lab articulation config for the walking fridge (photoreal NVIDIA ArchVis visuals)."""

from pathlib import Path

from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.utils import replace

USD_PATH = Path(__file__).resolve().parent / "fridge.usda"
HOLLOW_USD_PATH = Path(__file__).resolve().parent / "fridge_hollow.usda"

if not USD_PATH.exists():  # fetches the NVIDIA asset + builds the articulation on first use
    from .make_fridge import build

    build(USD_PATH)

FOOT_JOINTS = ["foot_fl", "foot_fr", "foot_rl", "foot_rr"]

FRIDGE_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(USD_PATH),
        rigid_props=[
            sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
            PhysxRigidBodyCfg(
                max_linear_velocity=10.0,
                max_angular_velocity=1000.0,  # NB: PhysX units are deg/s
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
        pos=(0.0, 0.0, 0.021),
        joint_pos={"door_hinge": 0.0, "foot_.*": 0.0},
    ),
    actuators={
        # a door-closer-style motor in the hinge
        "door": ImplicitActuatorCfg(
            joint_names_expr=["door_hinge"],
            stiffness=400.0,
            damping=40.0,
            joint_effort_limit=150.0,
            joint_velocity_limit=3.0,
        ),
        # linear actuators in the levelling feet: strong enough to lift a corner of a loaded fridge
        "feet": ImplicitActuatorCfg(
            joint_names_expr=["foot_.*"],
            stiffness=2.0e5,
            damping=3.0e3,
            joint_effort_limit=1200.0,
            # NB: a tight PhysX velocity clamp (0.2 m/s) locks up a loaded prismatic joint entirely;
            # keep it loose and let the force cap set the pace.
            joint_velocity_limit=0.5,
        ),
    },
)


def hollow_fridge_cfg() -> ArticulationCfg:
    """Same fridge, but with an open cavity and glass shelves so it can carry food (showcase scripts)."""
    if not HOLLOW_USD_PATH.exists():  # separate process: importing pip pxr before Kit starts breaks Kit's USD
        import subprocess
        import sys

        subprocess.run([sys.executable, "-m", "toy_rl.assets.make_fridge", "--hollow"], check=True)
    return replace(FRIDGE_CFG, spawn=replace(FRIDGE_CFG.spawn, usd_path=str(HOLLOW_USD_PATH)))
