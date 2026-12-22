"""Procedurally build a tiny bed-slinger 3D printer as a USD articulation.

Loosely modelled on a ~180 mm "mini" bed-slinger (cantilevered single-column
gantry, Y-moving bed). It has NO legs: its only actuators are the printer axes

    bed_y     prismatic  base -> bed        (bed slings front/back)
    gantry_z  prismatic  base -> gantry     (arm rides up/down the column)
    head_x    prismatic  gantry -> toolhead (toolhead slides along the arm)

The base is a free-floating rigid body resting on four rubber feet, so the
only way to move across the desk is to fling those masses around and exploit
stick-slip friction -- the same reason real bed-slingers creep across tables.

Run:  python -m toy_rl.assets.make_bedslinger  (writes assets/bedslinger.usda)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

OUT_DEFAULT = Path(__file__).resolve().parent / "bedslinger.usda"

# ---- dimensions (metres) & masses (kg); total ~5.4 kg like a real mini ----
FOOT_R = 0.012
FOOT_XY = (0.15, 0.12)
BASE_SIZE = (0.34, 0.28, 0.05)
BASE_TOP = 2 * FOOT_R + BASE_SIZE[2]  # 0.074
COLUMN_X = -0.155
COLUMN_SIZE = (0.06, 0.08, 0.36)

BED_SIZE = (0.19, 0.19, 0.012)
BED_Z = BASE_TOP + 0.03
BED_TRAVEL = 0.08  # +/- along Y

GANTRY_REST_Z = 0.27
GANTRY_TRAVEL = (-0.06, 0.10)
ARM_SIZE = (0.30, 0.05, 0.04)

HEAD_REST_X = 0.02
HEAD_TRAVEL = 0.09  # +/- along X
HEAD_SIZE = (0.055, 0.065, 0.08)

MASS = {"base": 3.6, "bed": 0.75, "gantry": 0.6, "toolhead": 0.4}

COLORS = {
    "base": (0.12, 0.12, 0.13),
    "column": (0.85, 0.85, 0.82),
    "bed": (0.55, 0.62, 0.25),  # textured PEI-ish
    "gantry": (0.85, 0.85, 0.82),
    "toolhead": (0.95, 0.45, 0.10),
    "spool": (0.10, 0.65, 0.85),
    "foot": (0.05, 0.05, 0.05),
}


def _material(stage: Usd.Stage, path: str, static_f: float, dynamic_f: float, restitution: float = 0.0):
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(static_f)
    api.CreateDynamicFrictionAttr(dynamic_f)
    api.CreateRestitutionAttr(restitution)
    return mat


def _bind_physics_material(prim: Usd.Prim, mat: UsdShade.Material):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")


def _box(stage, path, size, pos, color, collide=True):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(cube)
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    xf.AddScaleOp().Set(Gf.Vec3f(*size))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if collide:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube.GetPrim()


def _sphere(stage, path, radius, pos, color, collide=True):
    s = UsdGeom.Sphere.Define(stage, path)
    s.CreateRadiusAttr(radius)
    UsdGeom.Xformable(s).AddTranslateOp().Set(Gf.Vec3d(*pos))
    s.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if collide:
        UsdPhysics.CollisionAPI.Apply(s.GetPrim())
    return s.GetPrim()


def _cylinder(stage, path, radius, height, pos, axis, color, collide=False):
    c = UsdGeom.Cylinder.Define(stage, path)
    c.CreateRadiusAttr(radius)
    c.CreateHeightAttr(height)
    c.CreateAxisAttr(axis)
    UsdGeom.Xformable(c).AddTranslateOp().Set(Gf.Vec3d(*pos))
    c.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if collide:
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    return c.GetPrim()


def _body(stage, path, pos, mass):
    xf = UsdGeom.Xform.Define(stage, path)
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    prim = xf.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
    return prim


def _prismatic(stage, path, body0, body1, axis, local0, lower, upper):
    j = UsdPhysics.PrismaticJoint.Define(stage, path)
    j.CreateBody0Rel().SetTargets([body0])
    j.CreateBody1Rel().SetTargets([body1])
    j.CreateAxisAttr(axis)
    j.CreateLocalPos0Attr(Gf.Vec3f(*local0))
    j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    j.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
    j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    j.CreateLowerLimitAttr(lower)
    j.CreateUpperLimitAttr(upper)
    drive = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "linear")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(0.0)
    drive.CreateDampingAttr(0.0)
    return j


def build(out: Path = OUT_DEFAULT) -> Path:
    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)

    root = UsdGeom.Xform.Define(stage, "/bedslinger").GetPrim()
    stage.SetDefaultPrim(root)

    rubber = _material(stage, "/bedslinger/Looks/rubber", 0.45, 0.40)
    steel = _material(stage, "/bedslinger/Looks/steel", 0.2, 0.15)

    # ---------------- base (free floating, articulation root) ----------------
    base = _body(stage, "/bedslinger/base", (0, 0, 0), MASS["base"])
    UsdPhysics.ArticulationRootAPI.Apply(base)
    _box(stage, "/bedslinger/base/plate", BASE_SIZE, (0, 0, 2 * FOOT_R + BASE_SIZE[2] / 2), COLORS["base"])
    _box(
        stage,
        "/bedslinger/base/column",
        COLUMN_SIZE,
        (COLUMN_X, 0, BASE_TOP + COLUMN_SIZE[2] / 2),
        COLORS["column"],
    )
    # filament spool perched on top of the column, purely for the vibes (visual only)
    _cylinder(
        stage,
        "/bedslinger/base/spool",
        0.07,
        0.06,
        (COLUMN_X, 0, BASE_TOP + COLUMN_SIZE[2] + 0.075),
        "Y",
        COLORS["spool"],
    )
    for i, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
        foot = _sphere(
            stage, f"/bedslinger/base/foot{i}", FOOT_R, (sx * FOOT_XY[0], sy * FOOT_XY[1], FOOT_R), COLORS["foot"]
        )
        _bind_physics_material(foot, rubber)

    # ---------------- bed (slings along Y) ----------------
    bed = _body(stage, "/bedslinger/bed", (0.03, 0, BED_Z), MASS["bed"])
    p = _box(stage, "/bedslinger/bed/plate", BED_SIZE, (0, 0, 0), COLORS["bed"])
    _bind_physics_material(p, steel)
    _box(stage, "/bedslinger/bed/carriage", (0.08, 0.10, 0.02), (0, 0, -0.016), COLORS["base"], collide=False)
    _prismatic(stage, "/bedslinger/joints/bed_y", base.GetPath(), bed.GetPath(), "Y", (0.03, 0, BED_Z), -BED_TRAVEL, BED_TRAVEL)

    # ---------------- gantry (rides up the column, Z) ----------------
    gantry_pos = (COLUMN_X + 0.04, 0, GANTRY_REST_Z)
    gantry = _body(stage, "/bedslinger/gantry", gantry_pos, MASS["gantry"])
    _box(stage, "/bedslinger/gantry/carriage", (0.03, 0.09, 0.07), (0, 0, 0), COLORS["gantry"])
    _box(
        stage,
        "/bedslinger/gantry/arm",
        ARM_SIZE,
        (ARM_SIZE[0] / 2, 0, 0),
        COLORS["gantry"],
    )
    _prismatic(stage, "/bedslinger/joints/gantry_z", base.GetPath(), gantry.GetPath(), "Z", gantry_pos, *GANTRY_TRAVEL)

    # ---------------- toolhead (slides along the arm, X) ----------------
    head_local = (HEAD_REST_X - gantry_pos[0], 0, -0.045)
    head_pos = tuple(g + h for g, h in zip(gantry_pos, head_local))
    head = _body(stage, "/bedslinger/toolhead", head_pos, MASS["toolhead"])
    _box(stage, "/bedslinger/toolhead/body", HEAD_SIZE, (0, 0, 0), COLORS["toolhead"])
    _cylinder(stage, "/bedslinger/toolhead/nozzle", 0.006, 0.02, (0, 0, -HEAD_SIZE[2] / 2 - 0.01), "Z", (0.8, 0.7, 0.2))
    _prismatic(stage, "/bedslinger/joints/head_x", gantry.GetPath(), head.GetPath(), "X", head_local, -HEAD_TRAVEL, HEAD_TRAVEL)

    stage.GetRootLayer().Save()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    print("wrote", build(ap.parse_args().out))
