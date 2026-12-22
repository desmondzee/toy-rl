"""Build an articulated, walkable fridge from NVIDIA's photoreal ArchVis refrigerator.

Visuals: NVIDIA ArchVis ``Residential/Appliances/Refrigerators/fridge.usd`` (stainless commercial
fridge, OmniPBR textures). That file holds two units side by side; we keep the right-hand unit
(~0.92 x 0.65 x 1.84 m, left-hinged door, glass shelves, crisper drawers).

Physics (simple colliders, the render meshes are visual-only):

    cabinet   free-floating root, ~75 kg box, CoM low like a real compressor-at-the-bottom fridge
    door      revolute about the asset's own hinge axis, 0..110 deg, motorised
    foot_fl/fr/rl/rr  prismatic, each can push 0..5 cm down ("motorised levelling feet")

The fridge has no wheels. To move it has to do what furniture movers do: rock onto a corner,
pivot and shuffle, while staying well clear of its ~23 deg tipping angle.

Run:  python -m toy_rl.assets.make_fridge   (downloads the asset on first use, writes assets/fridge.usda)
"""

from __future__ import annotations

import argparse
import math
import urllib.request
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

REPO = Path(__file__).resolve().parents[2]
SRC_DIR = REPO / "third_party" / "nvidia_archvis" / "fridge"
SRC_USD = SRC_DIR / "fridge.usd"
VISUAL_USD = SRC_DIR / "fridge_R_visual.usd"
VISUAL_M_USD = SRC_DIR / "fridge_R_visual_m.usd"  # same, rescaled to metres (no scale op)
OUT_DEFAULT = Path(__file__).resolve().parent / "fridge.usda"
OUT_HOLLOW = Path(__file__).resolve().parent / "fridge_hollow.usda"

BUCKET = "https://omniverse-content-production.s3-us-west-2.amazonaws.com"
REMOTE = "Assets/Isaac/6.2/NVIDIA/Assets/ArchVis/Residential/Appliances/Refrigerators"
TEXTURES = [
    f"fridge_{m}_{c}.png"
    for m, chans in {
        "AluminiumBase": ["BaseColor", "Metallic", "Normal", "Roughness"],
        "AluminiumShiny": ["BaseColor", "Metallic", "Normal", "Roughness"],
        "ControlPanel": ["BaseColor", "Metallic", "Normal", "Roughness", "emissive_Mask"],
        "GlassDark": ["Normal"],
        "PlasticDarkSoft": ["BaseColor", "Normal", "Roughness"],
        "PlasticWhiteHard": ["BaseColor", "Normal", "Roughness"],
        "StainlessSteel": ["BaseColor", "Metallic", "Normal", "Roughness"],
    }.items()
    for c in chans
]

# ---- source-asset geometry (centimetres, source frame) ----
R_GRP = "/World/fridge_grp/fridge_trans_grp/fridge_R_grp"
L_GRP = "/World/fridge_grp/fridge_trans_grp/fridge_L_grp"
DOOR_GRP = f"{R_GRP}/fridge_door_R_grp"
SRC_CENTER_CM = (-47.5, -2.5, 0.5)  # footprint centre of the right unit, at the underside of the kick plate
HINGE_CM = (-91.741806, 29.370033)  # door pivot (x, y); axis is +Z

# ---- articulated model (metres, cabinet frame: origin at footprint centre, underside of cabinet) ----
CAB_SIZE = (0.916, 0.65, 1.836)
CAB_MASS = 75.0
CAB_COM = (0.0, 0.0, 0.75)
DOOR_MASS = 12.0
DOOR_OPEN_MAX = math.radians(110.0)
FOOT_R, FOOT_H = 0.025, 0.02
FOOT_XY = (0.40, 0.26)
FOOT_TRAVEL = 0.05  # each foot can push down this far
FOOT_MASS = 0.4

# hollow variant (for carrying food): interior and glass-shelf tops, from the asset's own geometry
INNER_X = 0.416  # half-width of the cavity
INNER_Y = (-0.309, 0.187)  # back wall .. inner face of the closed door
INNER_Z = (0.375, 1.735)  # top of the crisper drawers .. light cover
SHELF_TOPS = (0.574, 0.773, 1.023, 1.273, 1.523)


def fetch(force: bool = False) -> None:
    """Download the ArchVis fridge + textures (NVIDIA asset bucket, public)."""
    (SRC_DIR / "Textures").mkdir(parents=True, exist_ok=True)
    jobs = [(f"{REMOTE}/fridge.usd", SRC_USD)] + [
        (f"{REMOTE}/Textures/{t}", SRC_DIR / "Textures" / t) for t in TEXTURES
    ]
    for remote, local in jobs:
        if force or not local.exists():
            print("fetching", remote)
            urllib.request.urlretrieve(f"{BUCKET}/{remote}", local)


def make_visual(force: bool = False) -> Path:
    """Flatten the source, drop the left-hand unit. Saved next to the source so ./Textures resolves."""
    if VISUAL_USD.exists() and not force:
        return VISUAL_USD
    fetch()
    layer = Usd.Stage.Open(str(SRC_USD)).Flatten()
    parent = layer.GetPrimAtPath(Sdf.Path(L_GRP).GetParentPath())
    del parent.nameChildren[Sdf.Path(L_GRP).name]
    layer.Export(str(VISUAL_USD))
    return VISUAL_USD


def make_visual_metres(force: bool = False) -> Path:
    """The visual with the cm -> m scale baked into points and transforms.

    Isaac Lab's RTX camera sensors don't draw articulation links whose render meshes sit under a
    scale op (the Kit viewport does), so camera-sensor scenes use this copy.
    """
    if VISUAL_M_USD.exists() and not force:
        return VISUAL_M_USD
    src = Usd.Stage.Open(str(make_visual()))
    stage = Usd.Stage.Open(src.Flatten())
    k = 0.01
    for prim in stage.Traverse():
        xf = UsdGeom.Xformable(prim)
        if xf and xf.GetOrderedXformOps():
            m = Gf.Matrix4d(xf.GetLocalTransformation())
            m.SetTranslateOnly(m.ExtractTranslation() * k)
            xf.ClearXformOpOrder()
            xf.MakeMatrixXform().Set(m)
        if prim.IsA(UsdGeom.PointBased):
            pts = UsdGeom.PointBased(prim).GetPointsAttr()
            pts.Set([p * k for p in pts.Get()])
            ext = UsdGeom.Boundable(prim).GetExtentAttr()
            if ext.Get():
                ext.Set([e * k for e in ext.Get()])
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.GetRootLayer().Export(str(VISUAL_M_USD))
    return VISUAL_M_USD


def _visual(stage: Usd.Stage, path: str, offset_m: Gf.Vec3d, hide: list[str], metres: bool = False):
    """Reference the photoreal fridge under ``path`` (cm -> m), deactivating ``hide`` subtrees."""
    xf = UsdGeom.Xform.Define(stage, path)
    xf.AddTranslateOp().Set(offset_m)
    src = make_visual_metres() if metres else VISUAL_USD
    if not metres:
        xf.AddScaleOp().Set(Gf.Vec3f(0.01, 0.01, 0.01))
    prim = xf.GetPrim()
    prim.GetReferences().AddReference(str(src.relative_to(OUT_DEFAULT.parent, walk_up=True)), "/World")
    for h in hide:
        stage.OverridePrim(f"{path}{h[len('/World'):]}").SetActive(False)
    return prim


def _box(stage, path, size, pos, collide=True, visible=False):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    UsdGeom.Xformable(cube).AddTranslateOp().Set(Gf.Vec3d(*pos))
    UsdGeom.Xformable(cube).AddScaleOp().Set(Gf.Vec3f(*size))
    if not visible:
        UsdGeom.Imageable(cube).CreatePurposeAttr(UsdGeom.Tokens.guide)
    if collide:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube.GetPrim()


def _body(stage, path, pos, mass, com=None):
    xf = UsdGeom.Xform.Define(stage, path)
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    prim = xf.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    m = UsdPhysics.MassAPI.Apply(prim)
    m.CreateMassAttr(mass)
    if com is not None:
        m.CreateCenterOfMassAttr(Gf.Vec3f(*com))
    return prim


def _material(stage, path, static_f, dynamic_f):
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(static_f)
    api.CreateDynamicFrictionAttr(dynamic_f)
    api.CreateRestitutionAttr(0.0)
    return mat


def _preview_material(stage, path, color, roughness, metallic=0.0):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _joint_common(j, body0, body1, local0, lower, upper, rot0=Gf.Quatf(1, 0, 0, 0)):
    j.CreateBody0Rel().SetTargets([body0])
    j.CreateBody1Rel().SetTargets([body1])
    j.CreateLocalPos0Attr(Gf.Vec3f(*local0))
    j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    j.CreateLocalRot0Attr(rot0)
    j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    j.CreateLowerLimitAttr(lower)
    j.CreateUpperLimitAttr(upper)


def _hollow_cabinet(stage, glass) -> None:
    """Shell + glass shelves instead of a solid box, so things can ride (and fall out of) the fridge."""
    W, D, H = CAB_SIZE
    x0, (y0, y1), (z0, z1) = INNER_X, INNER_Y, INNER_Z
    parts = {
        "base": ((W, D, z0), (0, 0, z0 / 2)),
        "top": ((W, D, H - z1), (0, 0, (H + z1) / 2)),
        "back": ((W, y0 + D / 2, z1 - z0), (0, (y0 - D / 2) / 2, (z0 + z1) / 2)),
        "left": ((W / 2 - x0, D, z1 - z0), (-(W / 2 + x0) / 2, 0, (z0 + z1) / 2)),
        "right": ((W / 2 - x0, D, z1 - z0), ((W / 2 + x0) / 2, 0, (z0 + z1) / 2)),
    }
    for name, (size, pos) in parts.items():
        _box(stage, f"/fridge/cabinet/collider_{name}", size, pos)
    for i, top in enumerate(SHELF_TOPS):
        shelf = _box(stage, f"/fridge/cabinet/shelf_{i}", (2 * x0, y1 - y0, 0.012), (0, (y0 + y1) / 2, top - 0.006))
        UsdShade.MaterialBindingAPI.Apply(shelf).Bind(glass, UsdShade.Tokens.weakerThanDescendants, "physics")
    # keep the solid box's inertia so the walking policy sees the same body
    m = UsdPhysics.MassAPI(stage.GetPrimAtPath("/fridge/cabinet"))
    m.CreateDiagonalInertiaAttr(
        Gf.Vec3f(CAB_MASS / 12 * (D * D + H * H), CAB_MASS / 12 * (W * W + H * H), CAB_MASS / 12 * (W * W + D * D))
    )
    m.CreatePrincipalAxesAttr(Gf.Quatf(1, 0, 0, 0))


def build(out: Path = OUT_DEFAULT, hollow: bool = False) -> Path:
    make_visual()
    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/fridge").GetPrim()
    stage.SetDefaultPrim(root)

    rubber = _material(stage, "/fridge/Looks/rubber", 0.8, 0.7)
    rubber_look = _preview_material(stage, "/fridge/Looks/rubber_look", (0.03, 0.03, 0.03), 0.8)

    # source cm -> cabinet-frame metres
    src_off = Gf.Vec3d(*(-0.01 * c for c in SRC_CENTER_CM))
    hinge = (0.01 * HINGE_CM[0] + src_off[0], 0.01 * HINGE_CM[1] + src_off[1], 0.0)

    # ---------------- cabinet ----------------
    cab = _body(stage, "/fridge/cabinet", (0, 0, 0), CAB_MASS, CAB_COM)
    UsdPhysics.ArticulationRootAPI.Apply(cab)
    _visual(stage, "/fridge/cabinet/visual", src_off, hide=[DOOR_GRP], metres=hollow)
    if hollow:
        _hollow_cabinet(stage, _material(stage, "/fridge/Looks/glass", 0.45, 0.35))
    else:
        _box(stage, "/fridge/cabinet/collider", CAB_SIZE, (0, 0, CAB_SIZE[2] / 2))

    # ---------------- door (hinged on the left, opens towards +Y / front) ----------------
    door = _body(stage, "/fridge/door", hinge, DOOR_MASS)
    _visual(
        stage,
        "/fridge/door/visual",
        src_off - Gf.Vec3d(*hinge),
        hide=[f"{R_GRP}/fridge_case_R_grp", f"{R_GRP}/fridge_R_shelves_grp"],
        metres=hollow,
    )
    # door slab: x from hinge to free edge, y from inner bins to front face, z bottom..top (from asset bbox)
    dx0, dx1 = (-92.5 - HINGE_CM[0]) * 0.01, (-2.9 - HINGE_CM[0]) * 0.01
    dy0, dy1 = (16.2 - HINGE_CM[1]) * 0.01, (35.0 - HINGE_CM[1]) * 0.01
    dz0, dz1 = (32.2 - SRC_CENTER_CM[2]) * 0.01, (182.9 - SRC_CENTER_CM[2]) * 0.01
    _box(stage, "/fridge/door/collider", (dx1 - dx0, dy1 - dy0, dz1 - dz0), ((dx0 + dx1) / 2, (dy0 + dy1) / 2, (dz0 + dz1) / 2))
    jd = UsdPhysics.RevoluteJoint.Define(stage, "/fridge/joints/door_hinge")
    jd.CreateAxisAttr("Z")
    _joint_common(jd, cab.GetPath(), door.GetPath(), hinge, 0.0, math.degrees(DOOR_OPEN_MAX))
    UsdPhysics.DriveAPI.Apply(jd.GetPrim(), "angular").CreateTypeAttr("force")

    # ---------------- motorised levelling feet ----------------
    # Prismatic along Z with limits [-travel, 0]: 0 = retracted (pad just touching the cabinet's
    # underside), -travel = fully extended, lifting that corner.
    for name, sx, sy in [("fl", -1, 1), ("fr", 1, 1), ("rl", -1, -1), ("rr", 1, -1)]:
        pos = (sx * FOOT_XY[0], sy * FOOT_XY[1], -FOOT_H / 2)
        foot = _body(stage, f"/fridge/foot_{name}", pos, FOOT_MASS)
        cyl = UsdGeom.Cylinder.Define(stage, f"/fridge/foot_{name}/pad")
        cyl.CreateRadiusAttr(FOOT_R)
        cyl.CreateHeightAttr(FOOT_H)
        cyl.CreateAxisAttr("Z")
        UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(cyl.GetPrim()).Bind(rubber_look)
        UsdShade.MaterialBindingAPI(cyl.GetPrim()).Bind(rubber, UsdShade.Tokens.weakerThanDescendants, "physics")
        # threaded stem up into the cabinet, purely visual
        stem = UsdGeom.Cylinder.Define(stage, f"/fridge/foot_{name}/stem")
        stem.CreateRadiusAttr(0.007)
        stem.CreateHeightAttr(FOOT_TRAVEL + 0.01)
        stem.CreateAxisAttr("Z")
        UsdGeom.Xformable(stem).AddTranslateOp().Set(Gf.Vec3d(0, 0, FOOT_H / 2 + (FOOT_TRAVEL + 0.01) / 2))
        jf = UsdPhysics.PrismaticJoint.Define(stage, f"/fridge/joints/foot_{name}")
        jf.CreateAxisAttr("Z")
        _joint_common(jf, cab.GetPath(), foot.GetPath(), pos, -FOOT_TRAVEL, 0.0)
        UsdPhysics.DriveAPI.Apply(jf.GetPrim(), "linear").CreateTypeAttr("force")

    stage.GetRootLayer().Save()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--refetch", action="store_true")
    ap.add_argument("--hollow", action="store_true", help="shell + shelf colliders (writes fridge_hollow.usda)")
    a = ap.parse_args()
    if a.refetch:
        fetch(force=True)
        make_visual(force=True)
    print("wrote", build(OUT_HOLLOW if a.hollow and a.out == OUT_DEFAULT else a.out, hollow=a.hollow))
