"""A cut-away "dollhouse" for the walking fridge: the house sways on springs, its shingles can slide off.

Everything you see is NVIDIA content pulled from NVIDIA's public asset bucket at render time:

    materials   NVIDIA Base MDL library: Shingles_01, Oak_Planks (roof sheathing), Brick_Wall_Red,
                Plaster, Parquet_Floor, Stucco, Grass_Cut
    furniture   NVIDIA ArchVis Residential: Appleseed sofa + coffee table, DesPeres dining table + chairs,
                Soulard media table, Yucca cane, garden flamingos, step ladder
    food        NVIDIA ArchVis Residential/Food: apples, limes, kiwis, pomegranates, avocados, red onions,
                tin cans, salt box, mustard jar, oil tin

Only the house shell (walls, gables, roof boards) is our own geometry, textured with the MDLs above.

Physics
    shell      one rigid body (floor slab, walls, roof boards, furniture colliders), 0.9 t, held to the
               world by a 6-DOF spring joint (D6 drives). That is a deliberately rickety timber house:
               sway ~1.8 Hz, rocking ~4 Hz, light damping, so a 90 kg fridge stomping around inside
               can actually shake it.
    shingles   124 loose rigid tiles on the front roof slope (30 deg pitch). Their friction is only just
               above tan(30 deg), in three grades of grip, so they hold when the house is still and
               cascade off when it shakes (see SHINGLE_GRIP in house_cfg.py).
    food       loose rigid bodies with primitive colliders on the fridge's glass shelves (needs the
               hollow fridge, see make_fridge.py --hollow).

Run:  python -m toy_rl.assets.make_house    (writes toy_rl/assets/house.usda)
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

from .house_cfg import (
    ARCHVIS,
    BOARD_FRICTION,
    EAVE,
    FLOOR_TOP,
    FRIDGE_SPAWN,
    HOUSE_MASS,
    IN_X,
    IN_Y,
    MDL,
    OUT_DEFAULT,
    OUT_X,
    OUT_Y,
    PITCH,
    RIDGE_Z,
    ROOF_T,
    SHINGLE,
    SHINGLE_GAP,
    SHINGLE_GRIP,
    SHINGLE_MASS,
    SPRINGS,
    WALL_T,
    WALL_TOP,
)
from .make_fridge import SHELF_TOPS


# ----------------------------------------------------------------------------- helpers
def _mdl(stage, path, name, sub, scale=(1.0, 1.0), extra=None):
    """Material bound to an NVIDIA Base-library MDL (OmniPBR), with UV tiling ``scale``."""
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    sh.SetSourceAsset(Sdf.AssetPath(f"{MDL}/{sub}/{name}.mdl"), "mdl")
    sh.SetSourceAssetSubIdentifier(name, "mdl")
    sh.CreateInput("texture_scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*scale))
    for k, (typ, v) in (extra or {}).items():
        sh.CreateInput(k, typ).Set(v)
    out = sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
    for o in ("surface", "displacement", "volume"):
        mat.CreateOutput(f"mdl:{o}", Sdf.ValueTypeNames.Token).ConnectToSource(out)
    return mat


def _phys_material(stage, path, static_f, dynamic_f, restitution=0.0, combine=None):
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(static_f)
    api.CreateDynamicFrictionAttr(dynamic_f)
    api.CreateRestitutionAttr(restitution)
    if combine:  # PhysX picks the higher-priority mode of the pair (average < min < multiply < max)
        mat.GetPrim().AddAppliedSchema("PhysxMaterialAPI")
        mat.GetPrim().CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token).Set(combine)
    return mat


def _xform(stage, path, pos=(0, 0, 0), rot_x_deg=0.0, yaw_deg=0.0, scale=None):
    xf = UsdGeom.Xform.Define(stage, path)
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    if yaw_deg:
        xf.AddRotateZOp().Set(yaw_deg)
    if rot_x_deg:
        xf.AddRotateXOp().Set(rot_x_deg)
    if scale is not None:
        xf.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))
    return xf.GetPrim()


def _box_mesh(stage, path, size, pos=(0, 0, 0), material=None, collide=False, phys=None, uv_off=(0.0, 0.0)):
    """Axis-aligned box as a Mesh with real-size points and per-face planar UVs in metres (+ optional box collider)."""
    hx, hy, hz = (s / 2 for s in size)
    cx, cy, cz = pos
    faces = [  # (normal axis, sign) -> 4 corners
        [(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)],  # +z
        [(-1, 1, -1), (1, 1, -1), (1, -1, -1), (-1, -1, -1)],  # -z
        [(1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)],  # +x
        [(-1, 1, -1), (-1, -1, -1), (-1, -1, 1), (-1, 1, 1)],  # -x
        [(1, 1, -1), (-1, 1, -1), (-1, 1, 1), (1, 1, 1)],  # +y
        [(-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)],  # -y
    ]
    pts, uvs = [], []
    for fi, face in enumerate(faces):
        for sx, sy, sz in face:
            p = (cx + sx * hx, cy + sy * hy, cz + sz * hz)
            pts.append(Gf.Vec3f(*p))
            if fi < 2:
                u, v = sx * hx, sy * hy
            elif fi < 4:
                u, v = sy * hy, sz * hz
            else:
                u, v = sx * hx, sz * hz
            uvs.append(Gf.Vec2f(u + uv_off[0], v + uv_off[1]))
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray(pts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([4] * 6))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(list(range(24))))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(cx - hx, cy - hy, cz - hz), Gf.Vec3f(cx + hx, cy + hy, cz + hz)]))
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    st.Set(Vt.Vec2fArray(uvs))
    prim = mesh.GetPrim()
    if material is not None:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
    if collide:  # exact box primitive next to the render mesh (mesh hulls proved unreliable here)
        _guide_box(stage, f"{path}_collider", size, pos, phys)
    return prim


def _prism_mesh(stage, path, poly_yz, x0, x1, material):
    """Gable: polygon in the YZ plane extruded along X (visual only)."""
    pts, counts, idx, uvs = [], [], [], []
    n = len(poly_yz)
    for x in (x0, x1):
        for y, z in poly_yz:
            pts.append(Gf.Vec3f(x, y, z))
    def face(ids, uv):
        counts.append(len(ids))
        idx.extend(ids)
        uvs.extend(uv)
    face(list(range(n))[::-1], [Gf.Vec2f(y, z) for y, z in poly_yz[::-1]])
    face(list(range(n, 2 * n)), [Gf.Vec2f(y, z) for y, z in poly_yz])
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray(pts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(idx))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    st.Set(Vt.Vec2fArray(uvs))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def _guide_box(stage, path, size, pos, phys=None):
    """Invisible box collider."""
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    UsdGeom.Xformable(cube).AddTranslateOp().Set(Gf.Vec3d(*pos))
    UsdGeom.Xformable(cube).AddScaleOp().Set(Gf.Vec3f(*size))
    UsdGeom.Imageable(cube).CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    if phys is not None:
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(phys, UsdShade.Tokens.weakerThanDescendants, "physics")
    return cube.GetPrim()


def _archvis(stage, path, rel, pos, yaw_deg=0.0, collider=None):
    """Reference an NVIDIA ArchVis asset (authored in cm, Z up, origin at its base)."""
    prim = _xform(stage, path, pos, yaw_deg=yaw_deg)
    vis = _xform(stage, f"{path}/visual", scale=0.01)
    vis.GetReferences().AddReference(f"{ARCHVIS}/{rel}.usd")
    if collider is not None:  # (size, centre) in the asset's own (unrotated, metres) frame
        size, centre = collider
        _guide_box(stage, f"{path}/collider", size, centre)
    return prim


def _no_sleep(prim):
    prim.AddAppliedSchema("PhysxRigidBodyAPI")
    prim.CreateAttribute("physxRigidBody:sleepThreshold", Sdf.ValueTypeNames.Float).Set(0.0)
    prim.CreateAttribute("physxRigidBody:stabilizationThreshold", Sdf.ValueTypeNames.Float).Set(0.0)


def _rigid(prim, mass, com=None):
    UsdPhysics.RigidBodyAPI.Apply(prim)
    m = UsdPhysics.MassAPI.Apply(prim)
    m.CreateMassAttr(mass)
    if com is not None:
        m.CreateCenterOfMassAttr(Gf.Vec3f(*com))
    _no_sleep(prim)


# ----------------------------------------------------------------------------- food
# name: (ArchVis path, mass kg, collider) with collider ("sphere", r, zc) / ("cyl", r, h) / ("box", (sx, sy, sz), (cx, cy, cz))
FOOD = {
    "apple": ("Food/Fruit/Apple", 0.20, ("sphere", 0.045, 0.05)),
    "lime": ("Food/Fruit/Lime01", 0.10, ("sphere", 0.032, 0.03)),
    "kiwi": ("Food/Fruit/Kiwi01", 0.08, ("sphere", 0.024, 0.027)),
    "pomegranate": ("Food/Fruit/Pomegranate01", 0.30, ("sphere", 0.057, 0.057)),
    "avocado": ("Food/Fruit/Avocado01", 0.20, ("sphere", 0.034, 0.045)),
    "onion": ("Food/Vegetables/RedOnion", 0.15, ("sphere", 0.032, 0.035)),
    "tin": ("Food/Containers/TinCan", 0.40, ("cyl", 0.043, 0.12)),
    "mustard": ("Food/Boxed/mustard_jar", 0.25, ("cyl", 0.03, 0.091)),
    "salt": ("Food/Boxed/salt_box", 0.50, ("box", (0.084, 0.049, 0.151), (0.0, 0.0015, 0.0775))),
    "oil": ("Food/Boxed/oil_tin", 0.80, ("box", (0.104, 0.05, 0.183), (0.0, -0.008, 0.0915))),
}
# (shelf index, item, x, y) in the fridge's frame (front of the shelves is +y). Kept to a dozen: with a fully
# packed fridge (30+ loose bodies in contact with it) the walking policy bogs down and stops making progress.
FRIDGE_LOAD = [
    (1, "apple", -0.30, 0.04), (1, "apple", -0.19, 0.04), (1, "lime", -0.05, 0.05), (1, "kiwi", 0.14, 0.06),
    (1, "pomegranate", 0.31, -0.04),
    (2, "tin", -0.28, 0.02), (2, "salt", -0.05, 0.02), (2, "oil", 0.24, -0.01),
    (3, "avocado", -0.25, 0.04), (3, "onion", 0.07, 0.05), (3, "mustard", 0.25, 0.04),
    (4, "apple", -0.10, 0.04),
]


def _food(stage, root, phys):
    fx, fy, fyaw = FRIDGE_SPAWN
    _xform(stage, root, (fx, fy, FLOOR_TOP + 0.021), yaw_deg=math.degrees(fyaw))
    for i, (shelf, kind, x, y) in enumerate(FRIDGE_LOAD):
        rel, mass, col = FOOD[kind]
        z = SHELF_TOPS[shelf] + 0.003
        body = _xform(stage, f"{root}/{kind}_{i:02d}", (x, y, z), yaw_deg=random.uniform(-180, 180))
        _rigid(body, mass)
        vis = _xform(stage, f"{root}/{kind}_{i:02d}/visual", scale=0.01)
        vis.GetReferences().AddReference(f"{ARCHVIS}/{rel}.usd")
        if col[0] == "sphere":  # boxy collider: round fruit would roll straight off the shelves (and trip the fridge)
            g = UsdGeom.Cube.Define(stage, f"{root}/{kind}_{i:02d}/collider")
            g.CreateSizeAttr(1.0)
            g.AddTranslateOp().Set(Gf.Vec3d(0, 0, col[2]))
            g.AddScaleOp().Set(Gf.Vec3f(1.6 * col[1], 1.6 * col[1], 2 * col[2]))
        elif col[0] == "cyl":
            g = UsdGeom.Cylinder.Define(stage, f"{root}/{kind}_{i:02d}/collider")
            g.CreateRadiusAttr(col[1])
            g.CreateHeightAttr(col[2])
            g.CreateAxisAttr("Z")
            g.AddTranslateOp().Set(Gf.Vec3d(0, 0, col[2] / 2))
        else:
            g = UsdGeom.Cube.Define(stage, f"{root}/{kind}_{i:02d}/collider")
            g.CreateSizeAttr(1.0)
            g.AddTranslateOp().Set(Gf.Vec3d(*col[2]))
            g.AddScaleOp().Set(Gf.Vec3f(*col[1]))
        g.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(g.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(phys, UsdShade.Tokens.weakerThanDescendants, "physics")


# ----------------------------------------------------------------------------- build
def build(out: Path = OUT_DEFAULT, seed: int = 3, food: bool = True) -> Path:
    random.seed(seed)
    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/House").GetPrim()
    stage.SetDefaultPrim(root)

    L = "/House/Looks"
    m_shingle = _mdl(stage, f"{L}/shingles", "Shingles_01", "Architecture", (1.0, 1.0))
    m_boards = _mdl(stage, f"{L}/boards", "Oak_Planks", "Wood", (1.5, 1.5))
    m_brick = _mdl(stage, f"{L}/brick", "Brick_Wall_Red", "Masonry", (1.2, 1.2))
    m_plaster = _mdl(stage, f"{L}/plaster", "Plaster", "Wall_Board", (2.0, 2.0))
    m_parquet = _mdl(stage, f"{L}/parquet", "Parquet_Floor", "Wood", (1.5, 1.5))
    m_stucco = _mdl(stage, f"{L}/stucco", "Stucco", "Masonry", (2.0, 2.0))
    m_grass = _mdl(stage, f"{L}/grass", "Grass_Cut", "Natural", (3.0, 3.0))
    p_boards = _phys_material(stage, f"{L}/p_boards", *BOARD_FRICTION)
    p_wood = _phys_material(stage, f"{L}/p_floor", 0.5, 0.45)
    p_food = _phys_material(stage, f"{L}/p_food", 0.6, 0.5, 0.1)
    p_grips = [_phys_material(stage, f"{L}/p_shingle_{i}", *g, combine="min") for i, g in enumerate(SHINGLE_GRIP)]

    # ---------------- yard (static) ----------------
    _box_mesh(stage, "/House/yard/lawn", (40.0, 40.0, 0.02), (0, -4.0, -0.006), m_grass)
    _archvis(stage, "/House/yard/flamingos_a", "Outdoors/Decor/PinkFlamingos", (-2.2, -4.3, 0), 70,
             ((0.32, 0.9, 0.63), (0, 0, 0.315)))
    _archvis(stage, "/House/yard/flamingos_b", "Outdoors/Decor/PinkFlamingos", (2.6, -5.0, 0), -20,
             ((0.32, 0.9, 0.63), (0, 0, 0.315)))
    _archvis(stage, "/House/yard/ladder", "Misc/Ladders/Ladder", (OUT_X + 0.9, -1.2, 0), 90,
             ((1.0, 0.4, 2.0), (0.03, 0, 1.0)))

    # ---------------- the house: one sprung rigid body ----------------
    shell = _xform(stage, "/House/shell")
    _rigid(shell, HOUSE_MASS, (0.0, 0.0, 1.6))  # centred, so gravity does not lean it
    S = "/House/shell"
    # plinth (visual) + floor slab
    _box_mesh(stage, f"{S}/plinth", (2 * OUT_X, 2 * OUT_Y, FLOOR_TOP - 0.02), (0, 0, (FLOOR_TOP - 0.02) / 2), m_stucco)
    _box_mesh(stage, f"{S}/floor", (2 * OUT_X, 2 * OUT_Y, 0.08), (0, 0, FLOOR_TOP - 0.04), m_parquet, True, p_wood)
    # walls: back + two sides (front is cut away). Brick outside, plaster inside.
    h = WALL_TOP - FLOOR_TOP
    zc = FLOOR_TOP + h / 2
    _box_mesh(stage, f"{S}/wall_back", (2 * OUT_X, WALL_T - 0.02, h), (0, IN_Y + (WALL_T + 0.02) / 2, zc), m_brick, True)
    _box_mesh(stage, f"{S}/wall_back_in", (2 * IN_X, 0.02, h), (0, IN_Y + 0.01, zc), m_plaster)
    for side, sx in (("l", -1), ("r", 1)):
        _box_mesh(stage, f"{S}/wall_{side}", (WALL_T - 0.02, 2 * OUT_Y, h), (sx * (IN_X + (WALL_T + 0.02) / 2), 0, zc), m_brick, True)
        _box_mesh(stage, f"{S}/wall_{side}_in", (0.02, IN_Y + OUT_Y, h), (sx * (IN_X + 0.01), (IN_Y - OUT_Y) / 2, zc), m_plaster)
        # gable triangle above the side wall
        _prism_mesh(stage, f"{S}/gable_{side}", [(-OUT_Y, WALL_TOP), (OUT_Y, WALL_TOP), (0.0, RIDGE_Z)],
                    sx * IN_X, sx * OUT_X, m_brick)
    # roof boards: one per slope, rotated about X by +/-pitch; local y runs down-slope from the ridge
    run = (OUT_Y + EAVE) / math.cos(PITCH)
    roof_len = 2 * (OUT_X + EAVE)
    for name, sgn in (("front", -1), ("back", 1)):
        _xform(stage, f"{S}/roof_{name}", (0, 0, RIDGE_Z), rot_x_deg=-sgn * math.degrees(PITCH))
        mat = m_boards if name == "front" else m_shingle
        _box_mesh(stage, f"{S}/roof_{name}/board", (roof_len, run, ROOF_T),
                  (0, sgn * run / 2, ROOF_T / 2), mat, True, p_boards)
    _box_mesh(stage, f"{S}/ridge_cap", (roof_len, 0.16, 0.08), (0, 0, RIDGE_Z + ROOF_T / math.cos(PITCH) + 0.01), m_stucco, True)
    # interior light under the ridge (sways with the house)
    lamp = UsdLux.SphereLight.Define(stage, f"{S}/lamp")
    lamp.CreateRadiusAttr(0.15)
    lamp.CreateIntensityAttr(9000.0)
    lamp.CreateColorAttr(Gf.Vec3f(1.0, 0.86, 0.7))
    lamp.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.3, WALL_TOP + 0.4))
    # furniture (NVIDIA ArchVis), riding on the floor; colliders are boxes in each asset's own frame
    F = FLOOR_TOP
    _archvis(stage, f"{S}/sofa", "Furniture/FurnitureSets/Appleseed/Appleseed_Sofa", (-1.3, IN_Y - 0.5, F), 180,
             ((2.16, 0.88, 0.93), (0, 0, 0.465)))
    _archvis(stage, f"{S}/coffee_table", "Furniture/FurnitureSets/Appleseed/Appleseed_CoffeeTable", (-1.3, 0.75, F), 0,
             ((1.32, 0.75, 0.45), (0, 0, 0.225)))
    _archvis(stage, f"{S}/dining_table", "Furniture/DiningSets/DesPeres/DesPeres_Table", (2.25, 0.95, F), 90,
             ((2.34, 0.82, 0.77), (0, 0, 0.385)))
    for i, y in enumerate((0.4, 1.5)):
        _archvis(stage, f"{S}/chair_{i}", "Furniture/DiningSets/DesPeres/DesPeres_Chair", (1.45, y, F), -90,
                 ((0.46, 0.57, 0.97), (0, 0, 0.485)))
    _archvis(stage, f"{S}/media", "Furniture/MediaTables/Soulard", (-IN_X + 0.22, -0.3, F), -90,
             ((1.52, 0.41, 0.56), (0, 0, 0.28)))
    _archvis(stage, f"{S}/plant", "Plants/YuccaCane", (IN_X - 0.35, IN_Y - 0.35, F), 0, ((0.4, 0.4, 1.4), (0, 0, 0.7)))

    # ---------------- springs: 6-DOF joint between the world and the house ----------------
    j = UsdPhysics.Joint.Define(stage, "/House/foundation_springs")
    j.CreateBody1Rel().SetTargets([shell.GetPath()])
    for attr in ("LocalPos0", "LocalPos1"):
        getattr(j, f"Create{attr}Attr")(Gf.Vec3f(0, 0, 0))
    for attr in ("LocalRot0", "LocalRot1"):
        getattr(j, f"Create{attr}Attr")(Gf.Quatf(1, 0, 0, 0))
    for axis, (k, c) in SPRINGS.items():
        if axis.startswith("rot"):  # USD angular drives are per degree
            k, c = k * math.pi / 180, c * math.pi / 180
        d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), axis)
        d.CreateTypeAttr("force")
        d.CreateStiffnessAttr(k)
        d.CreateDampingAttr(c)
        d.CreateTargetPositionAttr(0.0)

    # ---------------- loose shingles on the front slope ----------------
    L_, W_, T_ = SHINGLE
    gx, gs = SHINGLE_GAP
    ncols = int((roof_len - 0.1) // (L_ + gx))
    s0 = 0.14 + W_ / 2  # first row just below the ridge cap
    nrows = int((run - s0 + W_ / 2 - 0.03) // (W_ + gs))
    x0 = -(ncols - 1) * (L_ + gx) / 2
    sp = math.sin(PITCH)
    cp = math.cos(PITCH)
    k = 0
    for r in range(nrows):
        s = s0 + r * (W_ + gs)
        stagger = (L_ + gx) / 2 if r % 2 else 0.0
        for c in range(ncols - (1 if r % 2 else 0)):
            x = x0 + c * (L_ + gx) + stagger
            # point on the board's top surface, s metres down-slope from the ridge (resting on it, so nothing gets knocked loose at the start)
            off = ROOF_T + T_ / 2
            y = -s * cp - off * sp
            z = RIDGE_Z - s * sp + off * cp
            body = _xform(stage, f"/House/shingles/s_{k:03d}", (x, y, z), rot_x_deg=math.degrees(PITCH))
            _rigid(body, SHINGLE_MASS)
            _box_mesh(stage, f"/House/shingles/s_{k:03d}/tile", SHINGLE, material=m_shingle, collide=True,
                      phys=random.choice(p_grips), uv_off=(random.random() * 3, random.random() * 3))
            k += 1

    # ---------------- groceries ----------------
    if food:
        _food(stage, "/House/food", p_food)

    stage.GetRootLayer().Save()
    print(f"house: {k} shingles, {len(FRIDGE_LOAD) if food else 0} food items")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--no_food", action="store_true")
    a = ap.parse_args()
    print("wrote", build(a.out, food=not a.no_food))
