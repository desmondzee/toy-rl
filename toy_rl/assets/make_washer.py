"""Build the walking washing machine as a USD articulation.

Looks: the cabinet is "Washing Machine" by bitman (https://sketchfab.com/3d-models/cb7b2c3673c24d24a9615ed864735a31),
licensed CC-BY 4.0 (https://creativecommons.org/licenses/by/4.0/), fetched from the Objaverse mirror on Hugging Face.
We convert it to metres / Z-up and re-skin it with PBR materials. The painted porthole decal is replaced by real
tinted glass, so you can see a procedural stainless drum (lifter paddles plus a bundle of laundry) spinning behind it.

Physics: deliberately simple colliders.

    cabinet  free-floating rigid body, ~70 kg, 1 box collider + 4 rubber foot spheres (articulation root)
    drum     revolute joint about the cabinet's front-back (X) axis, no colliders; its mass properties
             include an off-axis lump of laundry, which is what makes the whole thing walk

The body frame is X = out of the front door, Y = left, Z = up, with the origin on the floor under the cabinet centre,
so ``root_pos_w[:, 2]`` is the ride height (about 0 when all four feet are down).

Run:  python -m toy_rl.assets.make_washer   (fetches third_party/washer/*.glb, writes toy_rl/assets/washer.usda)
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import urllib.request
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
OUT_DEFAULT = HERE / "washer.usda"
THIRD_PARTY = REPO / "third_party" / "washer"
GLB_PATH = THIRD_PARTY / "washing_machine_bitman.glb"
GLB_URL = (
    "https://huggingface.co/datasets/allenai/objaverse/resolve/main/"
    "glbs/000-054/cb7b2c3673c24d24a9615ed864735a31.glb"
)
GLB_SHA256 = "a230baaab6c0305279f83a6f5a172a879da14f327e168da84ec8a79e5a1ffab2"
TEX_DIR = THIRD_PARTY / "textures"
GEN_DIR = THIRD_PARTY / "generated"

# ---------------------------------------------------------------- dimensions (m) & masses (kg)
FOOT_R = 0.012  # collider sphere radius; the cabinet bottom sits 2 * FOOT_R above the floor
FOOT_XY = (0.25, 0.25)
BASE_Z = 2 * FOOT_R  # model y=0 (bottom of the plinth) ends up here
CAB_HALF = (0.298, 0.300)  # x (depth) / y (width) half extents of the cabinet box
CAB_TOP = BASE_Z + 0.850

# the source model is in mm, Y-up, front facing +z, x in [0, 600], z in [-590, 7] (door bulges to +43)
SRC_CENTRE = np.array([300.0, 0.0, -292.0])  # mm, cabinet box centre in x/z

DRUM_CENTRE = (0.035, 0.0, BASE_Z + 0.4335)  # porthole centre is at model y=433.5 mm
DRUM_R = 0.215
DRUM_HALF_LEN = 0.18

MASS_CABINET = 70.0  # tub, motor, concrete counterweights, steel cabinet
CABINET_COM = (0.0, 0.0, 0.40)
MASS_DRUM = 7.0  # empty stainless drum
LAUNDRY_MASS = 2.0  # the soggy lump that causes all this
LAUNDRY_POS = (0.10, 0.0, -0.165)  # drum frame: towards the door, hanging at the bottom at joint angle 0

DRUM_LED_INTENSITY = 2.0e6

COLORS = {"enamel": (0.93, 0.93, 0.915), "rubber": (0.03, 0.03, 0.03), "plinth": (0.07, 0.07, 0.075)}


# ---------------------------------------------------------------- download
def fetch(path: Path = GLB_PATH) -> Path:
    """Download the CC-BY washing machine GLB (once) into third_party/washer/."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[make_washer] downloading {GLB_URL}")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(GLB_URL, tmp)
        if sha256(tmp) != GLB_SHA256:
            raise RuntimeError(f"unexpected sha256 for {tmp}; the Objaverse mirror changed?")
        tmp.rename(path)
    return path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- USD helpers
def _xform(stage, path, pos=(0, 0, 0), rot_xyz=None, scale=None):
    xf = UsdGeom.Xform.Define(stage, path)
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    if rot_xyz is not None:
        xf.AddRotateXYZOp().Set(Gf.Vec3f(*rot_xyz))
    if scale is not None:
        xf.AddScaleOp().Set(Gf.Vec3f(*scale))
    return xf


def _surface(stage, path, color=(0.8, 0.8, 0.8), roughness=0.5, metallic=0.0, opacity=1.0, clearcoat=0.0,
             texture: Path | None = None, layer_path: Path | None = None, ior=1.5):
    """A UsdPreviewSurface material, optionally with a base-colour texture."""
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    sh.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(ior)
    if opacity < 1.0:
        sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
        sh.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.0)
    if clearcoat > 0:
        sh.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(clearcoat)
        sh.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(0.03)
    if texture is None:
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    else:
        st = UsdShade.Shader.Define(stage, f"{path}/st")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(stage, f"{path}/tex")
        tex.CreateIdAttr("UsdUVTexture")
        rel = Path(os.path.relpath(texture, layer_path.parent)).as_posix()
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(rel)
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*color, 1.0))
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def _glass(stage, path, tint=(0.80, 0.90, 0.92)):
    """Porthole glass: NVIDIA's built-in OmniGlass MDL for RTX, translucent UsdPreviewSurface elsewhere."""
    mat = _surface(stage, path, (0.05, 0.09, 0.10), roughness=0.02, opacity=0.2)
    sh = UsdShade.Shader.Define(stage, f"{path}/OmniGlass")
    sh.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"), "mdl")
    sh.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
    sh.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*tint))
    sh.CreateInput("frosting_roughness", Sdf.ValueTypeNames.Float).Set(0.0)
    sh.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(True)
    sh.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(1.5)
    o = sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
    o.SetRenderType("material")
    mat.CreateSurfaceOutput("mdl").ConnectToSource(o)
    mat.CreateVolumeOutput("mdl").ConnectToSource(o)
    return mat


def _bind(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def _mesh(stage, path, verts, faces, normals=None, uv=None, double_sided=False):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(verts, dtype=np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(faces, dtype=np.int32).reshape(-1)))
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDoubleSidedAttr(double_sided)
    if normals is not None:
        m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(normals, dtype=np.float32)))
        m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    if uv is not None:
        pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        pv.Set(Vt.Vec2fArray.FromNumpy(np.asarray(uv, dtype=np.float32)))
    lo, hi = np.min(verts, 0), np.max(verts, 0)
    m.CreateExtentAttr([Gf.Vec3f(*lo.tolist()), Gf.Vec3f(*hi.tolist())])
    return m.GetPrim()


def _tube(r, x0, x1, n=64, inward=True):
    """Open cylinder about X, with (u, v) running around / along it."""
    th = np.linspace(0, 2 * np.pi, n + 1)
    verts, uv, nrm = [], [], []
    for x, v in ((x0, 0.0), (x1, 1.0)):
        for k, t in enumerate(th):
            verts.append((x, r * math.cos(t), r * math.sin(t)))
            uv.append((k / n, v))
            s = -1.0 if inward else 1.0
            nrm.append((0.0, s * math.cos(t), s * math.sin(t)))
    faces = []
    for k in range(n):
        a, b, c, d = k, k + 1, n + 1 + k, n + 2 + k
        faces += [(a, c, b), (b, c, d)] if inward else [(a, b, c), (b, d, c)]
    return np.array(verts), np.array(faces), np.array(nrm), np.array(uv)


def _annulus(r0, r1, x, n=64, normal_x=1.0):
    th = np.linspace(0, 2 * np.pi, n + 1)
    verts, uv = [], []
    for r in (r0, r1):
        for t in th:
            verts.append((x, r * math.cos(t), r * math.sin(t)))
            uv.append((0.5 + 0.5 * r / r1 * math.cos(t), 0.5 + 0.5 * r / r1 * math.sin(t)))
    faces = []
    for k in range(n):
        a, b, c, d = k, k + 1, n + 1 + k, n + 2 + k
        faces += [(a, b, c), (b, d, c)] if normal_x > 0 else [(a, c, b), (b, c, d)]
    nrm = np.tile([normal_x, 0, 0], (len(verts), 1))
    return np.array(verts), np.array(faces), nrm, np.array(uv)


# ---------------------------------------------------------------- generated textures
def _make_textures():
    from PIL import Image, ImageDraw, ImageFilter

    GEN_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    # perforated, brushed stainless steel for the drum (tiles 12 x 2 around the drum)
    w, h = 256, 256
    brushed = 0.70 + 0.10 * rng.standard_normal((h, 1)).repeat(w, 1) * 0.4 + 0.03 * rng.standard_normal((h, w))
    img = Image.fromarray((np.clip(brushed, 0, 1) * 255).astype(np.uint8)).convert("RGB")
    d = ImageDraw.Draw(img)
    for iy in range(8):
        for ix in range(8):
            cx, cy = 16 + 32 * ix + (16 if iy % 2 else 0), 16 + 32 * iy
            d.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=(28, 30, 32))
    img.save(GEN_DIR / "drum_perforated.png")
    # large-format laundry-room floor tiles (60 cm, so one texture repeat = 1.2 m = 2 x 2 tiles)
    w = 512
    base = 0.78 + 0.025 * rng.standard_normal((w, w))
    base = np.asarray(Image.fromarray((base * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2))) / 255.0
    base = base * 0.72
    rgb = np.stack([base * 1.0, base * 0.95, base * 0.88], -1)  # warm grey stone
    for k in (0, w // 2):
        rgb[k:k + 3, :, :] = 0.32
        rgb[:, k:k + 3, :] = 0.32
    Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(GEN_DIR / "floor_tiles.png")


# ---------------------------------------------------------------- the imported cabinet
# material name in the GLB -> (our material key, uses texture?)
SKIN = {
    "case1": "enamel",
    "FrontColor": "enamel",
    "Metal_Silver": "enamel",
    "Color_M08": "plinth",
    "Mirror_02": "chrome",
    "Mirror_02_1": "chrome",
    "oblo": "glass",
    "material": "dark_plastic",
    "washing_machine_pannel": "decal",
    "power": "decal",
    "play": "decal",
    "nonio2": "decal",
    "CASSETTO_Loading_Washing_Machine": "decal",
}


def _import_cabinet(stage, root: str, out: Path, mats: dict):
    import trimesh

    TEX_DIR.mkdir(parents=True, exist_ok=True)
    sc = trimesh.load(str(fetch()), force="scene")
    # model (x, y, z) mm  ->  body (X, Y, Z) m = (z, x, y): front of the door faces +X
    perm = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=float)
    _xform(stage, f"{root}/visuals")
    for i, (name, node) in enumerate(sc.graph.to_flattened().items()):
        key = node.get("geometry")
        if key is None:
            continue
        m = sc.geometry[key].copy()
        m.apply_transform(node["transform"])
        mname = m.visual.material.name
        kind = SKIN.get(mname, "enamel")
        p = (m.vertices - SRC_CENTRE) * 1e-3
        verts = p @ perm.T + np.array([0.0, 0.0, BASE_Z])
        normals = np.asarray(m.vertex_normals) @ perm.T
        uv = getattr(m.visual, "uv", None)
        prim = _mesh(stage, f"{root}/visuals/part{i:02d}_{kind}", verts, m.faces, normals, uv,
                     double_sided=kind in ("glass", "chrome"))
        if kind == "decal":
            if f"decal_{mname}" not in mats:
                tex = TEX_DIR / f"{mname}.png"
                m.visual.material.baseColorTexture.convert("RGB").save(tex)
                mats[f"decal_{mname}"] = _surface(stage, f"{root}/Looks/decal_{mname}", (1, 1, 1), roughness=0.35,
                                                  texture=tex, layer_path=out)
            _bind(prim, mats[f"decal_{mname}"])
        else:
            _bind(prim, mats[kind])


# ---------------------------------------------------------------- the build
def _laundry_inertia():
    """Drum + laundry lump mass properties in the drum frame: mass, CoM, principal inertia, principal axes."""
    m_d, m_l = MASS_DRUM, LAUNDRY_MASS
    lump = np.array(LAUNDRY_POS)
    mass = m_d + m_l
    com = m_l * lump / mass
    # thin-walled drum shell + back plate (about its own centre), lump as a 9 cm wet ball
    i_drum = np.diag([m_d * DRUM_R**2 * 0.8, m_d * (DRUM_R**2 * 0.45 + (2 * DRUM_HALF_LEN) ** 2 / 12),
                      m_d * (DRUM_R**2 * 0.45 + (2 * DRUM_HALF_LEN) ** 2 / 12)])
    i_lump = np.eye(3) * 0.4 * m_l * 0.045**2

    def shift(m, r):
        return m * (np.dot(r, r) * np.eye(3) - np.outer(r, r))

    inertia = i_drum + shift(m_d, -com) + i_lump + shift(m_l, lump - com)
    evals, evecs = np.linalg.eigh(inertia)
    if np.linalg.det(evecs) < 0:
        evecs[:, 0] *= -1
    q = Gf.Matrix3d(*evecs.T.reshape(-1).tolist()).ExtractRotation().GetQuat()  # Gf is row-vector: M = R^T
    return mass, com, evals, q


def build(out: Path = OUT_DEFAULT) -> Path:
    _make_textures()
    out = Path(out)
    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = "/washer"
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, root).GetPrim())

    L = f"{root}/Looks"
    mats = {
        "enamel": _surface(stage, f"{L}/white_enamel", COLORS["enamel"], roughness=0.28, clearcoat=0.6),
        "plinth": _surface(stage, f"{L}/plinth", COLORS["plinth"], roughness=0.6),
        "chrome": _surface(stage, f"{L}/chrome", (0.92, 0.92, 0.93), roughness=0.08, metallic=1.0),
        "glass": _glass(stage, f"{L}/porthole_glass"),
        "dark_plastic": _surface(stage, f"{L}/dark_plastic", (0.06, 0.06, 0.06), roughness=0.45),
        "rubber": _surface(stage, f"{L}/rubber", COLORS["rubber"], roughness=0.85),
        # semi-metallic: a fully metallic drum just mirrors the dark inside of the cabinet
        "steel": _surface(stage, f"{L}/perforated_steel", (1.0, 1.0, 1.0), roughness=0.35, metallic=0.4,
                          texture=GEN_DIR / "drum_perforated.png", layer_path=out),
        "steel_plain": _surface(stage, f"{L}/stainless", (0.75, 0.76, 0.78), roughness=0.25, metallic=1.0),
        "lifter": _surface(stage, f"{L}/lifter_plastic", (0.80, 0.82, 0.85), roughness=0.4),
        "sock": _surface(stage, f"{L}/red_sock", (0.72, 0.04, 0.06), roughness=0.95),
        "denim": _surface(stage, f"{L}/denim", (0.10, 0.18, 0.40), roughness=0.95),
        "towel": _surface(stage, f"{L}/white_towel", (0.90, 0.88, 0.82), roughness=1.0),
        "yellow": _surface(stage, f"{L}/yellow_tshirt", (0.95, 0.75, 0.10), roughness=0.95),
    }
    rubber_phys = UsdShade.Material.Define(stage, f"{L}/rubber_feet_phys")
    api = UsdPhysics.MaterialAPI.Apply(rubber_phys.GetPrim())
    api.CreateStaticFrictionAttr(0.6)
    api.CreateDynamicFrictionAttr(0.5)
    api.CreateRestitutionAttr(0.0)

    # ---------------- cabinet (articulation root) ----------------
    cab = _xform(stage, f"{root}/cabinet").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(cab)
    UsdPhysics.ArticulationRootAPI.Apply(cab)
    mapi = UsdPhysics.MassAPI.Apply(cab)
    mapi.CreateMassAttr(MASS_CABINET)
    mapi.CreateCenterOfMassAttr(Gf.Vec3f(*CABINET_COM))
    sx, sy, sz = 2 * CAB_HALF[0], 2 * CAB_HALF[1], CAB_TOP - BASE_Z
    mapi.CreateDiagonalInertiaAttr(Gf.Vec3f(MASS_CABINET / 12 * (sy**2 + sz**2), MASS_CABINET / 12 * (sx**2 + sz**2),
                                            MASS_CABINET / 12 * (sx**2 + sy**2)))

    _import_cabinet(stage, f"{root}/cabinet", out, mats)

    col = UsdGeom.Cube.Define(stage, f"{root}/cabinet/collider_box")
    col.CreateSizeAttr(1.0)
    col.AddTranslateOp().Set(Gf.Vec3d(0, 0, (BASE_Z + 0.006 + CAB_TOP) / 2))
    col.AddScaleOp().Set(Gf.Vec3f(sx, sy, CAB_TOP - BASE_Z - 0.006))
    col.CreatePurposeAttr(UsdGeom.Tokens.guide)  # invisible: the imported meshes are the looks
    UsdPhysics.CollisionAPI.Apply(col.GetPrim())

    for i, (fx, fy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
        pos = (fx * FOOT_XY[0], fy * FOOT_XY[1], FOOT_R)
        foot = UsdGeom.Sphere.Define(stage, f"{root}/cabinet/foot{i}")
        foot.CreateRadiusAttr(FOOT_R)
        foot.AddTranslateOp().Set(Gf.Vec3d(*pos))
        UsdPhysics.CollisionAPI.Apply(foot.GetPrim())
        _bind(foot.GetPrim(), mats["rubber"])
        UsdShade.MaterialBindingAPI(foot.GetPrim()).Bind(rubber_phys, UsdShade.Tokens.weakerThanDescendants, "physics")
        stem = UsdGeom.Cylinder.Define(stage, f"{root}/cabinet/foot{i}_stem")
        stem.CreateRadiusAttr(0.016)
        stem.CreateHeightAttr(BASE_Z - FOOT_R + 0.004)
        stem.CreateAxisAttr("Z")
        stem.AddTranslateOp().Set(Gf.Vec3d(pos[0], pos[1], (FOOT_R + BASE_Z + 0.004) / 2))
        _bind(stem.GetPrim(), mats["rubber"])

    # drum LED (some real front-loaders have one): lights the laundry so it reads through the glass
    led = UsdLux.SphereLight.Define(stage, f"{root}/cabinet/drum_led")
    led.CreateRadiusAttr(0.015)
    led.CreateIntensityAttr(DRUM_LED_INTENSITY)
    led.CreateColorAttr(Gf.Vec3f(1.0, 0.95, 0.85))
    led.AddTranslateOp().Set(Gf.Vec3d(DRUM_CENTRE[0] + DRUM_HALF_LEN + 0.02, 0.0, DRUM_CENTRE[2] + 0.19))

    # ---------------- drum (revolute about X) ----------------
    drum = _xform(stage, f"{root}/drum", DRUM_CENTRE).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(drum)
    mass, com, evals, q = _laundry_inertia()
    mapi = UsdPhysics.MassAPI.Apply(drum)
    mapi.CreateMassAttr(float(mass))
    mapi.CreateCenterOfMassAttr(Gf.Vec3f(*com.tolist()))
    mapi.CreateDiagonalInertiaAttr(Gf.Vec3f(*evals.tolist()))
    mapi.CreatePrincipalAxesAttr(Gf.Quatf(q))

    hl = DRUM_HALF_LEN
    v, f, n, uv = _tube(DRUM_R, -hl, hl, n=72, inward=True)
    p = _mesh(stage, f"{root}/drum/shell", v, f, n, uv * np.array([12.0, 2.0]), double_sided=True)
    _bind(p, mats["steel"])
    v, f, n, uv = _tube(DRUM_R + 0.004, -hl, hl, n=72, inward=False)
    p = _mesh(stage, f"{root}/drum/shell_outside", v, f, n, None)
    _bind(p, mats["steel_plain"])
    v, f, n, uv = _annulus(0.0, DRUM_R, -hl, n=72, normal_x=1.0)
    p = _mesh(stage, f"{root}/drum/back", v, f, n, uv * 6.0, double_sided=True)
    _bind(p, mats["steel"])
    v, f, n, uv = _annulus(0.16, DRUM_R + 0.004, hl, n=72, normal_x=1.0)
    p = _mesh(stage, f"{root}/drum/front_lip", v, f, n, None, double_sided=True)
    _bind(p, mats["steel_plain"])
    hub = UsdGeom.Cylinder.Define(stage, f"{root}/drum/hub")
    hub.CreateRadiusAttr(0.045)
    hub.CreateHeightAttr(0.02)
    hub.CreateAxisAttr("X")
    hub.AddTranslateOp().Set(Gf.Vec3d(-hl + 0.01, 0, 0))
    _bind(hub.GetPrim(), mats["steel_plain"])
    # three lifter paddles; the laundry sits between two of them
    for k, ang in enumerate((60.0, 180.0, 300.0)):
        a = math.radians(ang)
        lift = UsdGeom.Cube.Define(stage, f"{root}/drum/lifter{k}")
        lift.CreateSizeAttr(1.0)
        r = DRUM_R - 0.022
        lift.AddTranslateOp().Set(Gf.Vec3d(0.0, r * math.sin(a), -r * math.cos(a)))
        lift.AddRotateXOp().Set(ang)
        lift.AddScaleOp().Set(Gf.Vec3f(2 * hl - 0.02, 0.05, 0.045))
        _bind(lift.GetPrim(), mats["lifter"])
    # the culprit: a soggy bundle of laundry, at the bottom when the joint angle is 0
    lx, ly, lz = LAUNDRY_POS
    blobs = [  # (offset, radii, material)
        ((0.00, 0.00, 0.000), (0.075, 0.060, 0.042), "denim"),
        ((0.03, 0.035, 0.010), (0.055, 0.045, 0.040), "sock"),
        ((-0.04, -0.03, 0.012), (0.050, 0.050, 0.035), "towel"),
        ((0.045, -0.04, 0.020), (0.040, 0.035, 0.030), "yellow"),
        ((-0.02, 0.05, 0.022), (0.035, 0.030, 0.028), "sock"),
    ]
    for k, (off, radii, mat) in enumerate(blobs):
        s = UsdGeom.Sphere.Define(stage, f"{root}/drum/laundry{k}")
        s.CreateRadiusAttr(1.0)
        s.AddTranslateOp().Set(Gf.Vec3d(lx + off[0], ly + off[1], lz + off[2]))
        s.AddScaleOp().Set(Gf.Vec3f(*radii))
        _bind(s.GetPrim(), mats[mat])

    j = UsdPhysics.RevoluteJoint.Define(stage, f"{root}/joints/drum")
    j.CreateBody0Rel().SetTargets([cab.GetPath()])
    j.CreateBody1Rel().SetTargets([drum.GetPath()])
    j.CreateAxisAttr("X")
    j.CreateLocalPos0Attr(Gf.Vec3f(*DRUM_CENTRE))
    j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    j.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
    j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    drive = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(0.0)
    drive.CreateDampingAttr(0.0)

    stage.GetRootLayer().Save()
    return out


def build_floor(out: Path = HERE / "washer_floor.usda", size: float = 200.0, tile_m: float = 1.2) -> Path:
    """A big visual-only tiled laundry-room floor (the physics floor is the terrain plane)."""
    _make_textures()
    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/floor").GetPrim()
    stage.SetDefaultPrim(root)
    h = size / 2
    verts = np.array([[-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0]])
    uv = (verts[:, :2] + h) / tile_m
    p = _mesh(stage, "/floor/tiles", verts, np.array([[0, 1, 2], [0, 2, 3]]), np.tile([0, 0, 1], (4, 1)), uv)
    mat = _surface(stage, "/floor/Looks/tiles", (1, 1, 1), roughness=0.35, texture=GEN_DIR / "floor_tiles.png",
                   layer_path=out)
    _bind(p, mat)
    stage.GetRootLayer().Save()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    a = ap.parse_args()
    print("wrote", build(a.out))
    print("wrote", build_floor())
    print("glb sha256", sha256(GLB_PATH))
