"""Render a recorded wok attempt in the photoreal kitchen: exact replay of the arm and of every grain, no physics here.

    python -m toy_rl.wok.attempt --controller <c.py> --seeds <s> --out r.json --states s.npz     # record
    python scripts/wok_film.py s.npz --out clip.mp4 [--wok 0] [--view hero] [--still 3.0]
"""

import argparse
import math
import subprocess
import time

ap = argparse.ArgumentParser()
ap.add_argument("states")
ap.add_argument("--out", required=True)
ap.add_argument("--wok", type=int, default=0)
ap.add_argument("--view", nargs="+", default=["hero"], help="several only with --still")
ap.add_argument("--start", type=float, default=0.0)
ap.add_argument("--end", type=float, default=20.0)
ap.add_argument("--slow", type=int, default=1, help="slow motion factor (interpolates between recorded frames)")
ap.add_argument("--still", type=float, nargs="*", help="only save stills at these times, <out>_<t>.png")
ap.add_argument("--size", type=int, nargs=2, default=(1920, 1080))
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--subframes", type=int, default=4, help="render passes per frame: less noise, less ghosting")
ap.add_argument("--ambient", type=float, default=0.35, help="dims the kitchen's own lights")
ap.add_argument("--fire", type=float, default=38.0, help="flame brightness")
ap.add_argument("--no_fire", action="store_true")
ap.add_argument("--firelight", type=float, default=60000.0)
ap.add_argument("--spp", type=int, default=0, help="path-tracing samples per pixel; 0 = real-time ray tracing")
args = ap.parse_args()

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "width": args.size[0], "height": args.size[1],
                     "renderer": "PathTracing" if args.spp else "RaytracedLighting"})

import carb
import imageio_ffmpeg
import mujoco
import numpy as np
import omni.replicator.core as rep
import omni.usd
import warp as wp
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import ConvexHull
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt

from toy_rl.wok.arm import HANDLE, Arm
from toy_rl.wok.rice import ARM, DEPTH, R_S, RIM_R, WOK_R

A = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2"
KITCHEN = f"{A}/Isaac/Environments/replicator_kitchen/kitchen_l_island.usda"
BASE = Gf.Vec3d(0.4375, 2.14, 0.765)  # robot base: on a low steel-topped cabinet left of the range, so that BURNER is in the range
YAW = 0.0
VIEWS = {  # eye, look-at (robot base frame), focal length
    "hero": ((1.80, -1.62, 1.18), (0.76, 0.0, 0.46), 22.5),
    "side": ((0.95, -1.95, 0.80), (0.72, 0.0, 0.36), 27.0),
    "close": ((1.30, -1.45, 1.22), (0.84, 0.0, 0.50), 24.0),
    "wide": ((2.05, -2.45, 1.05), (0.45, 0.1, 0.10), 23.0),
    "race": ((1.02, -1.75, 0.98), (0.76, 0.0, 0.45), 20.5),
}
BURNER = (0.85, 0.0, 0.17)  # top of the burner ring, robot base frame
RANGE = (0.903, 1.672, 1.925, 2.556, 0.915)  # x0, x1, front, back, stovetop height (kitchen frame): fills the gap under the hood
PLINTH = (0.317, 0.900)  # x range of the low cabinet the robot stands on

omni.usd.get_context().new_stage()
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
stage.DefinePrim("/World", "Xform")
stage.DefinePrim("/World/Kitchen", "Xform").GetReferences().AddReference(KITCHEN)


def material(name, color, rough=0.4, metal=0.0, **extra):
    m = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
    s = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/S")
    s.CreateIdAttr("UsdPreviewSurface")
    s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    s.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    for k, v in extra.items():
        s.CreateInput(k, Sdf.ValueTypeNames.Float).Set(v)
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    return m


def mesh(path, pts, faces, mat, smooth=True):
    m = UsdGeom.Mesh.Define(stage, path)
    faces = np.asarray(faces)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(pts, np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), faces.shape[1], np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.astype(np.int32).ravel()))
    m.CreateSubdivisionSchemeAttr("none")
    if smooth:
        p = np.asarray(pts, float)
        n = np.zeros_like(p)
        fn = np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]])
        for k in range(faces.shape[1]):
            np.add.at(n, faces[:, k], fn)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(n.astype(np.float32)))
        m.SetNormalsInterpolation("vertex")
    m.CreateDoubleSidedAttr(True)
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    return m


def lathe(profile, n=96):
    """Surface of revolution from an (r, z) polyline."""
    prof = np.asarray(profile, float)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.concatenate([np.c_[r * np.cos(th), r * np.sin(th), np.full(n, z)] for r, z in prof])
    f = [[i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j] for i in range(len(prof) - 1) for j in range(n)]
    return pts, np.array(f)


root = UsdGeom.Xform.Define(stage, "/World/Cell")
root.AddTranslateOp().Set(BASE)
root.AddRotateZOp().Set(YAW)

# ---- arm: the same meshes and kinematics as the simulation
arm = Arm()
m, d = arm.m, arm.d
MAT = {"black": material("black", (0.02, 0.02, 0.022), 0.45), "jointgray": material("jointgray", (0.25, 0.26, 0.27), 0.35, 0.6),
       "linkgray": material("linkgray", (0.62, 0.63, 0.64), 0.28, 0.85), "urblue": material("urblue", (0.16, 0.42, 0.62), 0.35)}
links = []
for g in range(m.ngeom):
    if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
        continue
    k = m.geom_dataid[g]
    va, vn, fa, fn = m.mesh_vertadr[k], m.mesh_vertnum[k], m.mesh_faceadr[k], m.mesh_facenum[k]
    path = f"/World/Cell/arm_{g}"
    x = UsdGeom.Xform.Define(stage, path)
    links.append((g, x.AddTransformOp()))
    mesh(path + "/m", m.mesh_vert[va:va + vn], m.mesh_face[fa:fa + fn], MAT[m.mat(m.geom_matid[g]).name])

# ---- wok: carbon steel bowl with a rolled rim and a wooden handle
steel, wood = material("wok_steel", (0.16, 0.15, 0.145), 0.34, 0.85), material("handle", (0.30, 0.15, 0.07), 0.5)
bright = material("ferrule", (0.6, 0.6, 0.6), 0.25, 1.0)
wok = UsdGeom.Xform.Define(stage, "/World/Cell/wok")
wok_op = wok.AddTransformOp()
a_max = math.asin(RIM_R / WOK_R)
aa = np.linspace(0.0005, a_max, 40)
inner = [(WOK_R * math.sin(a), WOK_R * (1 - math.cos(a))) for a in aa]
rim = [(RIM_R + 0.003 + 0.003 * math.cos(t), DEPTH + 0.003 * math.sin(t)) for t in np.linspace(math.pi, -0.5, 8)]
outer = [((WOK_R + 0.0025) * math.sin(a), WOK_R - (WOK_R + 0.0025) * math.cos(a)) for a in aa[::-1]]
mesh("/World/Cell/wok/bowl", *lathe(inner + rim + outer), steel)


def rod(path, r, x0, x1, mat):
    c = UsdGeom.Capsule.Define(stage, path)
    c.CreateRadiusAttr(r)
    c.CreateHeightAttr(x1 - x0)
    c.CreateAxisAttr("X")
    c.AddTranslateOp().Set(Gf.Vec3d((x0 + x1) / 2, 0, DEPTH - 0.012))
    UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(mat)


rod("/World/Cell/wok/neck", 0.009, -RIM_R - 0.045, -RIM_R + 0.004, bright)
rod("/World/Cell/wok/grip", 0.0155, -RIM_R - HANDLE + 0.02, -RIM_R - 0.05, wood)

# ---- rice: one instanced grain mesh in a few shades
T = np.load(args.states)
Q, X, R = T["q"][:, args.wok], T["x"][:, args.wok], T["r"][:, args.wok]
FPS = 62.5


def settle(X, R):
    """The simulation has no kitchen, so spilled grains fall on forever: stop each one at the first surface it meets.
    Grains above every surface (in the wok, in the air) are not touched."""
    b = np.array(BASE)
    X, R = X.copy(), R.copy()
    F, G = X.shape[:2]
    back = RANGE[3] - b[1] - 0.004
    X[..., 1] = np.minimum(X[..., 1], back)  # the wall

    def top(x, y):  # surface height under (x, y), robot frame
        x, y = x + b[0], y + b[1]
        z = np.full(x.shape, RANGE[4])
        z = np.where((x > PLINTH[0]) & (x < PLINTH[1]), b[2], z)
        return np.where((y < RANGE[2]) | (x > 2.257), 0.0, z) - b[2]

    idx = np.arange(F)[:, None]
    for _ in range(3):  # a grain that hits the front of a cabinet slides down it and lands on a later pass
        below = X[..., 2] < top(X[..., 0], X[..., 1]) + R_S
        first = np.where(below.any(0), below.argmax(0), F)
        g = np.flatnonzero(first < F)
        f = first[g]
        side = (f > 0) & (X[np.maximum(f - 1, 0), g, 2] < top(X[f, g, 0], X[f, g, 1]) - 0.01)
        if not side.any():
            break
        front = RANGE[2] - b[1] - 0.003
        late = idx >= first[None, g[side]]
        X[:, g[side], 1] = np.where(late, np.minimum(X[:, g[side], 1], front), X[:, g[side], 1])
    land = X[f, g].copy()
    order = np.argsort(f, kind="stable")  # later grains lie on earlier ones
    cell = np.round(land[:, :2] / 0.01).astype(int)
    seen, z = {}, np.zeros(len(g))
    for k in order:
        c = tuple(cell[k])
        z[k] = seen.get(c, 0) // 5 * 1.6 * R_S
        seen[c] = seen.get(c, 0) + 1
    land[:, 2] = top(land[:, 0], land[:, 1]) + R_S + z
    q = R[f, g]  # lie flat: keep only the heading of the long (x) axis
    yaw = np.arctan2(2 * (q[:, 0] * q[:, 1] + q[:, 3] * q[:, 2]), 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2))  # x, y, z, w
    flat = np.zeros_like(q)
    flat[:, 2], flat[:, 3] = np.sin(yaw / 2), np.cos(yaw / 2)
    late = idx >= f[None]
    X[:, g] = np.where(late[..., None], land[None], X[:, g])
    R[:, g] = np.where(late[..., None], flat[None], R[:, g])
    print(f"settled {len(g)} spilled grains", flush=True)
    return X, R


X, R = settle(X, R)
u = np.linspace(-1, 1, 13)
hl, rr = ARM + R_S, R_S
prof = [(max(rr * (1 - abs(s) ** 2.6) ** 0.5, 1e-5), s * hl) for s in u]
gp, gf = lathe(prof, 12)
gp = gp[:, [2, 0, 1]]  # axis along x, as in the simulation
inst = UsdGeom.PointInstancer.Define(stage, "/World/Cell/rice")
shades = [(0.80, 0.70, 0.50), (0.74, 0.58, 0.34), (0.84, 0.77, 0.60), (0.62, 0.42, 0.20)]
protos = []
for i, c in enumerate(shades):
    mesh(f"/World/Cell/rice/p{i}", gp, gf, material(f"rice{i}", c, 0.32, 0.0, clearcoat=0.3, clearcoatRoughness=0.25))
    protos.append(Sdf.Path(f"/World/Cell/rice/p{i}"))
inst.CreatePrototypesRel().SetTargets(protos)
rng = np.random.default_rng(0)
G = X.shape[1]
inst.CreateProtoIndicesAttr(Vt.IntArray.FromNumpy(rng.choice(4, G, p=[0.45, 0.25, 0.2, 0.1]).astype(np.int32)))
pos_attr, ori_attr = inst.CreatePositionsAttr(), inst.CreateOrientationsAttr()

# ---- gas range built into the gap under the hood, in the kitchen's frame. The flames are drawn by fire()
iron, enamel = material("iron", (0.03, 0.03, 0.033), 0.55, 0.4), material("enamel", (0.012, 0.012, 0.014), 0.16)
inox, glass = material("inox", (0.74, 0.74, 0.75), 0.36, 0.9), material("oven_glass", (0.006, 0.006, 0.008), 0.05)
bx, by, bz = BURNER
burner = UsdGeom.Xform.Define(stage, "/World/Cell/burner")
burner.AddTranslateOp().Set(Gf.Vec3d(bx, by, bz))
stage.DefinePrim("/World/Range", "Xform")


def ring(path, r0, r1, z0, z1, mat, at=None):
    pts, f = lathe([(r0, z0), (r1, z0), (r1, z1), (r0, z1), (r0, z0)], 64)
    return mesh(path, pts + (at if at is not None else 0), f, mat, smooth=False)


def box(name, x0, x1, y0, y1, z0, z1, mat, c=0.002):
    """Box with chamfered edges, which catch the light."""
    lo, hi = np.array([x0, y0, z0], float), np.array([x1, y1, z1], float)
    pts = np.array([[(hi if (i >> k) & 1 else lo)[k] + (0 if k == a else c * (-1 if (i >> k) & 1 else 1)) for k in range(3)]
                    for i in range(8) for a in range(3)])
    hull = ConvexHull(pts)
    f = hull.simplices.copy()
    flip = (np.cross(pts[f[:, 1]] - pts[f[:, 0]], pts[f[:, 2]] - pts[f[:, 0]]) * hull.equations[:, :3]).sum(1) < 0
    f[flip] = f[flip][:, ::-1]
    return mesh(f"/World/Range/{name}", pts, f, mat, smooth=False)


def bar(name, a, b, r, mat, n=24):
    """Round bar with closed ends from a to b."""
    a, b = np.array(a, float), np.array(b, float)
    L = np.linalg.norm(b - a)
    pts, f = lathe([(1e-5, 0), (r - 0.0015, 0), (r, 0.0015), (r, L - 0.0015), (r - 0.0015, L), (1e-5, L)], n)
    w = (b - a) / L
    u = np.cross(w, [0, 0, 1.0] if abs(w[2]) < 0.9 else [1.0, 0, 0])
    u /= np.linalg.norm(u)
    return mesh(f"/World/Range/{name}", pts @ np.array([u, np.cross(w, u), w]) + a, f, mat, smooth=False)


x0, x1, yf, yb, ztop = RANGE
wx, wy = BASE[0] + bx, BASE[1] + by  # wok burner
box("kick", x0 + 0.01, x1 - 0.01, yf + 0.10, yb, 0.0, 0.10, enamel)
box("body", x0, x1, yf + 0.045, yb, 0.10, ztop - 0.022, inox)
box("top", x0, x1, yf, yb, ztop - 0.020, ztop, enamel, 0.004)
box("lip", x0, x1, yf - 0.004, yf + 0.012, ztop - 0.022, ztop + 0.004, inox)
box("back", x0, x1, yb - 0.022, yb, ztop, ztop + 0.075, inox)
box("panel", x0, x1, yf + 0.002, yf + 0.05, 0.795, ztop - 0.024, inox)
box("door", x0 + 0.004, x1 - 0.004, yf + 0.006, yf + 0.045, 0.275, 0.788, inox, 0.004)
box("frame", x0 + 0.085, x1 - 0.085, yf + 0.004, yf + 0.02, 0.345, 0.665, enamel)
box("window", x0 + 0.115, x1 - 0.115, yf + 0.002, yf + 0.02, 0.375, 0.635, glass)
box("drawer", x0 + 0.004, x1 - 0.004, yf + 0.006, yf + 0.045, 0.105, 0.268, inox, 0.004)
for n, z in (("oven", 0.735), ("drawer", 0.225)):
    bar(f"handle_{n}", (x0 + 0.07, yf - 0.042, z), (x1 - 0.07, yf - 0.042, z), 0.011, bright)
    for k, x in enumerate((x0 + 0.11, x1 - 0.11)):
        bar(f"handle_{n}{k}", (x, yf - 0.042, z), (x, yf + 0.008, z), 0.007, bright)
for k in range(5):
    x, z = x0 + 0.115 + k * (x1 - x0 - 0.23) / 4, 0.843
    bar(f"bezel{k}", (x, yf + 0.004, z), (x, yf - 0.004, z), 0.027, bright, 48)
    bar(f"knob{k}", (x, yf - 0.004, z), (x, yf - 0.032, z), 0.021, enamel, 48)
    a = 1.9 if k == 2 else 0.0  # only the wok burner's knob is turned
    bar(f"mark{k}", (x, yf - 0.0325, z), (x + 0.018 * math.sin(a), yf - 0.0325, z + 0.018 * math.cos(a)), 0.0018, bright, 8)


def grate(name, cx, cy, half, r_in, z1, n):
    """Square cast-iron trivet with fingers pointing at the burner."""
    t, z0 = 0.006, z1 - 0.012
    for k, (sx, sy) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        hx, hy = (t, half) if sx else (half, t)
        box(f"{name}_side{k}", cx + sx * half - hx, cx + sx * half + hx, cy + sy * half - hy, cy + sy * half + hy, z0, z1, iron)
        fx, fy = cx + sx * half, cy + sy * half
        box(f"{name}_foot{k}", fx - 0.009, fx + 0.009, fy - 0.009, fy + 0.009, ztop, z0 + 0.002, iron)
    for k in range(n):
        th = 2 * math.pi * k / n
        c, q = math.cos(th), math.sin(th)
        R1 = half / max(abs(c), abs(q))
        bar(f"{name}_finger{k}", (cx + r_in * c, cy + r_in * q, z1 - 0.006), (cx + R1 * c, cy + R1 * q, z1 - 0.006), 0.0055, iron, 12)


grate("wok_grate", wx, wy, 0.178, 0.122, ztop + 0.036, 8)
for i, cx in enumerate((x0 + 0.112, x1 - 0.112)):  # two unlit burners at the back
    cy = yb - 0.135
    grate(f"grate{i}", cx, cy, 0.096, 0.028, ztop + 0.034, 8)
    ring(f"/World/Range/base{i}", 1e-4, 0.046, 0, 0.010, inox, np.array([cx, cy, ztop]))
    ring(f"/World/Range/cap{i}", 1e-4, 0.036, 0.010, 0.018, iron, np.array([cx, cy, ztop]))
ring("/World/Cell/burner/outer", 0.066, 0.088, -0.020, -0.006, iron)
ring("/World/Cell/burner/inner", 0.018, 0.034, -0.020, -0.006, iron)
ring("/World/Cell/burner/bowl", 0.100, 0.108, -0.020, 0.0, iron)
ring("/World/Cell/burner/drip", 1e-4, 0.150, -0.0199, -0.018, inox)

# ---- fit the kitchen around it: the counter ends at the robot, which stands on the lowered cabinet; a slimmer hood that clears the wok
K = "/World/Kitchen"
cap = UsdGeom.Mesh(stage.GetPrimAtPath(f"{K}/CapSurface"))
to_w = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(cap.GetPrim()))
P = np.c_[np.array(cap.GetPointsAttr().Get(), float), np.ones(len(cap.GetPointsAttr().Get()))] @ to_w
P[P[:, 0] > 0.6, 0] -= PLINTH[1] - PLINTH[0]
cap.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy((P @ np.linalg.inv(to_w))[:, :3].astype(np.float32)))
stage.GetPrimAtPath(f"{K}/Upper_north_02").SetActive(False)


def refit(name, lo, hi):
    """Move and scale a kitchen part to a new bounding box (kitchen frame; None keeps the old bound)."""
    q = stage.GetPrimAtPath(f"{K}/{name}")
    r = UsdGeom.BBoxCache(0, ["default", "render"]).ComputeWorldBound(q).ComputeAlignedRange()
    a, b = np.array(r.GetMin()), np.array(r.GetMax())
    lo, hi = (np.array([o if v is None else v for v, o in zip(n, old)], float) for n, old in ((lo, a), (hi, b)))
    k = (hi - lo) / (b - a)
    M = Gf.Matrix4d().SetScale(Gf.Vec3d(*k)) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*(lo - k * a)))
    xf = UsdGeom.Xformable(q)
    old = xf.GetLocalTransformation()
    xf.ClearXformOpOrder()
    up = UsdGeom.XformCache().GetParentToWorldTransform(q)
    xf.AddTransformOp(opSuffix="refit").Set(old * up * M * up.GetInverse())


refit("Base_north_02", (None, None, None), (None, None, BASE[2] - 0.022))
refit("RangeHood_north/Body", (None, 2.375, None), (None, None, None))
refit("RangeHood_north/UpperBox", (None, 2.40, None), (None, None, None))
box("plinth", PLINTH[0] + 0.001, PLINTH[1], yf + 0.01, yb, BASE[2] - 0.022, BASE[2], inox)
box("end_left", PLINTH[0] - 0.004, PLINTH[0] + 0.001, 1.977, yb, BASE[2] - 0.022, 0.866, inox, 0.001)
JETS = [(0.077, 2 * math.pi * k / 14) for k in range(14)] + [(0.026, 2 * math.pi * k / 6) for k in range(6)]


def glow(name, color, gain, opacity):
    g = material(name, (0, 0, 0), 1.0)
    sh = UsdShade.Shader(stage.GetPrimAtPath(f"/World/Looks/{name}/S"))
    sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[c * gain for c in color]))
    sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    return g


blue = glow("gas_blue", (0.08, 0.30, 1.0), 14.0, 0.45)
cone, cone_f = lathe([(0.0045 * (1 - u**1.6) + 1e-5, 0.030 * u - 0.006) for u in np.linspace(0, 1, 8)], 12)
jets = []
for k, (r, th) in enumerate(JETS):
    x = UsdGeom.Xform.Define(stage, f"/World/Cell/burner/jet{k}")
    x.AddTranslateOp().Set(Gf.Vec3d(r * math.cos(th), r * math.sin(th), 0))
    jets.append(x.AddScaleOp())
    mesh(f"/World/Cell/burner/jet{k}/c", cone, cone_f, blue)


base_w = np.array(BASE)

# ---- light: warm key from the camera side, cool rim from behind (hidden from the camera), and the fire itself
for name, p, tgt, inten, col, size in (("key", (1.7, -1.5, 1.6), (0.8, 0, 0.35), 5200, (1.0, 0.90, 0.78), 0.8),
                                       ("fill", (-0.4, -1.8, 1.3), (0.6, 0, 0.1), 2400, (0.85, 0.92, 1.0), 0.9),
                                       ("rimlight", (0.95, 0.215, 0.99), (0.85, -0.03, 0.4), 2600, (0.92, 0.95, 1.0), 0.3)):
    L = UsdLux.RectLight.Define(stage, f"/World/Cell/{name}")
    L.CreateWidthAttr(size)
    L.CreateHeightAttr(size)
    L.CreateIntensityAttr(inten)
    L.CreateColorAttr(Gf.Vec3f(*col))
    look_at = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*p), Gf.Vec3d(*tgt), Gf.Vec3d(0, 0, 1)).GetInverse()
    L.AddTransformOp().Set(look_at)
    L.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
flicker = []
for k in range(3):
    L = UsdLux.SphereLight.Define(stage, f"/World/Cell/firelight{k}")
    L.CreateRadiusAttr(0.02)
    L.CreateColorAttr(Gf.Vec3f(1.0, 0.48, 0.16))
    L.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
    flicker.append((L.AddTranslateOp(), L.CreateIntensityAttr(0.0)))
for q in stage.Traverse():  # the kitchen's own sun and ceiling lights: dimmed for the mood
    if str(q.GetPath()).startswith("/World/Kitchen") and q.HasAPI(UsdLux.LightAPI):
        L = UsdLux.LightAPI(q)
        i0 = L.GetIntensityAttr().Get()
        L.GetIntensityAttr().Set(i0 * args.ambient)

now = {}  # what fire() needs to know about the current pose


def quat_nlerp(a, b, t):
    b = np.where((a * b).sum(-1, keepdims=True) < 0, -b, b)
    q = a * (1 - t) + b * t
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def pose(t):
    f = min(max(t * FPS, 0), len(Q) - 1.001)
    i, s = int(f), f - int(f)
    d.qpos[arm.qa] = Q[i] * (1 - s) + Q[i + 1] * s
    mujoco.mj_kinematics(m, d)
    for g, op in links:
        R3 = d.geom_xmat[g].reshape(3, 3)
        op.Set(Gf.Matrix4d(*[*R3[:, 0], 0, *R3[:, 1], 0, *R3[:, 2], 0, *d.geom_xpos[g], 1]))
    p, R3 = arm.pose()
    wok_op.Set(Gf.Matrix4d(*[*R3[:, 0], 0, *R3[:, 1], 0, *R3[:, 2], 0, *p, 1]))
    now.update(t=t, bowl=p + R3 @ [0, 0, WOK_R] + base_w)
    for k, op in enumerate(jets):
        h = 1 + 0.25 * math.sin(41 * t + 2.4 * k) + 0.15 * math.sin(67 * t + 5.1 * k)
        op.Set(Gf.Vec3f(1, 1, h))
    for k, (op, inten) in enumerate(flicker):
        op.Set(Gf.Vec3d(bx + 0.05 * math.cos(2.1 * k + 9 * t), by + 0.05 * math.sin(2.1 * k + 7 * t), bz + 0.05 + 0.012 * k))
        n = 1 + 0.22 * math.sin(23 * t + 2 * k) + 0.16 * math.sin(37 * t + 1.3 * k) + 0.1 * math.sin(71 * t + k)
        inten.Set(args.firelight * n)
    pos_attr.Set(Vt.Vec3fArray.FromNumpy((X[i] * (1 - s) + X[i + 1] * s).astype(np.float32)))
    q = quat_nlerp(R[i], R[i + 1], s)
    ori_attr.Set(Vt.QuathArray.FromNumpy(q.astype(np.float16)))


off = np.array(BASE)
anns, depths = {}, {}
for v in args.view:
    eye, look, focal = VIEWS[v]
    cam = rep.create.camera(position=tuple(np.array(eye) + off), look_at=tuple(np.array(look) + off), focal_length=focal,
                            clipping_range=(0.05, 50.0))
    anns[v] = rep.AnnotatorRegistry.get_annotator("rgb")
    rp = rep.create.render_product(cam, tuple(args.size))
    anns[v].attach(rp)
    depths[v] = rep.AnnotatorRegistry.get_annotator("distance_to_camera")
    depths[v].attach(rp)
st = carb.settings.get_settings()
st.set("/omni/replicator/captureOnPlay", False)
if args.spp:
    st.set("/rtx/pathtracing/spp", args.spp)
    st.set("/rtx/pathtracing/totalSpp", args.spp)
    st.set("/rtx/pathtracing/optixDenoiser/enabled", True)
st.set("/rtx/post/motionblur/enabled", False)


st.set("/rtx/raytracing/fractionalCutoutOpacity", True)


@wp.kernel
def flame(rgb: wp.array2d(dtype=wp.vec3), depth: wp.array2d(dtype=float), ox: int, oy: int, eye: wp.vec3, fwd: wp.vec3,
          right: wp.vec3, up: wp.vec3, f: float, cx: float, cy: float, b: wp.vec3, bowl: wp.vec3, t: float):
    """Emission of a turbulent gas flame along the pixel's ray, stopped by the scene's depth. No smoke, so purely additive."""
    i, j = wp.tid()
    d = wp.normalize(fwd * f + right * (float(j + ox) + 0.5 - cx) - up * (float(i + oy) + 0.5 - cy))
    lo = b + wp.vec3(-0.26, -0.26, -0.01)  # the box around the flames
    hi = b + wp.vec3(0.26, 0.26, 0.40)
    t0 = float(0.0)
    t1 = float(wp.min(depth[i, j], 100.0))
    for k in range(3):
        a0 = (lo[k] - eye[k]) / d[k]
        a1 = (hi[k] - eye[k]) / d[k]
        t0 = wp.max(t0, wp.min(a0, a1))
        t1 = wp.min(t1, wp.max(a0, a1))
    if t1 <= t0:
        return
    n = 72
    h = (t1 - t0) / float(n)
    rng = wp.rand_init(11)
    col = wp.vec3(0.0, 0.0, 0.0)
    R = 0.2205
    jit = wp.randf(wp.rand_init(i * 7919 + j))
    for m in range(n):
        p = eye + d * (t0 + (float(m) + jit) * h)
        q = p - b
        c = p - bowl
        s = wp.length(c) - R  # distance outside the bowl's sphere
        if s < 0.0:
            continue
        z = q[2]
        if z < 0.0:
            continue
        gap = wp.max(bowl[2] - R - b[2], 0.03)  # burner to bowl bottom
        r = wp.sqrt(q[0] * q[0] + q[1] * q[1])
        th = wp.atan2(q[1], q[0])
        # rising turbulence, stretched along the flow
        tn = 0.75 * wp.noise(rng, wp.vec4(q[0] * 22.0, q[1] * 22.0, z * 9.0 - t * 14.0, t * 1.7))
        tn = tn + 0.45 * wp.noise(rng, wp.vec4(q[0] * 55.0, q[1] * 55.0, z * 22.0 - t * 34.0, t * 3.1))
        # free flames: a ring of tongues leaning inwards, each with its own height
        jet = 0.5 + 0.5 * wp.cos(14.0 * th + 2.0 * tn)
        reach = 0.27 * (0.75 + 0.25 * jet + 0.9 * tn)
        u = (r - (0.074 - 0.10 * z + 0.05 * tn)) / (0.016 + 0.07 * z)
        a = wp.exp(-u * u) * (0.45 + 0.55 * jet) * wp.clamp((reach - z) / 0.10, 0.0, 1.0)
        a = a + 0.5 * wp.exp(-(r * r) / 0.0011) * wp.clamp((0.75 * reach - z) / 0.08, 0.0, 1.0)
        # flames that hit the bowl spread out along its underside
        if c[2] < 0.0:
            side = wp.sqrt(c[0] * c[0] + c[1] * c[1])
            hug = wp.exp(-s * s / 0.00028) * wp.clamp((0.30 - gap) / 0.12, 0.0, 1.0)
            rr = 0.165 + 0.10 * tn + 0.02 * wp.cos(9.0 * th + 3.0 * tn)
            lick = 0.55 + 0.45 * wp.cos(11.0 * th + 5.0 * tn)
            a = a + 0.9 * hug * lick * wp.clamp((rr - side) / 0.06, 0.0, 1.0)
        a = wp.max(a * (1.0 + 1.3 * tn) - 0.10, 0.0)
        hot = wp.clamp(a * 1.1, 0.0, 1.0)
        orange = wp.vec3(1.0, 0.25 + 0.30 * hot, 0.03 + 0.12 * hot)
        blue = wp.vec3(0.06, 0.22, 1.0)
        k2 = wp.clamp((z - 0.012 - 0.03 * jet) / 0.05, 0.0, 1.0)
        col = col + (blue * ((1.0 - k2) * 0.55) + orange * k2) * (a * h)
    rgb[i, j] = col


def fire(img, dep, view):
    """Add the flames (a function of the time set by pose()) and their bloom to a rendered frame."""
    eye, look, focal = (np.array(x, float) for x in VIEWS[view])
    eye, look = eye + base_w, look + base_w
    fw = (look - eye) / np.linalg.norm(look - eye)
    rt = np.cross(fw, [0, 0, 1.0])
    rt /= np.linalg.norm(rt)
    up = np.cross(rt, fw)
    H, W = img.shape[:2]
    f = W * float(focal) / 20.955  # Replicator's default horizontal aperture
    b = base_w + BURNER
    c = np.array([b + [x, y, z] for x in (-0.26, 0.26) for y in (-0.26, 0.26) for z in (0, 0.40)]) - eye
    px, py = W / 2 + f * (c @ rt) / (c @ fw), H / 2 - f * (c @ up) / (c @ fw)
    x0, x1, y0, y1 = (int(np.clip(v, 0, n)) for v, n in ((px.min(), W), (px.max(), W), (py.min(), H), (py.max(), H)))
    out = wp.zeros((y1 - y0, x1 - x0), dtype=wp.vec3, device="cuda:0")
    dz = np.ascontiguousarray(np.where(np.isfinite(dep), dep, 100.0)[y0:y1, x0:x1].astype(np.float32))
    wp.launch(flame, out.shape, [out, wp.array(dz, dtype=float, device="cuda:0"), x0, y0, wp.vec3(*eye), wp.vec3(*fw), wp.vec3(*rt),
                                 wp.vec3(*up), f, W / 2, H / 2, wp.vec3(*b), wp.vec3(*now["bowl"]), now["t"]], device="cuda:0")
    pad = 100
    e = np.pad(out.numpy() * args.fire, ((pad, pad), (pad, pad), (0, 0)))
    bloom = np.stack([np.asarray(Image.fromarray(gaussian_filter(e[::4, ::4, k], 9)).resize(e.shape[1::-1], Image.BILINEAR)) for k in range(3)], -1)
    e = e + 0.35 * bloom
    Y0, X0 = y0 - pad, x0 - pad
    ys, xs = slice(max(Y0, 0), min(Y0 + e.shape[0], H)), slice(max(X0, 0), min(X0 + e.shape[1], W))
    e = e[ys.start - Y0:ys.stop - Y0, xs.start - X0:xs.stop - X0]
    o = img.copy()
    lin = (o[ys, xs] / 255.0) ** 2.2
    o[ys, xs] = (255 * (1 - (1 - lin) * np.exp(-e)) ** (1 / 2.2)).astype(np.uint8)  # soft shoulder instead of clipping
    return o


def frame(sub=1, view=None):
    rep.orchestrator.step(rt_subframes=sub, pause_timeline=False)
    v = view or args.view[0]
    im = anns[v].get_data()[..., :3]
    return im if args.no_fire else fire(im, depths[v].get_data().reshape(im.shape[:2]), v)


pose(args.start)
for _ in range(40):
    app.update()
for k in range(60):  # the first frames come back black while shaders and textures load
    rep.orchestrator.step(rt_subframes=16, pause_timeline=False)
    im = anns[args.view[0]].get_data()
    if im.size and im[..., :3].mean() > 1.0:
        break
    app.update()
print("ready", flush=True)
if args.still is not None:
    for t in args.still:
        pose(t)
        for v in args.view:
            Image.fromarray(np.ascontiguousarray(frame(24, v))).save(f"{args.out}_{v}_{t:g}.png")
        print("still", t, flush=True)
else:
    p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                          f"{args.size[0]}x{args.size[1]}", "-r", str(args.fps), "-i", "-", "-c:v", "libx264", "-crf", "16", "-preset", "medium",
                          "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.out], stdin=subprocess.PIPE)
    frame(24)
    n, t0 = round((args.end - args.start) * args.fps * args.slow), time.time()
    for k in range(n):
        pose(args.start + k / args.fps / args.slow)
        p.stdin.write(np.ascontiguousarray(frame(args.subframes)).tobytes())
        if k % 30 == 0:
            print(f"frame {k}/{n} {time.time() - t0:.0f}s", flush=True)
    p.stdin.close()
    p.wait()
    print("wrote", args.out, flush=True)
app.close()
