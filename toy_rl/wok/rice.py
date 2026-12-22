"""Rice in a wok, grain by grain: a discrete-element (DEM) simulation on the GPU with Warp.

Each grain is a rigid clump of three overlapping spheres (9 x 4 mm, 0.1 g, about a cooked medium grain) with its own
rotation. Contacts are damped springs with Coulomb friction and a little cohesion (cooked rice is sticky). The wok is an
exact spherical bowl moved by the arm. Many woks run side by side in one batch; forces are summed per grain in a fixed
order, so a run repeats exactly.
"""

from __future__ import annotations

import numpy as np
import warp as wp

R_S = 0.0020  # sphere radius [m]
ARM = 0.0025  # offset of the outer spheres along the grain's axis
GRAIN_MASS = 1.05e-4
RIM_R, DEPTH = 0.18, 0.095  # 36 cm wok, 9.5 cm deep
WOK_R = (RIM_R**2 + DEPTH**2) / (2 * DEPTH)  # radius of the spherical bowl
DT = 1.6e-4
KN = 250.0
SPACING = 3.0  # distance between batched woks in the hash grid

_cyl_l = 2 * ARM
I_AX = 0.5 * GRAIN_MASS * R_S**2
I_TR = GRAIN_MASS * (3 * R_S**2 + (_cyl_l + R_S) ** 2) / 12.0


@wp.struct
class Wok:
    p: wp.vec3  # centre of the bowl's bottom
    q: wp.quat
    v: wp.vec3
    w: wp.vec3


@wp.func
def contact(n: wp.vec3, pen: float, vrel: wp.vec3, mu: float, coh: float, cn: float):
    """Force on us. n points towards us, vrel = our velocity minus theirs."""
    vn = wp.dot(vrel, n)
    fn = wp.max(KN * pen - cn * vn, 0.0)
    vt = vrel - n * vn
    s = wp.length(vt)
    f = n * (fn - coh)
    if s > 1.0e-6:
        f -= vt * (wp.min(mu * fn, 0.12 * s) / s)
    return f


@wp.kernel
def spheres(x: wp.array(dtype=wp.vec3), q: wp.array(dtype=wp.quat), v: wp.array(dtype=wp.vec3),
            w: wp.array(dtype=wp.vec3), n_grain: int, sp: wp.array(dtype=wp.vec3), sv: wp.array(dtype=wp.vec3),
            gp: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    g = i // 3
    r = wp.quat_rotate(q[g], wp.vec3(float(i % 3 - 1) * ARM, 0.0, 0.0))
    sp[i] = x[g] + r
    sv[i] = v[g] + wp.cross(w[g], r)
    # positions stay local to each wok (float32 precision); only the neighbour grid sees the woks spread out
    gp[i] = sp[i] + wp.vec3(float(g // n_grain) * SPACING, 0.0, 0.0)


@wp.kernel
def step(grid: wp.uint64, gp: wp.array(dtype=wp.vec3), sp: wp.array(dtype=wp.vec3), sv: wp.array(dtype=wp.vec3), wok0: wp.array(dtype=Wok),
         frac: float, n_grain: int, mu_g: wp.array(dtype=float), mu_w: wp.array(dtype=float),
         coh: wp.array(dtype=float), floor_z: float, x: wp.array(dtype=wp.vec3), q: wp.array(dtype=wp.quat),
         v: wp.array(dtype=wp.vec3), w: wp.array(dtype=wp.vec3), touch: wp.array(dtype=wp.int32)):
    g = wp.tid()
    e = g // n_grain
    W = wok0[e]
    wq = wp.normalize(W.q + wp.quat(W.w[0], W.w[1], W.w[2], 0.0) * W.q * (0.5 * frac))
    wp_ = W.p + W.v * frac
    F = wp.vec3(0.0, 0.0, -9.81 * GRAIN_MASS)
    T = wp.vec3(0.0, 0.0, 0.0)
    cn = 0.9 * wp.sqrt(KN * GRAIN_MASS * 0.5)
    hit = 0
    for k in range(3):
        i = 3 * g + k
        p = wp.vec3(sp[i])
        u = wp.vec3(sv[i])
        f = wp.vec3(0.0, 0.0, 0.0)
        near = wp.hash_grid_query(grid, gp[i], 2.0 * R_S + 0.002)
        j = int(0)
        while wp.hash_grid_query_next(near, j):
            if j // 3 == g:
                continue
            d = p - sp[j]
            l2 = wp.dot(d, d)
            if l2 < 4.0 * R_S * R_S and l2 > 1.0e-14:
                l = wp.sqrt(l2)
                f += contact(d / l, 2.0 * R_S - l, u - sv[j], mu_g[e], coh[e], cn)
        # wok: a thin spherical shell, cut off at the rim plane
        loc = wp.quat_rotate_inv(wq, p - wp_)
        c = loc - wp.vec3(0.0, 0.0, WOK_R)
        l = wp.length(c)
        gap = WOK_R - l  # > 0 inside the bowl
        if loc[2] < DEPTH and wp.abs(gap) < R_S and l > 1.0e-6:
            nl = c / l
            if gap >= 0.0:
                nl = -nl
            n = wp.quat_rotate(wq, nl)
            uw = W.v + wp.cross(W.w, p - wp_)
            f += contact(n, R_S - wp.abs(gap), u - uw, mu_w[e], coh[e], cn)
            hit = 1
        if p[2] < floor_z + R_S:
            f += contact(wp.vec3(0.0, 0.0, 1.0), floor_z + R_S - p[2], u, 0.6, 0.0, cn)
        F += f
        T += wp.cross(p - x[g], f)
    touch[g] = hit
    vn = v[g] + F * (DT / GRAIN_MASS)
    # rotation in the body frame (axisymmetric about x)
    wb = wp.quat_rotate_inv(q[g], w[g])
    tb = wp.quat_rotate_inv(q[g], T)
    gy = wp.vec3(0.0, (I_TR - I_AX) * wb[2] * wb[0], (I_AX - I_TR) * wb[0] * wb[1])
    wb = wb + wp.vec3(tb[0] / I_AX, (tb[1] + gy[1]) / I_TR, (tb[2] + gy[2]) / I_TR) * DT
    wb = wb * (1.0 - 2.0 * DT)
    s = wp.length(wb)
    if s > 600.0:
        wb = wb * (600.0 / s)
    wn = wp.quat_rotate(q[g], wb)
    v[g] = vn
    w[g] = wn
    x[g] = x[g] + vn * DT
    q[g] = wp.normalize(q[g] + wp.quat(wn[0], wn[1], wn[2], 0.0) * q[g] * (0.5 * DT))


class Rice:
    def __init__(self, n_env: int, n_grain: int, floor_z: float = -0.9, device="cuda:0"):
        self.E, self.G, self.dev, self.floor_z = n_env, n_grain, device, floor_z
        N = n_env * n_grain
        with wp.ScopedDevice(device):
            self.x, self.v, self.w = (wp.zeros(N, dtype=wp.vec3) for _ in range(3))
            self.q = wp.zeros(N, dtype=wp.quat)
            self.sp, self.sv, self.gp = (wp.zeros(3 * N, dtype=wp.vec3) for _ in range(3))
            self.touch = wp.zeros(N, dtype=wp.int32)
            self.wok = wp.zeros(n_env, dtype=Wok)
            self.mu_g, self.mu_w, self.coh = (wp.zeros(n_env, dtype=float) for _ in range(3))
            self.grid = wp.HashGrid(256, 128, 128)

    def set_params(self, mu_g, mu_w, coh_weights):
        self.mu_g.assign(np.asarray(mu_g, np.float32))
        self.mu_w.assign(np.asarray(mu_w, np.float32))
        self.coh.assign(np.asarray(coh_weights, np.float32) * GRAIN_MASS * 9.81)

    def set_state(self, x, q, v=None, w=None):
        """x: (E, G, 3) in each wok's own world frame."""
        x = np.array(x, np.float32).reshape(-1, 3)
        self.x.assign(x)
        self.q.assign(np.asarray(q, np.float32).reshape(-1, 4))
        zero = np.zeros_like(x)
        self.v.assign(zero if v is None else np.asarray(v, np.float32).reshape(-1, 3))
        self.w.assign(zero if w is None else np.asarray(w, np.float32).reshape(-1, 3))

    def advance(self, wok_p, wok_q, wok_v, wok_w, n_sub: int):
        """Advance n_sub steps with each wok starting at (p, q[xyzw]) and moving at constant (v, w)."""
        a = np.zeros(self.E, dtype=self.wok.dtype.numpy_dtype())
        a["p"], a["q"], a["v"], a["w"] = wok_p, wok_q, wok_v, wok_w
        self.wok.assign(a)
        for k in range(n_sub):
            wp.launch(spheres, 3 * self.E * self.G, [self.x, self.q, self.v, self.w, self.G],
                      [self.sp, self.sv, self.gp], device=self.dev)
            if k % 8 == 0:
                self.grid.build(self.gp, 2.0 * R_S + 0.002)
            wp.launch(step, self.E * self.G,
                      [self.grid.id, self.gp, self.sp, self.sv, self.wok, k * DT, self.G, self.mu_g, self.mu_w, self.coh,
                       self.floor_z], [self.x, self.q, self.v, self.w, self.touch], device=self.dev)

    def positions(self):
        return self.x.numpy().reshape(self.E, self.G, 3)


def pile(rng, n):
    """Loose cloud of grains above the bowl, to be settled."""
    s = 0.0072
    pts, z = [], 0.02
    while len(pts) < n:
        c = np.arange(-0.10, 0.10, s)
        X, Y = np.meshgrid(c, c)
        keep = X**2 + Y**2 < 0.095**2
        lay = np.c_[X[keep], Y[keep], np.full(keep.sum(), z + 0.012)]
        pts += list(lay + rng.uniform(-0.0004, 0.0004, lay.shape))
        z += s
    q = rng.normal(size=(n, 4))
    return np.array(pts[:n]), q / np.linalg.norm(q, axis=1, keepdims=True)
