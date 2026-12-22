"""The wok-tossing task: several woks of rice at once, one controller each, judged grain by grain."""

from __future__ import annotations

import numpy as np

from toy_rl.wok.arm import CTRL_DT, Arm
from toy_rl.wok.rice import DEPTH, DT, GRAIN_MASS, RIM_R, Rice, pile

SENSE_DELAY = 3  # control ticks (24 ms)
# A chef's toss: grains leave over the far half of the rim moving back towards the robot, and land nearer the handle.
FAR_X, BACK_V, TRAVEL, SHARE = 0.07, 0.15, 0.08, 0.30  # [m], [m/s], [m], share of the grains that must do it together
WINDOW = 0.35  # s
BURNER_Z = 0.20  # the bowl's bottom must stay above the burner
MIN_TOSSES = 10


def mat2quat(R):
    """xyzw quaternion of a rotation matrix."""
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(R).as_quat()


class WokEnv:
    def __init__(self, n_env: int, n_grain: int = 3000, device="cuda:0"):
        self.E, self.G = n_env, n_grain
        self.rice = Rice(n_env, n_grain, device=device)
        self.arms = [Arm(n_grain * GRAIN_MASS) for _ in range(n_env)]
        self.home = self.arms[0].home

    def reset(self, seeds):
        """Each seed sets the rice's friction, stickiness and starting pile."""
        self.rng = [np.random.default_rng(s) for s in seeds]
        self.params = [dict(mu_grain=r.uniform(0.35, 0.65), mu_wok=r.uniform(0.12, 0.30), cohesion=r.uniform(0.0, 1.0))
                       for r in self.rng]
        self.rice.set_params([p["mu_grain"] for p in self.params], [p["mu_wok"] for p in self.params],
                             [p["cohesion"] for p in self.params])
        for a in self.arms:
            a.reset()
        poses = [a.pose() for a in self.arms]
        P = [pile(r, self.G) for r in self.rng]
        self.rice.set_state(np.stack([p + pose[0] for (p, _), pose in zip(P, poses)]), np.stack([q for _, q in P]))
        self.tick = 0
        z = np.zeros((self.E, 3))
        wp_, wq = np.stack([p for p, _ in poses]), np.stack([mat2quat(R) for _, R in poses])
        for _ in range(75):  # settle for 0.6 s
            self.rice.advance(wp_, wq, z, z, round(CTRL_DT / DT))
        self.tosses, self.last_toss = np.zeros(self.E, int), np.full(self.E, -1.0)
        self.up = np.zeros((self.E, self.G), bool)
        self.x_up, self.good = np.zeros((self.E, self.G)), np.zeros((self.E, self.G), bool)
        self.landed = [[] for _ in range(self.E)]  # (time, number, summed travel) of grains that just came back
        self.top = np.zeros(self.E)
        self.fail = [None] * self.E
        self.toss_log = [[] for _ in range(self.E)]
        self.lost_at = np.full((self.E, self.G), np.nan)
        self.lost_dir = [[] for _ in range(self.E)]
        self._measure()
        self.buf = [self.seen] * (SENSE_DELAY + 1)
        return self.obs()

    def _measure(self):
        X = self.rice.positions()
        self.X, V = X, self.rice.v.numpy().reshape(self.E, self.G, 3)
        self.seen = []
        self.above = np.zeros(self.E)
        t = self.tick * CTRL_DT
        for e, a in enumerate(self.arms):
            p, R = a.pose()
            loc = (X[e] - p) @ R
            r = np.hypot(loc[:, 0], loc[:, 1])
            # lost for good: under the bowl, or well outside and below the rim
            out = (loc[:, 2] < -0.02) | ((r > RIM_R + 0.01) & (loc[:, 2] < DEPTH - 0.02))
            new = out & np.isnan(self.lost_at[e])
            self.lost_at[e, new] = t
            for x, y in loc[new, :2]:
                self.lost_dir[e].append((round(t, 2), "far" if x > abs(y) else "near" if -x > abs(y) else "left" if y > 0 else "right"))
            inside = np.isnan(self.lost_at[e])
            up = loc[:, 2] > DEPTH
            self.above[e] = (up & inside).sum() / self.G
            rise, fall = up & ~self.up[e] & inside, ~up & self.up[e] & inside
            self.x_up[e, rise] = loc[rise, 0]
            self.good[e, rise] = (loc[rise, 0] > FAR_X) & (V[e, rise, 0] < -BACK_V)
            trav = self.x_up[e] - loc[:, 0]
            back = fall & self.good[e] & (trav > TRAVEL)
            self.up[e] = up
            if inside.any():
                self.top[e] = max(self.top[e], float(np.percentile(loc[inside, 2], 95)) - DEPTH)
            self.landed[e] = [x for x in self.landed[e] if x[0] > t - WINDOW]
            if back.any() and t > self.last_toss[e] + WINDOW:
                self.landed[e].append((t, int(back.sum()), float(trav[back].sum())))
            n = sum(x[1] for x in self.landed[e])
            if n >= SHARE * self.G and not up_soon(up, inside, self.good[e], self.G):
                self.tosses[e] += 1
                self.last_toss[e] = t
                self.toss_log[e].append(dict(t=round(t, 2), share=round(n / self.G, 2), travel_cm=round(100 * sum(x[2] for x in self.landed[e]) / n, 1),
                                             height_cm=round(100 * float(self.top[e]), 1)))
                self.landed[e], self.top[e] = [], 0.0
            if p[2] < BURNER_Z and self.fail[e] is None:
                self.fail[e] = f"the wok hit the burner at t = {t:.2f} s"
            c = loc[inside].mean(0) if inside.any() else np.zeros(3)
            self.seen.append(dict(rice_centre=c, rice_in_air=float(self.above[e]),
                                  rice_curling=float((up & inside & self.good[e]).sum() / self.G),
                                  rice_top=float(np.percentile(loc[inside, 2], 98)) if inside.any() else 0.0,
                                  grains_out=int((~inside).sum())))

    def obs(self):
        return [dict(t=self.tick * CTRL_DT, q=a.q, qd=a.qd, tosses=int(self.tosses[e]), **self.buf[0][e])
                for e, a in enumerate(self.arms)]

    def step(self, targets):
        p0 = [a.pose() for a in self.arms]
        for a, tgt in zip(self.arms, targets):
            a.step(tgt)
        p1 = [a.pose() for a in self.arms]
        v = np.stack([(b[0] - a[0]) / CTRL_DT for a, b in zip(p0, p1)])
        w = np.stack([_logm(b[1] @ a[1].T) / CTRL_DT for a, b in zip(p0, p1)])
        self.rice.advance(np.stack([a[0] for a in p0]), np.stack([mat2quat(a[1]) for a in p0]), v, w, round(CTRL_DT / DT))
        self.tick += 1
        self._measure()
        self.buf = self.buf[1:] + [self.seen]
        return self.obs()

    def result(self):
        lost = (~np.isnan(self.lost_at)).sum(1)
        return [dict(grains=self.G, outside=int(lost[e]), inside=int(self.G - lost[e]), tosses=int(self.tosses[e]), hit_burner=self.fail[e])
                for e in range(self.E)]


def up_soon(up, inside, good, G):
    """More of this toss is still in the air: wait, so that a toss is counted once and whole."""
    return (up & inside & good).sum() > 0.05 * G


def _logm(R):
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(R).as_rotvec()
