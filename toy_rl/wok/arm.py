"""UR12e (Menagerie UR10e model, same kinematics) holding a wok by its handle: servo, limits and kinematics."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

from toy_rl.wok.rice import DEPTH, RIM_R

UR_XML = Path(__file__).resolve().parents[2] / "third_party" / "ur10e" / "ur10e.xml"
JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
Q_SPEED = np.array([2.094, 2.094, 3.142, 3.142, 3.142, 3.142])  # rad/s, UR12e joint speed limits
Q_TORQUE = np.array([330.0, 330.0, 150.0, 56.0, 56.0, 56.0])  # N m
KP = np.array([12000.0, 12000.0, 8000.0, 2500.0, 2500.0, 1500.0])
KD = np.array([600.0, 600.0, 300.0, 60.0, 60.0, 30.0])
CTRL_DT, PHYS_DT = 0.008, 0.001
HANDLE = 0.17  # flange to rim
WOK_MASS = 1.1
HOME_POS = np.array([0.85, 0.0, 0.30])  # bottom of the bowl, in the robot's base frame
HOME_Q0 = np.array([2.679, -1.715, 2.414, -0.700, 1.108, 0.0])


class Arm:
    def __init__(self, rice_mass: float = 0.0):
        s = mujoco.MjSpec.from_file(str(UR_XML))
        s.option.timestep = PHYS_DT
        for a in list(s.actuators):
            s.delete(a)
        for k in list(s.keys):
            s.delete(k)
        for g in s.geoms:
            g.contype = g.conaffinity = 0
        q = np.zeros(4)  # wok axes in the wrist frame: x out along the handle, y sideways, z up out of the bowl
        mujoco.mju_mat2Quat(q, np.array([[0, 1.0, 0], [1.0, 0, 0], [0, 0, -1.0]]).T.flatten())
        wok = s.body("wrist_3_link").add_body(name="wok", pos=[0, 0.1 + HANDLE + RIM_R, DEPTH - 0.01], quat=q)
        m = WOK_MASS + rice_mass  # the rice loads the arm as a lump; individual grains do not push back
        wok.mass, wok.ipos = m, [-0.03, 0, 0.04]
        wok.inertia, wok.explicitinertial = [0.010 * m, 0.010 * m, 0.018 * m], True
        wok.add_site(name="wok")
        self.m = s.compile()
        self.d = mujoco.MjData(self.m)
        jid = [self.m.joint(j).id for j in JOINTS]
        self.qa, self.va = self.m.jnt_qposadr[jid], self.m.jnt_dofadr[jid]
        self.site = self.m.site("wok").id
        self.k = mujoco.MjData(self.m)  # scratch data for kinematics
        self.home = self.ik(HOME_POS, np.eye(3), HOME_Q0, iters=400)
        self.reset()

    # ---- kinematics ----------------------------------------------------------------------------------------------
    def fk(self, q):
        """Wok pose for joint angles q: (position of the bowl's bottom, 3x3 rotation)."""
        self.k.qpos[self.qa] = q
        mujoco.mj_kinematics(self.m, self.k)
        return self.k.site_xpos[self.site].copy(), self.k.site_xmat[self.site].reshape(3, 3).copy()

    def jac(self, q):
        """6x6 Jacobian: joint speeds -> (linear, angular) velocity of the wok frame."""
        self.fk(q)
        mujoco.mj_comPos(self.m, self.k)
        J = np.zeros((6, self.m.nv))
        mujoco.mj_jacSite(self.m, self.k, J[:3], J[3:], self.site)
        return J[:, self.va]

    def ik(self, pos, R, q0, iters: int = 6):
        """Joint angles that put the wok at (pos, R), starting from q0 (damped least squares)."""
        q = np.array(q0, float)
        for _ in range(iters):
            p, Rc = self.fk(q)
            e = np.r_[np.asarray(pos) - p, 0.5 * sum(np.cross(Rc[:, i], np.asarray(R)[:, i]) for i in range(3))]
            if np.abs(e).max() < 1e-5:
                break
            J = self.jac(q)
            q = q + np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-5 * np.eye(6), e), -0.2, 0.2)
        return q

    # ---- dynamics ------------------------------------------------------------------------------------------------
    def reset(self):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.qa] = self.home
        self.cmd = self.home.copy()
        mujoco.mj_forward(self.m, self.d)

    @property
    def q(self):
        return self.d.qpos[self.qa].copy()

    @property
    def qd(self):
        return self.d.qvel[self.va].copy()

    def pose(self):
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def step(self, target):
        """One 8 ms tick towards joint targets, within the speed and torque limits."""
        dq = np.clip(np.asarray(target, float) - self.cmd, -Q_SPEED * CTRL_DT, Q_SPEED * CTRL_DT)
        n = round(CTRL_DT / PHYS_DT)
        for k in range(n):
            tau = KP * (self.cmd + dq * (k + 1) / n - self.d.qpos[self.qa]) + KD * (dq / CTRL_DT - self.d.qvel[self.va])
            self.d.qfrc_applied[self.va] = np.clip(tau + self.d.qfrc_bias[self.va], -Q_TORQUE, Q_TORQUE)
            mujoco.mj_step(self.m, self.d)
        self.cmd = self.cmd + dq
        mujoco.mj_kinematics(self.m, self.d)


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
