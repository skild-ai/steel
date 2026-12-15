# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""The Reachy Mini Stewart head of ``loop_reachy_mini``: model table, gaze path and inverse kinematics.

``mech.npz`` is the mechanism table the parallel-platform study (row ``reachy_mini_stewart``, job prefix ``mpl_rm_``)
extracted from the vendor MJCF shipped next to it (``reachy_mini_a853d39.xml``, pollen-robotics/reachy_mini@a853d39,
Apache-2.0, see LICENSE.reachy_mini): geoms, meshes, cameras and actuators dropped; the body yaw joint and both antenna
joints welded (the antennas' mass merged into the head); parsed with Newton ``add_mjcf(collapse_fixed_joints=True)``;
the pose projected onto the constraint manifold in float64 (CAD closure gaps of 0.2-0.5 um closed to 4e-17 m). It
holds per body the pose, mass, COM and inertia, and per joint the kind, parent, child, world anchor, axis and whether
it closes a loop, plus the MJCF ``head`` site. It is shipped as is so that the simulated model is the study's to the
bit; the extraction needs scipy and the vendor file, which the example does not.
"""

from __future__ import annotations

import math
import os

import numpy as np

MECH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mech.npz")
KE = 10.0  # [N m/rad] crank PD: the MJCF perfect_actuator class's position kp
KD = 0.25  # [N m s/rad] its kv 0.1 plus the class's joint damping 0.15, on the rate error
ARMATURE = 0.001  # [kg m^2] the class's crank rotor armature, folded into each crank's inertia
CRANKS = [f"stewart_{i}" for i in range(1, 7)]


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _smooth(t: float, t0: float, t1: float) -> float:
    if t <= t0:
        return 0.0
    if t >= t1:
        return 1.0
    x = (t - t0) / (t1 - t0)
    return x * x * (3 - 2 * x)


def _dsmooth(t: float, t0: float, t1: float) -> float:
    if t <= t0 or t >= t1:
        return 0.0
    x = (t - t0) / (t1 - t0)
    return 6 * x * (1 - x) / (t1 - t0)


def _envelope(t: float, t0: float, t1: float, ramp: float) -> tuple[float, float]:
    """Smoothstep envelope and its rate: rises over [t0, t0 + ramp], falls over [t1 - ramp, t1]."""
    up, down = _smooth(t, t0, t0 + ramp), 1 - _smooth(t, t1 - ramp, t1)
    return up * down, _dsmooth(t, t0, t0 + ramp) * down - up * _dsmooth(t, t1 - ramp, t1)


def gaze(t: float) -> tuple[float, float, float, float]:
    """Yaw, pitch [rad] of the head about its pivot and their rates [rad/s]: 0.5 s hold; nod 15 deg at 1 Hz (0.5-2.5 s);
    shake 20 deg at 1.5 Hz (2.5-4.5 s); figure-eight look-around, yaw 30 deg x pitch 10 deg over 4 s (4.5-8.5 s);
    0.5 s hold. Each segment fades in and out over 0.25 s (0.5 s for the look-around)."""
    d = math.radians
    yaw = pitch = dyaw = dpitch = 0.0
    e, de = _envelope(t, 0.5, 2.5, 0.25)  # nod
    s, c = math.sin(2 * math.pi * 1.0 * (t - 0.5)), math.cos(2 * math.pi * 1.0 * (t - 0.5))
    pitch += d(15) * e * s
    dpitch += d(15) * (de * s + e * 2 * math.pi * 1.0 * c)
    e, de = _envelope(t, 2.5, 4.5, 0.25)  # shake
    s, c = math.sin(2 * math.pi * 1.5 * (t - 2.5)), math.cos(2 * math.pi * 1.5 * (t - 2.5))
    yaw += d(20) * e * s
    dyaw += d(20) * (de * s + e * 2 * math.pi * 1.5 * c)
    e, de = _envelope(t, 4.5, 8.5, 0.5)  # look-around
    w = 2 * math.pi / 4.0
    s1, c1 = math.sin(w * (t - 4.5)), math.cos(w * (t - 4.5))
    s2, c2 = math.sin(2 * w * (t - 4.5)), math.cos(2 * w * (t - 4.5))
    yaw += d(30) * e * s1
    dyaw += d(30) * (de * s1 + e * w * c1)
    pitch += d(10) * e * s2
    dpitch += d(10) * (de * s2 + e * 2 * w * c2)
    return yaw, pitch, dyaw, dpitch


class Mech:
    """``mech.npz`` with the crank rotors folded in, and the per-leg data of the inverse kinematics."""

    def __init__(self, path: str = MECH):
        z = np.load(path)
        self.names = [str(x) for x in z["body_names"]]
        self.pos, self.quat = z["body_pos"], z["body_quat"]
        self.mass, self.com, self.inertia = z["mass"].copy(), z["com"].copy(), z["inertia"].copy()
        self.jn = [str(x) for x in z["j_name"]]
        self.jk = [str(x) for x in z["j_kind"]]
        self.jp, self.jc = z["j_parent"].astype(int), z["j_child"].astype(int)
        self.anchor, self.axis, self.cut = z["j_anchor"], z["j_axis"], z["j_cut"].astype(bool)
        self.ih = int(z["head_index"])
        self.head_site = z["head_site_local"]  # [m] the MJCF head site in the head body frame: the gaze pivot
        self.pivot = self.pos[self.ih] + quat_to_mat(self.quat[self.ih]) @ self.head_site
        # crank rotor: a thin disk on the hinge axis (ARMATURE about it, ARMATURE / 2 about the two other axes). A crank
        # hinged to the fixed base only turns about its axis, so this equals joint armature, and unlike a bare
        # ARMATURE a a^T it keeps the inertia physically valid (finalize would "correct" that one).
        for n in CRANKS:
            j = self.jn.index(n)
            b = self.jc[j]
            u = quat_to_mat(self.quat[b]).T @ self.axis[j]
            uu = np.outer(u, u)
            self.inertia[b] = self.inertia[b] + ARMATURE * uu + 0.5 * ARMATURE * (np.eye(3) - uu)
        # legs: crank hinge point o and axis a, crank-ball centre c0, head-side ball centre h0, rod length L
        self.legs = []
        for i in range(1, 7):
            jh, jb = self.jn.index(f"stewart_{i}"), self.jn.index(f"passive_{i}")
            rod = self.jc[jb]
            if i < 6:
                (jcl,) = [k for k in range(len(self.jn)) if self.cut[k] and self.jp[k] == rod]
                h0 = self.anchor[jcl]
            else:
                h0 = self.anchor[self.jn.index("passive_7")]
            c0 = self.anchor[jb]
            self.legs.append(
                dict(
                    o=self.anchor[jh],
                    a=self.axis[jh] / np.linalg.norm(self.axis[jh]),
                    c0=c0,
                    h0=h0,
                    L=float(np.linalg.norm(h0 - c0)),
                    crank_body=int(self.jc[jh]),
                    rod_body=int(rod),
                )
            )

    def ik_path(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Crank angles [rad] from home and rates [rad/s], two (len(times), 6) arrays along the gaze path.

        The head turns about the pivot by yaw about world z after pitch about world y (it looks along +x). Per leg,
        Newton's method from home on the rod-length closure (the path stays within 20 deg of home, far from the other
        branch), all times at once; the rates are the exact derivative."""
        times = np.asarray(times, dtype=np.float64)
        g = np.array([gaze(float(t)) for t in times])
        yaw, pitch, dyaw, dpitch = g[:, 0], g[:, 1], g[:, 2], g[:, 3]
        cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
        n = len(times)
        rz = np.zeros((n, 3, 3))
        rz[:, 0, 0], rz[:, 0, 1], rz[:, 1, 0], rz[:, 1, 1], rz[:, 2, 2] = cy, -sy, sy, cy, 1
        ry = np.zeros((n, 3, 3))
        ry[:, 0, 0], ry[:, 0, 2], ry[:, 2, 0], ry[:, 2, 2], ry[:, 1, 1] = cp, sp, -sp, cp, 1
        gz = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        gy = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
        rot = rz @ ry
        drot = (rz @ gz @ ry) * dyaw[:, None, None] + (rz @ ry @ gy) * dpitch[:, None, None]
        q, qd = np.zeros((n, 6)), np.zeros((n, 6))
        for i, lg in enumerate(self.legs):
            d0 = lg["h0"] - self.pivot
            h, dh = self.pivot + rot @ d0, drot @ d0
            a, r0 = lg["a"], lg["c0"] - lg["o"]
            ar, aar = np.cross(a, r0), a * (a @ r0)
            th = np.zeros(n)
            for _ in range(60):
                c_, s_ = np.cos(th), np.sin(th)
                r = r0[None] * c_[:, None] + ar[None] * s_[:, None] + aar[None] * (1 - c_)[:, None]
                dc = np.cross(a[None], r)
                e = lg["o"][None] + r - h
                f = np.einsum("ij,ij->i", e, e) - lg["L"] ** 2
                df = 2 * np.einsum("ij,ij->i", e, dc)
                step = f / df
                th = th - step
                if np.abs(step).max() < 1e-15:
                    break
            c_, s_ = np.cos(th), np.sin(th)
            r = r0[None] * c_[:, None] + ar[None] * s_[:, None] + aar[None] * (1 - c_)[:, None]
            e = lg["o"][None] + r - h
            dc = np.cross(a[None], r)
            q[:, i] = th
            qd[:, i] = np.einsum("ij,ij->i", e, dh) / np.einsum("ij,ij->i", e, dc)
        return q, qd
