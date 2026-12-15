# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Reference for the V-twin engine (loop_vtwin_engine/example.py)
#
# The engine is a one-degree-of-freedom mechanism, so its exact motion is one ODE in the crank coordinate q (the
# crank-pin angle is THETA0 + q). Both cylinders are slider-cranks on the shared crankpin with tilted bores; their
# kinematics (piston travel, conrod angle, every COM and its first and second derivative in q) are closed form, and
# Lagrange's equation of the crank train is
#
#     M(q) q'' + h(q) q'^2 = ke (q*(t) - q) + kd (q*'(t) - q') + Q_gravity(q),
#
# with M the generalized inertia, h its velocity term, and (q*, q*') the drive's speed profile and its exact angle
# integral (example.omega_cmd / theta_cmd). Mass properties are the example's (mass_properties: the shapes'
# densities). It is integrated with SciPy's DOP853 at rtol 1e-12, piecewise over the schedule's segments, and every
# body's pose follows from q. The closure gap of the reconstructed poses is 1e-13 mm.
#
# Checks in the driven-machines study this example comes from: rtol 1e-10 is within 2.5e-6 mm, 3.1e-6 deg and
# 7.9e-6 % of rtol 1e-12; MuJoCo C in float64 (RK4, CONNECT equalities, no shared code) converges onto it at fourth
# order, to 3.8e-5 mm, 1.7e-5 deg and 1.5e-5 % at 1600 steps per frame. That is four to five orders of magnitude
# below the bounds check uses. Under the drive's compliance the crank speed itself departs up to 0.50 % from the
# command, which is why check measures the speed against this reference and not against the command.
#
# Usage:
#     python shelf/05_looped_linkages/loop_vtwin_engine/reference.py      # write reference.npz (about 15 s)
#
# Frame k of the reference is the state at t = k / 60 s (frame 0 is the build pose), i.e. after k calls of
# Example.step() at 60 fps.
#
###########################################################################

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # examples/
FPS = 60
G = 9.81


def load_example():
    """The example module, imported from its file (``from common import ...`` needs the examples root)."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("vtwin_example", HERE / "example.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rot(a, v):
    """Rotate (y, z) vector(s) ``v`` by angle ``a`` about +X."""
    c, s = np.cos(a), np.sin(a)
    return np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1)


def _perp(v):
    return np.stack([-v[..., 1], v[..., 0]], -1)


class OneDof:
    """Closed-form kinematics of the crank train in q, its Lagrangian dynamics, and the body poses."""

    def __init__(self, ex, mech, mprops):
        mass, com, inertia = mprops
        self.ex, self.mech = ex, mech
        self.names = [b.name for b in mech.bodies]
        O = np.array([0.0, ex.ZC])  # crank axis (y, z)
        self.O = O
        yz = lambda v: np.array([v[1], v[2]])
        self.origin0 = np.array([yz(b.pos) for b in mech.bodies])  # body origins at the build pose (y, z)
        self.com = com
        self.mass = mass
        self.Ixx = inertia[:, 0, 0]
        self.ics = self.names.index("crankshaft")
        self.irod = [self.names.index(f"conrod{c}") for c in range(2)]
        self.ipis = [self.names.index(f"piston{c}") for c in range(2)]
        self.axes = [np.array([-math.sin(b), math.cos(b)]) for b in ex.BANKS]  # bore axes (y, z)
        p0 = self.pin(ex.THETA0)[0]
        self.p0 = p0
        self.s0 = [self.slider(ex.THETA0, c)[0] for c in range(2)]
        self.psi0 = [math.atan2(*(self.s0[c] * self.axes[c] - p0)[::-1]) for c in range(2)]
        self.cs_com = yz(com[self.ics])  # crankshaft COM relative to the axis
        self.rod_r0 = [self.origin0[i] + yz(com[i]) - (O + p0) for i in self.irod]  # crankpin -> COM, build pose
        self.rod_o0 = [self.origin0[i] - (O + p0) for i in self.irod]  # crankpin -> body origin, build pose

    def pin(self, phi):
        R = self.ex.R
        p = R * np.stack([-np.sin(phi), np.cos(phi)], -1)
        dp = R * np.stack([-np.cos(phi), -np.sin(phi)], -1)
        return p, dp, -p

    def slider(self, phi, c):
        """Piston travel s along bore ``c`` from the crank axis, and ds/dq, d2s/dq2."""
        a = self.axes[c]
        p, dp, _ = self.pin(phi)
        b = p @ a
        db = dp @ a
        ddb = -b
        sq = np.sqrt(self.ex.LR**2 - self.ex.R**2 + b * b)
        s = b + sq
        ds = db + b * db / sq
        dds = ddb + (db * db + b * ddb) / sq - (b * db) ** 2 / sq**3
        return s, ds, dds

    def kin(self, q):
        """Per moving body: COM (y, z) and its d/dq, d2/dq2; rotation angle about X and its d/dq, d2/dq2."""
        phi = self.ex.THETA0 + q
        out = {}
        r = _rot(q, self.cs_com)
        out[self.ics] = (self.O + r, _perp(r), -r, q, 1.0, 0.0)
        p, dp, ddp = self.pin(phi)
        L2 = self.ex.LR**2
        for c in range(2):
            a = self.axes[c]
            s, ds, dds = self.slider(phi, c)
            u, du, ddu = s * a - p, ds * a - dp, dds * a - ddp
            psi = math.atan2(u[1], u[0])
            dpsi = (u[0] * du[1] - u[1] * du[0]) / L2
            ddpsi = (u[0] * ddu[1] - u[1] * ddu[0]) / L2
            alpha = psi - self.psi0[c]
            rr = _rot(alpha, self.rod_r0[c])
            out[self.irod[c]] = (
                self.O + p + rr,
                dp + dpsi * _perp(rr),
                ddp + ddpsi * _perp(rr) - dpsi**2 * rr,
                alpha,
                dpsi,
                ddpsi,
            )
            ip = self.ipis[c]
            cp0 = self.origin0[ip] + np.array([self.com[ip][1], self.com[ip][2]])
            out[ip] = (cp0 + (s - self.s0[c]) * a, ds * a, dds * a, 0.0, 0.0, 0.0)
        return out

    def rhs(self, t, y):
        q, qd = y
        M, h, Qg = 0.0, 0.0, 0.0
        for i, (_c, dc, ddc, _a, da, dda) in self.kin(q).items():
            M += self.mass[i] * float(dc @ dc) + self.Ixx[i] * da * da
            h += self.mass[i] * float(dc @ ddc) + self.Ixx[i] * da * dda
            Qg += -G * self.mass[i] * float(dc[1])
        qs, qds = float(self.ex.theta_cmd(t)), float(self.ex.omega_cmd(t))
        tau = self.ex.KE * (qs - q) + self.ex.KD * (qds - qd)
        return [qd, (tau + Qg - h * qd * qd) / M]

    def poses(self, q):
        """Body origin positions [nb, 3] [m] and orientations [nb, 4] (xyzw) at crank coordinate ``q``."""
        nb = len(self.names)
        pos = np.array([b.pos for b in self.mech.bodies], float)
        quat = np.zeros((nb, 4))
        quat[:, 3] = 1.0
        p, _, _ = self.pin(self.ex.THETA0 + q)
        pos[self.ics, 1:] = self.O + _rot(q, self.origin0[self.ics] - self.O)
        quat[self.ics] = [math.sin(q / 2), 0, 0, math.cos(q / 2)]
        for c in range(2):
            s = self.slider(self.ex.THETA0 + q, c)[0]
            u = s * self.axes[c] - p
            alpha = math.atan2(u[1], u[0]) - self.psi0[c]
            i = self.irod[c]
            pos[i, 1:] = self.O + p + _rot(alpha, self.rod_o0[c])
            quat[i] = [math.sin(alpha / 2), 0, 0, math.cos(alpha / 2)]
            ip = self.ipis[c]
            pos[ip, 1:] = self.origin0[ip] + (s - self.s0[c]) * self.axes[c]
        return pos, quat


def integrate(ex, ref, t_eval, rtol, atol):
    """DOP853, restarted at every edge of the schedule (where the profile's second derivative jumps)."""
    from scipy.integrate import solve_ivp

    edges = sorted({0.0, *[r[0] for r in ex.RAMPS], *[r[0] + r[1] for r in ex.RAMPS], float(t_eval[-1])})
    y = np.array([0.0, 0.0])
    ys = np.zeros((len(t_eval), 2))
    nfev = 0
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        if b <= a:
            continue
        sel = (t_eval > a + 1e-15) & (t_eval <= b + 1e-15)
        sol = solve_ivp(
            ref.rhs, (a, b), y, method="DOP853", t_eval=t_eval[sel], rtol=rtol, atol=atol, dense_output=True
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        nfev += sol.nfev
        ys[sel] = sol.y.T
        y = sol.sol(b)
    return ys, nfev


def generate(rtol: float = 1e-12, atol: float = 1e-13, path: Path | None = None) -> dict:
    ex = load_example()
    mech = ex.build_mech()
    mprops = ex.mass_properties(mech)
    ref = OneDof(ex, mech, mprops)
    nf = int(round(ex.HORIZON * FPS))
    t = np.arange(nf + 1) / FPS
    t0 = time.perf_counter()
    ys, nfev = integrate(ex, ref, t, rtol, atol)
    pos = np.zeros((nf + 1, len(ref.names), 3))
    quat = np.zeros((nf + 1, len(ref.names), 4))
    for k in range(nf + 1):
        pos[k], quat[k] = ref.poses(ys[k, 0])
    # self-check: the wrist pins of the reconstructed poses (exact kinematics: float64 rounding only)
    gap = 0.0
    for j in (j for j in mech.joints if j.cut):
        pa, pc = j.anchor - mech.bodies[j.parent].pos, j.anchor - mech.bodies[j.child].pos
        d = pos[:, j.parent] + ex.quat_rot(quat[:, j.parent], pa) - pos[:, j.child] - ex.quat_rot(quat[:, j.child], pc)
        gap = max(gap, float(np.linalg.norm(d, axis=-1).max()))
    tq, tqd = ex.theta_cmd(t), ex.omega_cmd(t)
    info = dict(
        rtol=rtol,
        atol=atol,
        nfev=nfev,
        wall_s=round(time.perf_counter() - t0, 2),
        frames=nf,
        fps=FPS,
        gap_self_mm=gap * 1e3,
        crank_rev_end=float(ys[-1, 0] / (2 * math.pi)),
        speed_dev_from_cmd_max_pct=float(100 * np.max(np.abs(ys[:, 1] - tqd) / np.maximum(tqd, ex.W_IDLE))),
    )
    data = dict(
        t=t,
        body_names=np.array(ref.names),
        body_pos=pos,
        body_quat=quat,
        crank_q=ys[:, 0],
        crank_qd=ys[:, 1],
        target_q=tq,
        target_qd=tqd,
        mass=mprops[0],
        info=json.dumps(info),
    )
    path = path or HERE / "reference.npz"
    np.savez_compressed(path, **data)
    print(json.dumps(info), f"-> {path} ({path.stat().st_size / 1e3:.0f} kB)")
    return data


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rtol", type=float, default=1e-12)
    ap.add_argument("--atol", type=float, default=1e-13)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    generate(a.rtol, a.atol, a.out)
