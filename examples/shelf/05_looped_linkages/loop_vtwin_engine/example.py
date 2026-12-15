# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example V-twin Engine
#
# A 90-degree V-twin: two cylinders banked at -45 and +45 degrees about the crank axis, both conrods on one
# crankpin (crank radius 45 mm, conrod 150 mm). Six bodies (the block welded to the world, the crankshaft, two
# conrods, two pistons) and eight joints: the crank and both big ends are revolute, each piston slides in its bore
# (prismatic), and the two wrist pins are the loop closures (REVOLUTE, outside the articulation). The tree has 5
# degrees of freedom, the closed mechanism 1.
#
# A PD drive on the crank (ke 400 N m/rad, kd 40 N m s/rad) follows a speed profile and its exact angle integral:
# 0 -> 800 rpm over 0.5 s, 800 rpm idle to 2 s, 800 -> 3000 rpm over 2-3 s, then 3000 rpm (at 60 fps the crank
# turns 300 degrees per frame). The targets are written inside the CUDA graph every substep, evaluated at
# t = (k + sim.target_phase) dt: the end of the step for Steel and Kamino, which integrate the drive implicitly,
# and its midpoint for MuJoCo's RK4, which holds the control over the step.
#
# Steel enforces the wrist pins as loop-closure rows; MuJoCo gets them as CONNECT equality pairs (SolverMuJoCo makes
# them from the loop joints; the preset's model table sets their solref / solimp); Kamino takes the same model and
# treats every joint as a constraint. Gravity is on, nothing collides, and every world starts at the same pose.
#
# The masses are the shapes' (gallery densities: steel crank and rods, aluminium pistons), computed once and set
# on bodies whose shapes carry no mass, as in the study the presets come from. check runs the 4 s schedule and
# scores it against reference.npz, an exact float64 solution of the 1-DOF crank train (reference.py): the wrist-pin
# gap, the crank and conrod orientations and the crank speed must stay within the tier-H bounds.
#
# Command: python -m shelf run loop_vtwin_engine
#
###########################################################################

from __future__ import annotations

import math
import os

import numpy as np
import warp as wp

import newton
import newton.examples
from common import presets
from common.machines_mechlib import Mech, X
from common.steel_scenes import camera_from_eye

# geometry (the loop gallery's engine.py, layout "vtwin")
R, LR = 0.045, 0.15  # [m] crank radius, conrod length
ZC = 0.32  # [m] crank axis height
THETA0 = math.radians(25.0)  # [rad] crank-pin angle of the reference pose (crank q = 0)
BANKS = (math.radians(-45.0), math.radians(45.0))  # [rad] bore tilt about X
CYL_X = (-0.022, 0.022)  # [m] cylinder offsets along the crank

# drive and schedule
KE, KD = 400.0, 40.0  # [N m/rad], [N m s/rad]
W_IDLE = 800.0 * 2.0 * math.pi / 60.0  # [rad/s]
W_HIGH = 3000.0 * 2.0 * math.pi / 60.0  # [rad/s]
RAMPS = ((0.0, 0.5, 0.0, W_IDLE), (2.0, 1.0, W_IDLE, W_HIGH))  # (start [s], length [s], from, to [rad/s])
HORIZON = 4.0  # [s] the scored schedule; the crank holds 3000 rpm after it

# tier H (scored over the 4 s against reference.npz, worst over the sampled worlds)
MAX_GAP_MM = 0.1  # wrist-pin anchor separation
MAX_ANGLE_DEG = 0.5  # crankshaft and conrod orientation vs the reference
MAX_SPEED_PCT = 0.5  # |crank speed - reference| / max(commanded speed, 800 rpm)


def rotx(v, a):
    c, s = math.cos(a), math.sin(a)
    return np.array([v[0], c * v[1] - s * v[2], s * v[1] + c * v[2]])


def _qx(a):
    return np.array([math.sin(a / 2), 0, 0, math.cos(a / 2)])


def build_mech(theta0: float = THETA0) -> Mech:
    """The V-twin at crank-pin angle ``theta0``: the gallery's engine.py (layout vtwin) geometry, crank drive KE/KD."""
    m = Mech("engine_vtwin")
    blk = m.ground("block", (0, 0, ZC))
    O = np.array([0, 0, ZC])
    cyl_x = list(CYL_X)
    throws = [0.0]
    banks = list(BANKS)
    pin_of = [0, 0]
    pin_x = [0.0]
    xmin, xmax = min(cyl_x) - 0.07, max(cyl_x) + 0.07
    # block: crankcase, sump, main-bearing webs
    m.box(blk, (0.5 * (xmin + xmax), 0, ZC - 0.13), (0.5 * (xmax - xmin) + 0.05, 0.12, 0.03))
    m.box(blk, (0.5 * (xmin + xmax), 0, 0.06), (0.5 * (xmax - xmin) + 0.1, 0.2, 0.06))
    for bx in np.linspace(xmin + 0.02, xmax - 0.02, 2):
        m.box(blk, (bx, 0, ZC - 0.07), (0.008, 0.07, 0.07))
        m.cyl(blk, (bx, 0, ZC), X, 0.035, 0.008)
    # crankshaft: main journal, flywheel with marks so the spin reads, timing gear, one crankpin with two webs
    cs = m.body("crankshaft", O, density=7800)
    m.rod(cs, (xmin - 0.03, 0, ZC), (xmax + 0.02, 0, ZC), 0.022)
    m.cyl(cs, (xmin - 0.05, 0, ZC), X, 0.12, 0.015)
    for k in range(6):
        a = 2 * math.pi * k / 6
        m.box(cs, (xmin - 0.067, 0.085 * math.cos(a), ZC + 0.085 * math.sin(a)), (0.004, 0.018, 0.018))
    m.cyl(cs, (xmax + 0.04, 0, ZC), X, 0.04, 0.012)
    pins = []
    for i in range(len(throws)):
        a = throws[i] + theta0
        d = rotx(np.array([0, 0, 1.0]), a)
        cp = O + np.array([pin_x[i], 0, 0]) + R * d
        pins.append(cp)
        hw = 0.05
        for sx in (-1, 1):
            wx = pin_x[i] + sx * (hw + 0.008)
            m.bar(cs, np.array([wx, 0, ZC]) - 0.045 * d, np.array([wx, 0, ZC]) + R * d, 0.014, 0.055, up=X)
            m.box(cs, np.array([wx, 0, ZC]) - 0.055 * d, (0.008, 0.05, 0.02), quat=_qx(a))
        m.tube(cs, cp - np.array([hw + 0.016, 0, 0]), cp + np.array([hw + 0.016, 0, 0]), 0.018)
    m.joint("revolute", blk, cs, O, X, label="crank", ke=KE, kd=KD)
    for c, (cx, bank, pi) in enumerate(zip(cyl_x, banks, pin_of, strict=True)):
        cp = pins[pi]
        ax = rotx(np.array([0, 0, 1.0]), bank)
        rel = cp - O
        rel[0] = 0.0
        b = float(np.dot(rel, ax))
        perp2 = float(np.dot(rel, rel)) - b * b
        s = b + math.sqrt(LR * LR - perp2)
        wp_ = np.array([cx, 0, 0]) + O + s * ax  # wrist pin on the bore axis, a conrod length from the crankpin
        cpx = np.array([cx, cp[1], cp[2]])
        rod = m.body(f"conrod{c}", 0.5 * (cpx + wp_), density=7800)
        m.bar(rod, cpx, wp_, 0.012, 0.022, up=X)
        m.cyl(rod, cpx, X, 0.03, 0.011)
        m.cyl(rod, wp_, X, 0.016, 0.011)
        pis = m.body(f"piston{c}", wp_ + 0.02 * ax, density=2700)
        m.cyl(pis, wp_ + 0.03 * ax, ax, 0.04, 0.028)
        m.cyl(pis, wp_ + 0.05 * ax, ax, 0.0405, 0.003)
        m.tube(pis, wp_ - np.array([0.03, 0, 0]), wp_ + np.array([0.03, 0, 0]), 0.009)
        m.joint("revolute", cs, rod, cpx, X, label=f"bigend{c}")
        m.joint("prismatic", blk, pis, wp_, ax, label=f"bore{c}")
        m.joint("revolute", rod, pis, wp_, X, cut=True, label=f"wrist{c}_cut")
        # cylinder: four guide rods and a head, on the block
        top = O + np.array([cx, 0, 0]) + (R + LR + 0.09) * ax
        bot = O + np.array([cx, 0, 0]) + (LR - R - 0.02) * ax
        for k in range(4):
            a = 2 * math.pi * k / 4 + math.pi / 4
            off = 0.047 * (math.cos(a) * np.array([1.0, 0, 0]) + math.sin(a) * np.cross(ax, X))
            m.rod(blk, bot + off, top + off, 0.006)
        m.cyl(blk, top + 0.02 * ax, ax, 0.055, 0.02)
        m.cyl(blk, top + 0.05 * ax, ax, 0.012, 0.012)
    return m


def omega_cmd(t):
    """Commanded crank speed [rad/s] at time(s) ``t`` [s]."""
    t = np.asarray(t, float)
    w = np.zeros_like(t)
    for ta, T, w0, w1 in RAMPS:
        u = np.clip((t - ta) / T, 0.0, 1.0)
        w = np.where(t >= ta, w0 + (w1 - w0) * u * u * (3 - 2 * u), w)
    return w


def theta_cmd(t):
    """Exact integral of :func:`omega_cmd` from 0 [rad]: the crank joint target (q = 0 at t = 0)."""
    t = np.asarray(t, float)
    out = np.zeros_like(t)
    acc = 0.0  # angle at the start of each ramp
    edges = [r[0] for r in RAMPS] + [np.inf]
    for i, (ta, T, w0, w1) in enumerate(RAMPS):
        tb = edges[i + 1]
        tt = np.clip(t, ta, tb) - ta
        u = np.clip(tt / T, 0.0, 1.0)
        seg = w0 * np.minimum(tt, T) + (w1 - w0) * T * (u**3 - 0.5 * u**4) + w1 * np.maximum(tt - T, 0.0)
        out = np.where(t >= ta, acc + seg, out)
        Tb = tb - ta
        if np.isfinite(Tb):
            acc += w0 * min(Tb, T) + (w1 - w0) * T * 0.5 + w1 * max(Tb - T, 0.0)
    return out


def mass_properties(mech: Mech):
    """Per body (mass [kg], COM in the body frame [m], inertia about the COM [kg m^2]) from the shapes' densities."""
    with wp.ScopedDevice("cpu"):
        model, _ = mech.build()
    return (
        model.body_mass.numpy().astype(np.float64),
        model.body_com.numpy().astype(np.float64),
        model.body_inertia.numpy().astype(np.float64),
    )


def add_engine(b: newton.ModelBuilder, mech: Mech, mprops) -> dict[str, int]:
    """One engine: bodies with the given mass properties (their shapes are drawn but carry no mass and never
    collide), the tree joints in one articulation, the wrist pins as loop-closing joints. Returns joint ids."""
    mass, com, inertia = mprops
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
    ids = []
    for i, body in enumerate(mech.bodies):
        bid = b.add_link(
            xform=wp.transform(wp.vec3(*body.pos), wp.quat_identity()),
            com=wp.vec3(*com[i]),
            inertia=wp.mat33(*inertia[i].ravel()),
            mass=float(mass[i]),
            label=body.name,
            lock_inertia=True,
        )
        ids.append(bid)
        for s in body.shapes:
            xf = wp.transform(wp.vec3(*(s.pos - body.pos)), wp.quat(*s.quat))
            if s.kind == "capsule":
                b.add_shape_capsule(bid, xform=xf, radius=s.size[0], half_height=s.size[1], cfg=cfg)
            elif s.kind == "cylinder":
                b.add_shape_cylinder(bid, xform=xf, radius=s.size[0], half_height=s.size[1], cfg=cfg)
            elif s.kind == "box":
                b.add_shape_box(bid, xform=xf, hx=s.size[0], hy=s.size[1], hz=s.size[2], cfg=cfg)
            else:
                b.add_shape_sphere(bid, xform=xf, radius=s.size[0], cfg=cfg)
    tree, jid = [], {}
    for j in [j for j in mech.joints if not j.cut] + [j for j in mech.joints if j.cut]:
        pp = j.anchor if j.parent < 0 else j.anchor - mech.bodies[j.parent].pos
        kw = dict(
            parent=ids[j.parent] if j.parent >= 0 else -1,
            child=ids[j.child],
            parent_xform=wp.transform(wp.vec3(*pp), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(*(j.anchor - mech.bodies[j.child].pos)), wp.quat_identity()),
            label=j.label,
            collision_filter_parent=True,
        )
        if j.kind == "fixed":
            k = b.add_joint_fixed(**kw)
        else:
            if j.cut or not (j.ke or j.kd):
                drive = dict(target_ke=0.0, target_kd=0.0, actuator_mode=newton.JointTargetMode.NONE)
            else:
                drive = dict(target_ke=j.ke, target_kd=j.kd, actuator_mode=newton.JointTargetMode.POSITION_VELOCITY)
            fn = b.add_joint_revolute if j.kind == "revolute" else b.add_joint_prismatic
            k = fn(axis=wp.vec3(*j.axis), armature=0.0, friction=0.0, damping=0.0, **drive, **kw)
        jid[j.label] = k
        if not j.cut:
            tree.append(k)
    b.add_articulation(tree, label=mech.name)
    return jid


def _new_builder(kind: str) -> newton.ModelBuilder:
    b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
    if kind == "steel":
        newton.solvers.SolverSteel.register_custom_attributes(b)
    return b


def build_model(world_count: int, kind: str, mech: Mech, mprops):
    """``world_count`` engines, all at the same pose (nothing collides; the viewer spreads them out)."""
    tmpl = _new_builder(kind)
    jid = add_engine(tmpl, mech, mprops)
    main = _new_builder(kind)
    main.replicate(tmpl, world_count, spacing=(0.0, 0.0, 0.0))
    return main.finalize(), tmpl, jid


@wp.func
def _smoothstep(u: wp.float64):
    u = wp.clamp(u, wp.float64(0.0), wp.float64(1.0))
    return u * u * (wp.float64(3.0) - wp.float64(2.0) * u)


@wp.func
def _ramp_angle(t: wp.float64, ta: wp.float64, tb: wp.float64, T: wp.float64, w0: wp.float64, w1: wp.float64):
    """Angle [rad] gained from ``ta`` to ``min(t, tb)`` on a smoothstep ramp ``w0 -> w1`` over ``T``, then a hold."""
    tt = wp.clamp(t, ta, tb) - ta
    u = wp.clamp(tt / T, wp.float64(0.0), wp.float64(1.0))
    return (
        w0 * wp.min(tt, T)
        + (w1 - w0) * T * (u * u * u - wp.float64(0.5) * u * u * u * u)
        + w1 * wp.max(tt - T, wp.float64(0.0))
    )


@wp.kernel(enable_backward=False)
def _set_targets(
    step: wp.array[int],
    dt: wp.float64,
    phase: wp.float64,
    w_idle: wp.float64,
    w_high: wp.float64,
    q0: int,
    nq: int,
    d0: int,
    nqd: int,
    target_q: wp.array[float],
    target_qd: wp.array[float],
):
    """The crank target of this substep at t = (k + phase) dt, in float64: the schedule of omega_cmd / theta_cmd."""
    w = wp.tid()
    t = (wp.float64(step[0]) + phase) * dt
    zero = wp.float64(0.0)
    # ramp 1: 0 -> idle over 0-0.5 s, held to 2 s; ramp 2: idle -> high over 2-3 s, held after
    q = _ramp_angle(t, zero, wp.float64(2.0), wp.float64(0.5), zero, w_idle)
    qd = w_idle * _smoothstep(t / wp.float64(0.5))
    if t >= wp.float64(2.0):
        acc = zero + (w_idle * wp.float64(0.5) * wp.float64(0.5) + w_idle * wp.float64(1.5))
        q = acc + _ramp_angle(t, wp.float64(2.0), wp.float64(1.0e30), wp.float64(1.0), w_idle, w_high)
        qd = w_idle + (w_high - w_idle) * _smoothstep(t - wp.float64(2.0))
    target_q[w * nq + q0] = float(q)
    target_qd[w * nqd + d0] = float(qd)


@wp.kernel(enable_backward=False)
def _advance(step: wp.array[int]):
    step[0] = step[0] + 1


def quat_angle(qa, qb):
    """Rotation angle [rad] between xyzw quaternions (atan2 form)."""
    w = np.abs(np.sum(qa * qb, -1))
    v = qa[..., 3:4] * qb[..., :3] - qb[..., 3:4] * qa[..., :3] - np.cross(qa[..., :3], qb[..., :3])
    return 2.0 * np.arctan2(np.linalg.norm(v, axis=-1), w)


def quat_rot(q, v):
    u, w = q[..., :3], q[..., 3:4]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


class Score:
    """Tier-H metrics of one frame against reference.npz, worst so far; float64 from the float32 states.

    gap_mm: largest wrist-pin anchor separation; angle_deg: largest rotation between the simulated and reference
    orientation of the crankshaft and both conrods; speed_pct: largest |crank speed - reference crank speed| over
    max(commanded speed, 800 rpm). Over the sampled worlds (the first, nine spread, the last).
    """

    def __init__(self, mech: Mech, world_count: int):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference.npz")
        ref = np.load(path)
        self.ref = {k: ref[k] for k in ("t", "body_quat", "crank_qd", "target_qd", "mass")}
        names = [b.name for b in mech.bodies]
        assert list(ref["body_names"]) == names, "reference.npz was written for another body order"
        self.rot = [names.index(n) for n in ("crankshaft", "conrod0", "conrod1")]
        self.cuts = [
            (j.parent, j.child, j.anchor - mech.bodies[j.parent].pos, j.anchor - mech.bodies[j.child].pos)
            for j in mech.joints
            if j.cut
        ]
        W = world_count
        self.worlds = (
            [0] if W == 1 else sorted({0, W - 1, *[int(x) for x in np.linspace(1, W - 2, 9).round() if 0 < x < W - 1]})
        )
        self.frames = len(self.ref["t"]) - 1  # frame k is the state at t = k / 60 s
        self.worst = {"gap_mm": 0.0, "angle_deg": 0.0, "speed_pct": 0.0}

    def __call__(self, frame: int, body_q: np.ndarray, crank_qd: np.ndarray) -> None:
        """``body_q`` [sampled worlds, bodies, 7], ``crank_qd`` [sampled worlds] [rad/s] at reference frame ``frame``."""
        if frame > self.frames:
            return
        bq = body_q.astype(np.float64)
        P, Q = bq[..., :3], bq[..., 3:7]
        gap = max(
            float(np.linalg.norm(P[:, a] + quat_rot(Q[:, a], pa) - P[:, c] - quat_rot(Q[:, c], pc), axis=-1).max())
            for a, c, pa, pc in self.cuts
        )
        qref = np.broadcast_to(self.ref["body_quat"][frame, self.rot], Q[:, self.rot].shape)
        ang = float(np.degrees(quat_angle(Q[:, self.rot], qref)).max())
        wcmd = max(float(self.ref["target_qd"][frame]), W_IDLE)
        spd = float((100.0 * np.abs(crank_qd.astype(np.float64) - self.ref["crank_qd"][frame]) / wcmd).max())
        for k, v in (("gap_mm", 1e3 * gap), ("angle_deg", ang), ("speed_pct", spd)):
            self.worst[k] = max(self.worst[k], v) if math.isfinite(v) else math.inf


class Example:
    def __init__(self, viewer, args=None):
        self.preset = presets.load(__file__)
        self.viewer = viewer
        self.test_mode = bool(getattr(args, "test", False))
        self.world_count = int(getattr(args, "world_count", 1) or 1)
        self.fps = self.preset.fps
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.sim_substeps = self.preset.substeps
        self.sim_dt = 1.0 / (self.fps * self.sim_substeps)
        self.target_phase = float(self.preset.sim.get("target_phase", 1.0))

        self.mech = build_mech()
        self.mprops = mass_properties(self.mech)
        self.model, tmpl, jid = build_model(self.world_count, self.preset.kind, self.mech, self.mprops)
        self.build_solver()
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)

        W = self.world_count
        self.nb = self.model.body_count // W
        self.nq = self.model.joint_coord_count // W
        self.nqd = self.model.joint_dof_count // W
        self.crank_q = int(tmpl.joint_q_start[jid["crank"]])
        self.crank_qd = int(tmpl.joint_qd_start[jid["crank"]])
        self._step = wp.zeros(1, dtype=int, device=self.model.device)

        self.score = Score(self.mech, W) if self.test_mode else None
        self._frame = 0
        self._finite = True
        self._mj_overflow = 0

        self.viewer.set_model(self.model)
        if W > 1:
            self.viewer.set_world_offsets((0.7, 0.7, 0.0))
        pos, pitch, yaw = camera_from_eye((0.85, -0.65, 0.62), (0.0, 0.0, 0.3))
        self.viewer.set_camera(pos=pos, pitch=pitch, yaw=yaw)
        self.capture()

    def build_solver(self):
        """Build the solver and everything bound to its instance; the tuner calls this again to swap it."""
        self.solver = self.preset.make_solver(self.model)
        if self.preset.kind == "mujoco":
            self._tune_mujoco()

    def _tune_mujoco(self):
        """The loop closures' softness and the options SolverMuJoCo has no argument for, from the model table."""
        import mujoco_warp as mjw

        m, cfg = self.solver.mjw_model, self.preset.model
        solref = m.eq_solref.numpy()
        solref[..., :] = cfg.need("eq_solref")  # [time constant [s], damping ratio] of every CONNECT row
        m.eq_solref.assign(solref)
        solimp = m.eq_solimp.numpy()
        solimp[..., :] = cfg.need("eq_solimp")
        m.eq_solimp.assign(solimp)
        for name in cfg.get("disable", []):
            m.opt.disableflags |= int(getattr(mjw.DisableBit, name.upper()))
        if "graph_conditional" in cfg:
            m.opt.graph_conditional = bool(cfg["graph_conditional"])
        # one Newton iteration per step hits the iteration limit by design; warn only on capacity overflows
        m.opt.warn_overflow = int(mjw.OverflowType.ALL) & ~int(
            mjw.OverflowType.ITERATIONS | mjw.OverflowType.LS_ITERATIONS
        )

    def capture(self):
        if wp.get_device().is_cuda and not wp.config.verify_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph
        else:
            self.graph = None

    def simulate(self):
        dt64, phase = wp.float64(self.sim_dt), wp.float64(self.target_phase)
        for substep in range(self.sim_substeps):
            self.state_0.clear_forces()
            wp.launch(
                _set_targets,
                dim=self.world_count,
                inputs=[
                    self._step,
                    dt64,
                    phase,
                    wp.float64(W_IDLE),
                    wp.float64(W_HIGH),
                    self.crank_q,
                    self.nq,
                    self.crank_qd,
                    self.nqd,
                ],
                outputs=[self.control.joint_target_q, self.control.joint_target_qd],
                device=self.model.device,
            )
            self.viewer.apply_forces(self.state_0)
            self.solver.step(self.state_0, self.state_1, self.control, None, self.sim_dt)
            wp.launch(_advance, dim=1, inputs=[self._step], device=self.model.device)
            if self.sim_substeps % 2 == 1 and substep == self.sim_substeps - 1:
                # the graph starts from state_0 every frame: with an odd count, copy the last result back
                self.state_0.assign(self.state_1)
            else:
                self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.sim_time += self.frame_dt
        self._frame += 1
        if self.test_mode:
            self._record()

    def _record(self):
        W = self.world_count
        body_q = self.state_0.body_q.numpy()
        joint_q = self.state_0.joint_q.numpy()
        self._finite = self._finite and bool(np.isfinite(body_q).all() and np.isfinite(joint_q).all())
        sel = self.score.worlds
        qd = self.state_0.joint_qd.numpy().reshape(W, self.nqd)[sel, self.crank_qd]
        self.score(self._frame, body_q.reshape(W, self.nb, 7)[sel], qd)
        if self.preset.kind == "mujoco":
            self._mj_overflow |= int(np.bitwise_or.reduce(self.solver.mjw_data.overflow.numpy()))

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()

    def test_final(self):
        """Finite in every world; over the 4 s schedule the wrist pins, link orientations and crank speed stay
        within tier H of the float64 reference."""
        assert self._finite, "non-finite body_q or joint_q in some world"
        for name in ("body_q", "body_qd", "joint_q", "joint_qd"):
            assert np.isfinite(getattr(self.state_0, name).numpy()).all(), f"{name} has non-finite entries"
        s = self.score
        assert self._frame >= s.frames, f"ran {self._frame} frames; the reference needs {s.frames}"
        mass = self.model.body_mass.numpy()[: self.nb].astype(np.float64)
        assert np.allclose(mass, s.ref["mass"], rtol=1e-6), "body masses differ from the reference's"
        w = s.worst
        print(
            f"tier H over {s.frames} frames, worlds {s.worlds[0]}..{s.worlds[-1]}: gap {w['gap_mm']:.4f} mm, "
            f"angle {w['angle_deg']:.4f} deg, speed {w['speed_pct']:.4f} %"
        )
        assert w["gap_mm"] <= MAX_GAP_MM, f"wrist-pin gap {w['gap_mm']:.4f} mm > {MAX_GAP_MM} mm"
        assert w["angle_deg"] <= MAX_ANGLE_DEG, f"link angle {w['angle_deg']:.4f} deg > {MAX_ANGLE_DEG} deg"
        assert w["speed_pct"] <= MAX_SPEED_PCT, f"crank speed {w['speed_pct']:.4f} % > {MAX_SPEED_PCT} %"
        if self.preset.kind == "mujoco":
            ignored = (1 << 9) | (1 << 10)  # iteration limits are not capacity overflows
            assert not (self._mj_overflow & ~ignored), f"MJWarp capacity overflow bits {self._mj_overflow:#x}"

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.set_defaults(world_count=1)
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
