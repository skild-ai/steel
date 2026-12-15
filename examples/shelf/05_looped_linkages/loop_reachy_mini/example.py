# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Reachy Mini head
#
# The head of Pollen Robotics' Reachy Mini desktop robot rides on a rotary Stewart platform: six motor cranks, each
# swinging an 85 mm rod on ball joints, carry the 280 g head. Rod 6 holds the head in the tree; rods 1-5 close on it
# through 5 ball joints (15 rows). The cranks follow the inverse kinematics of a scripted gaze: nod, shake and a
# figure-eight look-around. 6 driven cranks, 12 DOF (6 head + 6 idle rod spins about their own axes).
#
# The model is the vendor MJCF's (reachy_mini_a853d39.xml, Apache-2.0, LICENSE.reachy_mini) as the parallel-platform
# study extracted it into mech.npz (reachy_mini_mech.py says how); the drives, gaze path and gravity preload are the
# study's (row reachy_mini_stewart), and check scores the head against its float64 reference (reference.npz, a
# maximal-coordinate DAE integrated with DOP853 at rtol 1e-10).
#
# Command: python -m shelf run loop_reachy_mini --world-count 16
#
###########################################################################

from typing import ClassVar

import numpy as np
import warp as wp
from reachy_mini_mech import CRANKS, KD, KE, Mech, quat_to_mat

import newton
import newton.examples
from common import loop_mechanisms as LM
from common.platforms_loop import PlatformLoopExample


def segment_xform(p0: np.ndarray, p1: np.ndarray, rot: np.ndarray, origin: np.ndarray) -> tuple[wp.transform, float]:
    """Body-frame transform of a capsule from world point ``p0`` to ``p1`` (body at ``origin``, rotation ``rot``)."""
    a, b = rot.T @ (p0 - origin), rot.T @ (p1 - origin)
    d = b - a
    length = float(np.linalg.norm(d))
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(z, d / length)
    s = float(np.linalg.norm(axis))
    q = np.array([0.0, 0.0, 0.0, 1.0])
    if s > 1e-12:
        q = LM.quat_axis_angle(axis / s, float(np.arctan2(s, z @ d / length)))
    return wp.transform(wp.vec3(*(0.5 * (a + b))), wp.quat(*q)), 0.5 * length


class Example(PlatformLoopExample):
    file = __file__
    horizon = 9.0  # [s] the scripted gaze path; it then repeats
    camera: ClassVar = {"eye": (0.42, -0.36, 0.30), "target": (0.0, 0.0, 0.12)}
    world_offset = (0.3, 0.3, 0.0)
    # tier H (study mpl_rm_): loop gap, the MJCF head site and the head orientation against the reference, every frame
    limits: ClassVar = {"gap_mm": 0.1, "head_pos_mm": 1.0, "head_ang_deg": 0.1}
    tracked: ClassVar = [("head_pos_mm", "head_ang_deg", "xl_330", (-0.00611127, 0.00370522, 0.0291364))]

    def build_world(self, builder: newton.ModelBuilder) -> list[int]:
        """The study's template: bodies at the MJCF frames, world-aligned joint frames (joint_q = 0 at home)."""
        mech = self.mech = Mech()
        assert np.array_equal(np.asarray(self.tracked[0][3]), mech.head_site)
        cfg = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
        rb = [quat_to_mat(q) for q in mech.quat]
        ids = []
        for i, name in enumerate(mech.names):
            ids.append(
                builder.add_link(
                    xform=wp.transform(wp.vec3(*mech.pos[i]), wp.quat(*mech.quat[i])),
                    com=wp.vec3(*mech.com[i]),
                    inertia=wp.mat33(*mech.inertia[i].ravel()),
                    mass=float(mech.mass[i]),
                    label=name,
                    lock_inertia=True,
                )
            )
        # the tree joints in the table's order, then the five loop-closing ball joints (the MJCF <connect>s)
        order = [k for k in range(len(mech.jn)) if not mech.cut[k]] + [k for k in range(len(mech.jn)) if mech.cut[k]]
        tree, jid = [], {}
        for k in order:
            p, c, anchor = mech.jp[k], mech.jc[k], mech.anchor[k]
            if p >= 0:
                pq = wp.quat(*mech.quat[p])
                pxf = wp.transform(wp.vec3(*(rb[p].T @ (anchor - mech.pos[p]))), wp.quat_inverse(pq))
            else:
                pxf = wp.transform(wp.vec3(*anchor), wp.quat_identity())
            cq = wp.quat(*mech.quat[c])
            cxf = wp.transform(wp.vec3(*(rb[c].T @ (anchor - mech.pos[c]))), wp.quat_inverse(cq))
            kw = dict(parent=ids[p] if p >= 0 else -1, child=ids[c], parent_xform=pxf, child_xform=cxf,
                      label=mech.jn[k], collision_filter_parent=True)  # fmt: skip
            if mech.jk[k] == "revolute":  # the cranks: PD on position and rate targets, no effort clamp
                j = builder.add_joint_revolute(axis=wp.vec3(*mech.axis[k]), armature=0.0, friction=0.0, target_ke=KE,
                                               target_kd=KD, actuator_mode=newton.JointTargetMode.POSITION_VELOCITY,
                                               **kw)  # fmt: skip
            else:  # passive balls: no armature, damping or friction (the MJCF's are a CAD-export default)
                j = builder.add_joint_ball(armature=0.0, friction=0.0, **kw)
            jid[mech.jn[k]] = j
            if not mech.cut[k]:
                tree.append(j)
        builder.add_articulation(tree, label="reachy_mini_stewart")

        # visual only: cranks, rods, the head and the base
        rod_grey, dark, white = (0.75, 0.76, 0.78), (0.08, 0.08, 0.1), (0.93, 0.93, 0.92)
        for lg in mech.legs:
            for body, p0, p1, r, color in (
                (lg["crank_body"], lg["o"], lg["c0"], 0.004, LM.PALETTE["gold"]),
                (lg["rod_body"], lg["c0"], lg["h0"], 0.0025, rod_grey),
            ):
                xf, half = segment_xform(p0, p1, rb[body], mech.pos[body])
                builder.add_shape_capsule(ids[body], xform=xf, radius=r, half_height=half, cfg=cfg, color=color)
            motor = wp.transform(wp.vec3(*(lg["o"] - 0.012 * lg["a"] - [0.0, 0.0, 0.012])), wp.quat_identity())
            builder.add_shape_box(-1, xform=motor, hx=0.012, hy=0.012, hz=0.012, cfg=cfg, color=(0.2, 0.2, 0.22))
        ih, rh = mech.ih, rb[mech.ih]

        def on_head(x: np.ndarray) -> wp.transform:
            """A head-frame transform at the world point ``x`` of the home pose."""
            return wp.transform(wp.vec3(*(rh.T @ (np.asarray(x) - mech.pos[ih]))), wp.quat_identity())

        head = on_head(mech.pivot + [0.0, 0.0, 0.045])
        builder.add_shape_sphere(ids[ih], xform=head, radius=0.05, cfg=cfg, color=white)
        for side in (-1.0, 1.0):  # eyes, so the gaze shows
            eye = on_head(mech.pivot + [0.045, 0.018 * side, 0.05])
            builder.add_shape_sphere(ids[ih], xform=eye, radius=0.011, cfg=cfg, color=dark)
        base = wp.transform(wp.vec3(0.0, 0.0, 0.03), wp.quat_identity())
        builder.add_shape_cylinder(-1, xform=base, radius=0.06, half_height=0.03, cfg=cfg, color=white)
        return [jid[n] for n in CRANKS]

    def targets(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.mech.ik_path(times)


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
