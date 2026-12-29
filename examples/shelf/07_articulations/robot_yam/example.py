# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Pick up a cube with an I2RT YAM arm, carry it and set it down on a target.

What it shows about Steel: a frictional grasp held by contact alone. The cube is a free body; only the contacts
between it and the finger pads, fingertip spheres and finger capsules hold it while the arm's position drives
(augmented drive mode, joint limits on) lift it, carry it through a 0.85 rad turn and lower it onto the target.
The arm's own geoms do not collide with each other, so every contact in the scene is cube-finger or cube-ground.
"""

import json
import math
from pathlib import Path

import numpy as np
import trimesh
import warp as wp

import newton
import newton.examples
from common import presets


def apply_yam_materials(builder):
    """Apply the production finish to the pinned URDF's visual meshes."""
    # The STL exports merge each white cover with the adjacent black hardware.
    # These intervals are along the original mesh-local Z axis, in metres.
    cover_spans = {"link2": (0.056, 0.247), "link3": (0.073, 0.242)}
    dark = (0.075, 0.075, 0.08)
    for shape, source in enumerate(builder.shape_source):
        # Restyle only the visible meshes; the hidden gripper hull keeps its geometry.
        if not isinstance(source, newton.Mesh) or not builder.shape_flags[shape] & newton.ShapeFlags.VISIBLE:
            continue
        body = builder.shape_body[shape]
        link = builder.body_label[body].rsplit("/", 1)[-1]
        # STL exports have no authored vertex normals. Smooth curved surfaces
        # while keeping the machined edges sharp.
        mesh = trimesh.Trimesh(source.vertices, source.indices.reshape(-1, 3))
        smooth = trimesh.graph.smooth_shade(mesh, angle=math.radians(30))
        uvs = None
        texture = None
        color = dark
        if link in cover_spans:
            z = smooth.vertices[:, 2]
            z_min = float(z.min())
            z_span = float(z.max()) - z_min
            # Keep UVs off the texture edges to avoid repeat sampling at the end caps.
            uvs = np.column_stack((0.01 + 0.98 * (z - z_min) / z_span, np.full_like(z, 0.5)))
            texel_z = z_min + (np.linspace(0.0, 1.0, 512) - 0.01) / 0.98 * z_span
            low, high = cover_spans[link]
            texture = np.full((2, 512, 3), (55, 55, 58), dtype=np.uint8)
            texture[:, (texel_z >= low) & (texel_z <= high)] = (237, 237, 234)
            color = (1.0, 1.0, 1.0)
        builder.shape_source[shape] = newton.Mesh(
            smooth.vertices,
            smooth.faces.reshape(-1),
            normals=smooth.vertex_normals,
            uvs=uvs,
            texture=texture,
            roughness=0.65,
            compute_inertia=False,
        )
        builder.shape_color[shape] = color


# yam_colliders.json holds the collision geoms of the MuJoCo Menagerie YAM (i2rt_yam/yam.xml, MIT, i2rt robotics;
# source, revision and how each geom was placed on the v1 links are in the file).
COLLIDERS = Path(__file__).with_name("yam_colliders.json")


def add_yam_colliders(builder):
    """Add the collision geoms to the URDF links; they add no mass to the URDF's inertials."""
    bodies = {label.rsplit("/", 1)[-1]: body for body, label in enumerate(builder.body_label)}
    first = len(builder.shape_body)
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0, is_visible=False)
    for c in json.loads(COLLIDERS.read_text())["colliders"]:
        body, size = bodies[c["link"]], c["size"]
        xform = wp.transform(wp.vec3(*c["pos"]), wp.quat(*c["quat_xyzw"]))
        if c["type"] == "capsule":
            builder.add_shape_capsule(body, xform=xform, radius=size[0], half_height=size[1], cfg=cfg)
        elif c["type"] == "box":
            builder.add_shape_box(body, xform=xform, hx=size[0], hy=size[1], hz=size[2], cfg=cfg)
        else:
            builder.add_shape_sphere(body, xform=xform, radius=size[0], cfg=cfg)
    # The Menagerie gripper housing differs from v1, so the housing collides as a hull of the v1 visual mesh.
    gripper = bodies["gripper"]
    visual = next(s for s in range(first) if builder.shape_body[s] == gripper)
    housing = builder.add_shape_mesh(
        gripper,
        xform=builder.shape_transform[visual],
        mesh=builder.shape_source[visual],
        scale=builder.shape_scale[visual],
        cfg=cfg,
    )
    builder.approximate_meshes("convex_hull", shape_indices=[housing])
    # The arm does not collide with itself, as in the URDF import with self-collisions off.
    robot = range(first, len(builder.shape_body))
    for a in robot:
        for b in robot:
            if a < b:
                builder.add_shape_collision_filter_pair(a, b)


# Cube and target on the ground [m]; the cube is a free body of 27 g.
CUBE_HALF = 0.015
PICK = (0.30, -0.08)
PLACE = (0.24, 0.16)
# Arm poses, solved offline by inverse kinematics with the fingers pointing down and the jaw across the reach: above
# the cube and the target, and at grasp height, where the lowest finger geom is posed 23 mm above the ground at the
# pick and 25 mm at the place. The arm sags about 11 mm under gravity, so in the scene the fingers stay about 12 mm
# up, more than the 10 mm at which finger and ground contacts start: they never touch the ground.
POSES = {
    "home": [0.0, 0.6, 1.0, 0.0, 0.0, 0.0],
    "above_pick": [-0.2604, 1.7199, 1.5032, -1.3623, 0.0003, 0.0],
    "pick": [-0.2604, 1.7877, 1.1709, -0.9622, 0.0002, 0.0],
    "above_place": [0.5880, 1.6357, 1.4097, -1.3529, 0.0, -0.0013],
    "place": [0.5880, 1.7057, 1.0813, -0.9546, 0.0, -0.0013],
}
# Finger joint targets [m]: open, and closed 8 mm inside the cube (the fingers stop on it at about -0.016), so each
# drive squeezes with about 2.5 N, under its 3 N cap, and keeps the grip centred instead of letting it slide.
OPEN, CLOSED = -0.030, -0.008
# (seconds, arm pose, finger target): each segment eases from the previous waypoint to this one.
PLAN = [
    (1.0, "home", OPEN),
    (2.0, "above_pick", OPEN),
    (1.5, "pick", OPEN),
    (1.0, "pick", CLOSED),
    (1.5, "above_pick", CLOSED),
    (2.0, "above_place", CLOSED),
    (1.5, "place", CLOSED),
    (1.0, "place", OPEN),
    (1.5, "above_place", OPEN),
]


class Example:
    def __init__(self, viewer, args):
        self.preset = presets.load(__file__)
        self.viewer = viewer
        self.fps = self.preset.fps
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = self.preset.substeps
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0

        asset = newton.examples.download_external_git_folder(
            "https://github.com/i2rt-robotics/i2rt.git",
            "i2rt/robot_models/arm/yam/v1",
            ref="120c3c81400171174604e503943f8d1ebc891058",
        )
        builder = newton.ModelBuilder()
        self.preset.apply_rigid_gap(builder)
        # The pinned URDF has <visual> meshes only; add_yam_colliders gives the links collision shapes.
        builder.add_urdf(str(asset / "yam.urdf"), floating=False, joint_damping_mode="drive")
        self.preset.apply_model(builder)
        apply_yam_materials(builder)
        add_yam_colliders(builder)
        builder.add_ground_plane()

        # Six revolute joints followed by the two prismatic gripper fingers.
        start = [*POSES["home"], OPEN, OPEN]
        builder.joint_q[:] = start
        builder.joint_target_q[:] = start
        self.cube = builder.add_body(xform=wp.transform(wp.vec3(*PICK, CUBE_HALF), wp.quat_identity()), label="cube")
        builder.add_shape_box(
            self.cube,
            hx=CUBE_HALF,
            hy=CUBE_HALF,
            hz=CUBE_HALF,
            cfg=newton.ModelBuilder.ShapeConfig(density=1000.0),
            color=(0.93, 0.45, 0.15),
        )
        # Target marker (drawing only).
        builder.add_shape_box(
            -1,
            xform=wp.transform(wp.vec3(*PLACE, 0.0005), wp.quat_identity()),
            hx=0.025,
            hy=0.025,
            hz=0.0005,
            cfg=newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=False),
            color=(0.2, 0.8, 0.4),
        )

        self.model = builder.finalize()
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.solver = self.preset.make_solver(self.model)
        self.collision_pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.collision_pipeline.contacts()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)
        self.target = np.array(self.model.joint_target_q.numpy())
        self.max_cube_height = 0.0
        self.viewer.set_model(self.model)
        self.viewer.set_camera(wp.vec3(0.75, -0.6, 0.45), pitch=-25.0, yaw=140.0)

    def plan_target(self, t):
        """Arm pose and finger target at time t, eased between the plan's waypoints."""
        arm, fingers = np.array(POSES[PLAN[0][1]]), PLAN[0][2]
        for duration, pose, finger in PLAN:
            goal = np.array(POSES[pose])
            if t < duration:
                s = 0.5 - 0.5 * math.cos(math.pi * t / duration)
                return arm + s * (goal - arm), fingers + s * (finger - fingers)
            t -= duration
            arm, fingers = goal, finger
        return arm, fingers

    def step(self):
        self.sim_time += self.frame_dt
        arm, fingers = self.plan_target(self.sim_time)
        self.target[:6] = arm
        self.target[6:8] = fingers
        self.control.joint_target_q.assign(self.target)
        self.collision_pipeline.collide(self.state_0, self.contacts)
        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0
        self.max_cube_height = max(self.max_cube_height, float(self.state_0.body_q.numpy()[self.cube][2]))

    def test_final(self):
        body_q = self.state_0.body_q.numpy()
        cube = body_q[self.cube]
        assert np.isfinite(body_q).all(), "YAM body poses must be finite"
        assert self.max_cube_height > 0.08, f"the cube was not lifted (highest centre {self.max_cube_height:.3f} m)"
        miss = np.linalg.norm(cube[:2] - np.array(PLACE))
        assert miss < 0.025, f"the cube landed {miss:.3f} m from the target"
        assert abs(cube[2] - CUBE_HALF) < 0.003, f"the cube is not resting on the ground (centre at {cube[2]:.3f} m)"

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_0)
        self.viewer.end_frame()


if __name__ == "__main__":
    viewer, args = newton.examples.init()
    newton.examples.run(Example(viewer, args), args)
