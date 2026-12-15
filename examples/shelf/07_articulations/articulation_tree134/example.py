# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Tree134
#
# A free torso box with five revolute chains (two legs, two arms, a neck) of alternating x / y hinges:
# 134 DOFs in one articulation, self-collision on. --env ground stands it 5 cm above a ground plane and lets
# it collapse; --env air lets it fall freely. No loops: the work is the articulated-body mass solve of a
# wide tree under an 850:1 torso-to-link mass ratio.
#
# The scene comes from common/largeart_scenes.py (the large-articulation scaling study's tree134).
# check scores the study's tier H: penetration and the trajectory against reference_<env>.npz.
#
# Command: python -m shelf run articulation_tree134 [--env air --solver steel_air]
#
###########################################################################

from typing import ClassVar

import newton.examples

from common.largeart_scenes import LargeArticulationExample


class Example(LargeArticulationExample):
    file = __file__
    scene = "tree"
    size = 128  # revolute DOFs: 6 + 128 = 134 DOFs
    camera: ClassVar = {"eye": (2.4, -2.8, 1.3), "target": (0.0, 0.0, 0.5)}
    max_trajectory_error: ClassVar = {"ground": 66e-3, "air": 10.2e-3}  # [m] the study's tier-H bounds


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
