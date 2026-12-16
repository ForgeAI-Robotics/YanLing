import unittest

import numpy as np

from Video2Sim.simulation.goals import box_container, containment


class ContainmentTests(unittest.TestCase):
    def setUp(self):
        import mujoco

        self.mujoco = mujoco
        walls = {
            "bottom": ("0 0 .01", ".11 .11 .01"),
            "left": ("-.11 0 .1", ".01 .11 .1"),
            "right": (".11 0 .1", ".01 .11 .1"),
            "front": ("0 -.11 .1", ".11 .01 .1"),
            "back": ("0 .11 .1", ".11 .01 .1"),
        }
        geoms = "".join(
            f'<geom name="container_{n}" type="box" pos="{p}" size="{s}"/>'
            for n, (p, s) in walls.items()
        )
        self.model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body name="container" pos="1 2 0" euler="0 0 45">'
            + geoms
            + '</body><body name="object_ball" pos="1 2 .05"><freejoint/>'
            '<geom type="sphere" size=".02" mass=".01"/></body></worldbody></mujoco>'
        )
        self.data = mujoco.MjData(self.model)
        self.object_body = self.model.body("object_ball").id
        self.region = box_container(self.model, "container")

    def test_contained_object_in_rotated_container(self):
        self.mujoco.mj_forward(self.model, self.data)
        self.assertTrue(containment(self.model, self.data, self.object_body, self.region)["passed"])

    def test_center_inside_but_surface_crossing_wall_is_rejected(self):
        self.data.qpos[:3] = [1 + 0.095 / np.sqrt(2), 2 + 0.095 / np.sqrt(2), 0.05]
        self.mujoco.mj_forward(self.model, self.data)
        self.assertFalse(
            containment(self.model, self.data, self.object_body, self.region)["passed"]
        )

    def test_object_below_bottom_is_rejected(self):
        self.data.qpos[2] = 0.01
        self.mujoco.mj_forward(self.model, self.data)
        self.assertFalse(
            containment(self.model, self.data, self.object_body, self.region)["passed"]
        )

    def test_unknown_destination_is_not_guessed(self):
        self.assertIsNone(box_container(self.model, "missing"))

    def test_release_above_opening(self):
        from Video2Sim.simulation.goals import release_alignment

        self.data.qpos[:3] = [1., 2., .30]
        self.mujoco.mj_forward(self.model, self.data)
        result = release_alignment(self.model, self.data, self.object_body, self.region)
        self.assertTrue(result["passed"])
        np.testing.assert_allclose(result["footprint_offset_from_opening_center_m"], [0, 0])

    def test_release_center_alone_cannot_hide_a_sidewall_miss(self):
        from Video2Sim.simulation.goals import release_alignment

        self.data.qpos[:3] = [1 + .095 / np.sqrt(2), 2 + .095 / np.sqrt(2), .30]
        self.mujoco.mj_forward(self.model, self.data)
        result = release_alignment(self.model, self.data, self.object_body, self.region)
        self.assertFalse(result["passed"])
        self.assertGreater(np.linalg.norm(result["required_translation_m"]), .01)

    def test_release_with_lateral_velocity_can_hit_the_rim(self):
        from Video2Sim.simulation.goals import release_alignment

        self.data.qpos[:3] = [1., 2., .45]
        self.mujoco.mj_forward(self.model, self.data)
        result = release_alignment(self.model, self.data, self.object_body, self.region,
                                   velocity=np.array([.65, 0., 0.]))
        self.assertTrue(result["gravity_projection_passed"])
        self.assertFalse(result["passed"])
        self.assertGreater(result["flight_time_to_rim_s"], .15)

    def test_release_feedback_requires_contact_and_limits_the_step(self):
        from Video2Sim.simulation.goals import release_feedback

        report = {
            "held_contact_fraction": .99,
            "release_alignment": [{"measured_detachment_frame": 133,
                                   "measured": {"required_translation_m": [0., .06, 0.]}}],
        }
        np.testing.assert_allclose(release_feedback(report), [0., .045, 0.])
        self.assertIsNone(release_feedback({**report, "held_contact_fraction": .4}))
