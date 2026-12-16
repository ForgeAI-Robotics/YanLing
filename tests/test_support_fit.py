"""Interaction support regression checks independent of the G1 assets."""

import unittest

import mujoco as mj
import numpy as np

from Video2Sim.retargeting.stabilize import boundaries, seat_mechanism, stabilize


class SupportFitTests(unittest.TestCase):
    def test_pressure_margin_is_interior_and_translation_invariant(self):
        p = np.array([[-0.1, -0.05], [0.1, -0.05], [0.1, 0.05], [-0.1, 0.05]])
        for shift in (np.zeros(2), np.array([0.2, -0.7])):
            a, b = boundaries(p + shift)
            self.assertTrue(np.all(a @ shift < b))
            self.assertFalse(np.all(a @ (p[0] + shift) <= b))
        self.assertIsNone(boundaries(p[:2]))

    def test_stop_requires_a_nearly_complete_linked_press(self):
        model = mj.MjModel.from_xml_string("""<mujoco>
        <compiler angle="radian"/><worldbody>
        <body name="pedal"><joint name="p" range="0 .19"/><geom size=".02"/></body>
        <body name="lid"><joint name="l" range="0 1.42"/><geom size=".03"/></body>
        </worldbody><equality><joint joint1="l" joint2="p" polycoef="0 7.2 0 0 0"/></equality>
        </mujoco>""")
        event = {
            "kind": "press",
            "target_body": model.body("pedal").id,
            "start_frame": 1,
            "end_frame": 4,
        }
        q = np.array([0, 0.1, 0.183, 0.1, 0])[:, None] * np.array([1, 7.2])
        for events, scale in [([], 1), ([event], 0.5)]:
            np.testing.assert_array_equal(seat_mechanism(model, q * scale, events), q * scale)
        fixed = seat_mechanism(model, q, [event])
        self.assertAlmostEqual(fixed[2, 0], 0.19)
        np.testing.assert_allclose(fixed[:, 1], 7.2 * fixed[:, 0])
        self.assertAlmostEqual(q[2, 0], 0.183)

    def test_irregular_clock_rejected_before_linearization(self):
        with self.assertRaisesRegex(ValueError, "uniform"):
            next(stabilize(None, None, np.array([0, 0.03, 0.05, 0.10]), []))

    def test_left_hand_anchor_is_independent_of_right_ankle(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from Video2Sim.retargeting.human_prior import ANCHORS
        from Video2Sim.retargeting.stabilize import fit_supported

        model = SimpleNamespace(njnt=0)
        q = np.zeros((5, 7))
        initial = np.zeros((5, len(ANCHORS), 3))
        changed = initial.copy()
        changed[:, ANCHORS.index("right_ankle_roll_link"), 1] = 0.025
        directions = np.ones((5, 1, 3)) / np.sqrt(3)
        events = [{"effector": "left_hand", "start_frame": 0, "end_frame": 5}]
        with (
            patch(
                "Video2Sim.retargeting.stabilize.audit",
                side_effect=[{"passed": False}, {"passed": True}],
            ),
            patch("Video2Sim.retargeting.stabilize.stabilize", return_value=[q.copy()]),
            patch(
                "Video2Sim.retargeting.human_prior.measure",
                side_effect=[(directions, initial, None), (directions, changed, None)],
            ),
            patch(
                "Video2Sim.retargeting.temporal.motion_metrics",
                return_value={"body_max_acceleration_rad_s2": 1.0},
            ),
            patch(
                "Video2Sim.retargeting.stabilize.mj.MjData",
                return_value=SimpleNamespace(qpos=q[0].copy(), contact=[]),
            ),
            patch("Video2Sim.retargeting.stabilize.mj.mj_fwdPosition"),
        ):
            _, report = fit_supported(model, q, np.arange(5) / 30, events)
        self.assertTrue(report["passed"])
        self.assertEqual(report["attempts"][0]["peak_palm_change_m"], 0)
