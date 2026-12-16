import unittest

import numpy as np

from Video2Sim.evaluation.fidelity import BINDINGS, assess


class SourceFidelityTests(unittest.TestCase):
    def setUp(self):
        import mujoco

        names = [name for name, _ in BINDINGS]
        names += [side + "_o6_hand_base_link" for side in ("left", "right")]
        names += [
            side + "_o6_" + digit + "_distal"
            for side in ("left", "right")
            for digit in ("thumb", "index", "middle", "ring", "pinky")
        ]
        body = "".join(
            f'<body name="{name}"><geom type="sphere" size=".001" contype="0" conaffinity="0"/></body>'
            for name in names
        )
        self.model = mujoco.MjModel.from_xml_string(
            "<mujoco><worldbody>" + body + "</worldbody></mujoco>"
        )
        self.q = np.zeros((3, 0))
        self.times = np.arange(3, dtype=float)
        self.human = np.zeros((3, 55, 3))
        self.tips = np.tile(np.array([[-0.004, 0, 0.048]] + [[0.016, 0, 0.037]] * 4), (3, 2, 1, 1))

    def audit(self, *, events=(), observed=None):
        return assess(
            self.model,
            self.q,
            self.q,
            self.times,
            self.times,
            self.human,
            1.0,
            0.0,
            self.tips,
            np.ones((len(self.q), 2), bool) if observed is None else observed,
            events=events,
        )

    def test_matching_observations_pass(self):
        self.assertTrue(self.audit()["passed"])

    def test_one_wrong_finger_cannot_hide_in_average(self):
        self.tips[:, 1, 4, 0] += 0.08
        self.assertIn("right_hand_shape_disagrees_with_source", self.audit()["failure_codes"])

    def test_one_wrong_limb_cannot_hide_in_average(self):
        self.human[:, 21, 0] = 1.0
        self.assertIn("body_motion_disagrees_with_source", self.audit()["failure_codes"])

    def test_time_shift_is_not_aligned_away(self):
        result = assess(
            None, self.q, self.q, self.times, self.times + 0.1, None, 1.0, 0.0, None, None
        )
        self.assertFalse(result["passed"])
        self.assertIn("source_timeline_changed", result["failure_codes"])

    def test_short_missed_opening_fails_despite_small_clip_percentile(self):
        self.q = np.tile(self.q, (20, 1))
        self.times = np.arange(len(self.q)) / 30
        self.human = np.tile(self.human, (20, 1, 1))
        self.tips = np.tile(self.tips, (20, 1, 1, 1))
        self.tips[32, 1, 1, 0] += .04
        event = {"effector": "right_hand", "opening_frame": 28, "end_frame": 32}
        result = self.audit(events=[event])
        self.assertLess(max(result["hand_error_p95_m_by_digit"]["right"]), .03)
        self.assertIn("right_release_motion_disagrees_with_source", result["failure_codes"])
        self.assertEqual(result["hand_release_fidelity"][0]["worst_frame"], 32)
        self.assertEqual(result["hand_release_fidelity"][0]["worst_digit"], "index")

    def test_occluded_detachment_cannot_pass_release_check(self):
        event = {"effector": "right_hand", "opening_frame": 0, "end_frame": 2}
        visible = np.ones((3, 2), dtype=bool)
        visible[2, 1] = False
        self.assertIn("right_release_unobserved",
                      self.audit(events=[event], observed=visible)["failure_codes"])
