import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from Video2Sim.simulation.boneseed import goal_windows, require_manipulation


class BoneseedCommandTests(unittest.TestCase):
    def test_native_goal_order_and_clip_end_padding(self):
        pos = np.array([[0.0, 0.0, 0.8], [0.0, 0.02, 0.8]])
        heading = Rotation.from_euler("z", [90, 90], degrees=True)
        joints = np.zeros((2, 29))
        joints[1, 0] = 0.1
        goal = goal_windows(pos, heading, joints, np.zeros(29)).reshape(2, 10, 68)
        np.testing.assert_allclose(goal[0, 0, [0, 29, 60, 64, 67]], [0, 5, -1, 1, 0.8])
        np.testing.assert_allclose(goal[0, 1:], np.repeat(goal[1, :1], 9, axis=0))
        self.assertEqual(goal[1, 0, 29], 0)

    def test_absent_interaction_evidence_cannot_pass(self):
        report = {
            "acceptance_checks": {"free_base_balance": True},
            "contact_point_checks": [],
            "mechanism_results": {},
            "goal_results": {},
            "release_alignment": [],
        }
        self.assertFalse(require_manipulation(report)["passed"])
