import unittest

import numpy as np

from Video2Sim.perception.stabilize import stabilize


class StabilizationTests(unittest.TestCase):
    def test_dropout_holds_only_observed_hand_and_limits_reacquisition(self):
        fingers = np.zeros((3, 2, 45))
        fingers[0, 0, 0] = 0.4
        fingers[2, 0, 0] = 2.0
        motion = {
            "time_s": np.arange(3) * 0.02,
            "translation": np.zeros((3, 3)),
            "root_axis_angle": np.zeros((3, 3)),
            "body_axis_angle": np.zeros((3, 63)),
            "hand_axis_angle": fingers,
            "hand_observed": np.array([[True, False], [False, False], [True, False]]),
        }
        result = stabilize(motion, {"finger_rad_s": 5.0})
        np.testing.assert_array_equal(result["hand_held"][1], [True, False])
        np.testing.assert_allclose(result["hand_axis_angle"][:, 0, 0], [0.4, 0.4, 0.5])
