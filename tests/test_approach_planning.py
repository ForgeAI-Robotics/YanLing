import unittest

import numpy as np

from DataAugment.coverage import coverage, primary_target
from DataAugment.planning import plan
from DataAugment.transforms import parameters


class ApproachTests(unittest.TestCase):
    def test_foot_anchors_and_heading(self):
        feet = np.array([[0, 0.11, 0.035], [0, -0.11, 0.035]])
        for x, y, turn, n in [(0.075, 0.01, 0, 1), (0.335, 0.093, 13, 3), (0.674, -0.154, -19, 5)]:
            path, phases, shift, angles = plan(
                feet,
                np.tile(np.eye(3), (2, 1, 1)),
                np.array([0, 0, 0.76, 1, 0, 0, 0]),
                [-x, y],
                turn,
                0,
                1 / 30,
            )
            self.assertEqual(len(phases), n)
            np.testing.assert_allclose(path[-1, :, :3], feet, atol=1e-10)
            np.testing.assert_allclose(shift[0], [-x, y])
            self.assertAlmostEqual(np.degrees(angles[0]), turn)
            for side, start, end in phases:
                np.testing.assert_allclose(
                    np.ptp(path[start : end + 1, 1 - side], axis=0), 0, atol=1e-9
                )
                self.assertGreater(path[start:end, side, 2].max(), 0.07)

    def test_sampling_and_coverage(self):
        self.assertEqual(
            {v["approach_band"] for v in parameters(3, 7, 1)}, {"near", "medium", "far"}
        )
        self.assertEqual(
            primary_target(
                [
                    {"target_body": 5, "effector": "right_hand", "start_frame": 0},
                    {"target_body": 9, "effector": "right_foot", "start_frame": 42},
                ]
            ),
            9,
        )
        sample = {
            "accepted": True,
            "relative_start": {"target": "chair", "cell": [2, 1]},
            "name": "a",
        }
        self.assertEqual(coverage([sample, {**sample, "accepted": False}])[0]["samples"], ["a"])
