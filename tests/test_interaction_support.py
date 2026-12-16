import unittest

import numpy as np

from Text2Video.interaction.support import mass_center_proxy, support_planes


class SupportTests(unittest.TestCase):
    def test_swing_foot_does_not_enlarge_support(self):
        left = np.array([[0, 0], [0.1, 0], [0.1, 0.1], [0, 0.1]])
        right = left + [0.3, 0]
        planes = support_planes(left, right, np.zeros((2, 2)), [True, False])
        margin = (planes[..., :2] @ [0.2, 0.05] + planes[..., 2]).max(axis=1)
        self.assertAlmostEqual(max(0, margin[0]), 0)
        self.assertAlmostEqual(margin[1], 0.1)

    def test_only_sole_samples_over_pedal_contribute(self):
        left = np.array([[0, 0], [0.1, 0], [0.1, 0.1], [0, 0.1]])
        right = left + [0.3, 0]
        pedal = np.array([[[0.29, -0.01], [0.32, -0.01], [0.32, 0.11], [0.29, 0.11]]])
        planes = support_planes(left, right, [[0, 0]], [True], pedal_tops=pedal, on_pedal=[True])
        outside = (planes[0, :, :2] @ [0.35, 0.05] + planes[0, :, 2]).max()
        self.assertGreater(outside, 0.04)

    def test_center_translates_with_body(self):
        rng = np.random.default_rng(5)
        joints = rng.normal(size=(10, 22, 3))
        shift = np.array([0.3, -0.1, 2.0])
        np.testing.assert_allclose(
            mass_center_proxy(joints + shift), mass_center_proxy(joints) + shift
        )
