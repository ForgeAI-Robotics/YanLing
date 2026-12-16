"""Motor consistency between body-tree and interleaved simulation order."""

import unittest

import numpy as np

from Video2Sim.simulation.boneseed import boneseed_motors
from Video2Sim.simulation.g1 import JOINT_NAMES, body_motors


class MotorProfile(unittest.TestCase):
    def test_order_and_profiles(self):
        base = body_motors()[1:]
        actual = boneseed_motors()
        for a, b in zip(actual, boneseed_motors(reversed(JOINT_NAMES)), strict=True):
            np.testing.assert_array_equal(a, b[::-1])
        for j, name in enumerate(JOINT_NAMES):
            expected = [v[j] for v in base]
            if "ankle" in name or name in ("waist_pitch_joint", "waist_roll_joint"):
                expected[2] = 35
            if "wrist_pitch" in name or "wrist_yaw" in name:
                expected = [0.002181 * (20 * np.pi) ** 2, 0.002181 * 80 * np.pi, 13.4]
            np.testing.assert_allclose([v[j] for v in actual], expected)

    def test_bad_mapping(self):
        with self.assertRaises(ValueError):
            boneseed_motors([JOINT_NAMES[0]] * 29)

    def test_native_gains_preserve_caps(self):
        baseline = boneseed_motors()
        matched = boneseed_motors(profile="native_pd")
        np.testing.assert_array_equal(matched[2], baseline[2])
        for i, name in enumerate(JOINT_NAMES):
            expected = [a[i] for a in baseline[:2]]
            if "hip_pitch" in name:
                expected = [40.17923863, 2.55788978]
            if "wrist_pitch" in name or "wrist_yaw" in name:
                expected = [16.77832748, 1.06814150]
            np.testing.assert_allclose([a[i] for a in matched[:2]], expected)
        reversed_profile = boneseed_motors(reversed(JOINT_NAMES), profile="native_pd")
        for a, b in zip(matched, reversed_profile, strict=True):
            np.testing.assert_array_equal(a, b[::-1])
        with self.assertRaises(ValueError):
            boneseed_motors(profile="unknown")
