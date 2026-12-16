import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from Video2Sim.simulation.motor_balance import assess_balance


class MotorBalanceTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(91) / 30
        self.ref = np.tile([0, 0, 0.78, 1, 0, 0, 0], (len(self.t), 1))
        self.ref[10:50, 2] = 0.4

    def test_planned_kneel_with_small_phase_lag(self):
        q = np.roll(self.ref, 2, axis=0)
        record = assess_balance(self.ref, q, self.t, [])
        self.assertIsNone(record["fall_frame"])
        self.assertTrue(record["terminal_stance"]["passed"])

    def test_recovery_failure_and_contact(self):
        q = self.ref.copy()
        q[50:, 2] = 0.4
        report = assess_balance(self.ref, q, self.t, [])
        self.assertEqual(report["fall_frame"], 50)
        self.assertFalse(report["terminal_stance"]["passed"])
        report = assess_balance(self.ref, q, self.t, [], {"frame": 25, "body": "torso_link"})
        self.assertEqual(report["fall_reasons"], ["body_floor_contact"])

    def test_drift_is_not_a_fall_and_backtracking_is_not_a_stop(self):
        q = self.ref.copy()
        q[-19:, 0] = np.sin(np.linspace(0, np.pi, 19)) * 0.2
        report = assess_balance(self.ref, q, self.t, [])
        self.assertIsNone(report["fall_frame"])
        self.assertFalse(report["terminal_stance"]["passed"])
        self.assertFalse(assess_balance(q, q, self.t, [])["terminal_stance"]["required"])

    def test_tilt_and_wrapped_heading(self):
        q = self.ref.copy()
        self.ref[:, 3:] = Rotation.from_euler("z", 179, degrees=True).as_quat()[[3, 0, 1, 2]]
        q[:, 3:] = Rotation.from_euler("z", -179, degrees=True).as_quat()[[3, 0, 1, 2]]
        q[40:50, 3:] = Rotation.from_euler("x", 55, degrees=True).as_quat()[[3, 0, 1, 2]]
        events = [{"kind": "grasp", "effector": "right_hand", "start_frame": 32}]
        report = assess_balance(self.ref, q, self.t, events)
        self.assertAlmostEqual(report["grasp_alignment"][0]["heading_error_deg"], 2)
        self.assertEqual(report["fall_frame"], 40)
