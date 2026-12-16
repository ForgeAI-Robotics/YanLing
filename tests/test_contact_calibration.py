import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from Video2Sim.retargeting.calibration import calibrate, prepare_motion


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
        <body><joint name="left_wrist_roll_joint"/><geom size=".02"/></body>
        <body><joint name="right_o6_thumb"/><geom size=".02"/></body>
        <body name="object_test"><joint name="hinge"/><geom type="sphere" pos="0 0 .1" size=".02"/><geom size=".02"/></body>
        </worldbody></mujoco>""")
        self.q = np.zeros((25, 3))
        self.q[12, :] = 1
        self.t = np.arange(len(self.q)) / 30
        self.event = {
            "effector": "right_hand",
            "confidence": 1.0,
            "target_body": 3,
            "point_local_m": [0.02, 0, 0],
            "start_frame": 6,
            "end_frame": 18,
            "kind": "grasp",
        }

    def test_no_change_to_specialized_grip_or_object(self):
        q = prepare_motion(self.model, self.q, self.t, "right_hand")
        self.assertLess(q[12, 0], 1)
        np.testing.assert_array_equal(q[:, 1:], self.q[:, 1:])
        result, log = calibrate(self.model, q, self.t, [self.event], protected="right_hand")
        np.testing.assert_array_equal(result, q)
        self.assertEqual(log, [])

    def test_surface_and_window(self):
        with patch("Video2Sim.retargeting.calibration.repair_arm") as solve:
            solve.side_effect = lambda m, q, *args, **kwargs: (q, {"selected": 0})
            calibrate(self.model, self.q, self.t, [self.event])
            args = solve.call_args.args
            np.testing.assert_array_equal(args[4], [3])
            self.assertEqual(args[5].sum(), 12)
            self.assertFalse(args[5][0] or args[5][-1])
            self.assertTrue(solve.call_args.kwargs["adapt_digits"])

    def test_no_attraction_for_release_or_uncertain_contacts(self):
        for override in ({"kind": "release"}, {"status": "uncertain"}, {"confidence": 0.2}):
            result, log = calibrate(self.model, self.q, self.t, [{**self.event, **override}])
            self.assertEqual(log, [])
            np.testing.assert_array_equal(result, self.q)
