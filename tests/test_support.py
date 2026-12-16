import unittest

import numpy as np

from Video2Sim.retargeting.support import smooth_upper, swing_path


class CalibrationTests(unittest.TestCase):
    def test_swing_and_stance(self):
        path = swing_path(10, [0, 0, 0, 175], [(2, 6, [0.25, 0, 0, -175], 0.06)])
        np.testing.assert_allclose(path[:3, :3], 0)
        np.testing.assert_allclose(path[6:, 0], 0.25)
        np.testing.assert_allclose(path[4], [0.125, 0, 0.06, 180])
        with self.assertRaises(ValueError):
            swing_path(4, [0] * 4, [(2, 4, [0] * 4, 0)])

    def test_filter_scope(self):
        import mujoco

        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body><joint name="left_wrist_roll_joint"/>'
            '<geom size=".1"/></body><body><joint name="pedal_hinge"/>'
            '<geom size=".1"/></body></worldbody></mujoco>'
        )
        q = np.zeros((30, 2))
        q[15] = 1
        out = smooth_upper(model, q, 30)
        self.assertLess(out[15, 0], 0.5)
        np.testing.assert_array_equal(out[:, 1], q[:, 1])
