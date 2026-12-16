import hashlib
import unittest
from pathlib import Path

import numpy as np

from Video2Sim.retargeting.source_reference import (
    check_source,
    contact_clock,
    match_clock,
    resample_scene,
)


class AlignmentTests(unittest.TestCase):
    def test_provenance(self):
        actual = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.assertEqual(check_source(__file__, actual), actual)
        with self.assertRaises(ValueError):
            check_source(__file__, "0" * 64)

    def test_contact_order_and_tail(self):
        mapping = contact_clock(101, 301, [(0, 0), (30, 80), (100, 190)])
        self.assertTrue(np.all(np.diff(mapping) > 0))
        np.testing.assert_allclose(mapping[[0, 30, 100]], [0, 80, 190])
        with self.assertRaises(ValueError):
            contact_clock(101, 301, [(0, 0), (30, 80), (100, 75)])

    def test_rate_conversion(self):
        line = np.ones((10, 3))
        np.testing.assert_allclose(match_clock(line, line, 30, 30), np.arange(10))
        with self.assertRaises(ValueError):
            match_clock(line, line, 0, 30)

    def test_preserve_quaternion_and_relative_pose(self):
        import mujoco

        m = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body><freejoint/><geom size=".1"/></body><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
        )
        q = np.tile(m.qpos0, (2, 1))
        q[1, [0, 7]] = 1
        q[:, 7] += 0.5
        q[1, 10] = -1
        out = resample_scene(m, q, [0, 0.5, 1])
        np.testing.assert_allclose(out[:, 7] - out[:, 0], 0.5)
        np.testing.assert_allclose(np.linalg.norm(out[:, 10:14], axis=1), 1)
