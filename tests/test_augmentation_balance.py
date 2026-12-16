"""Small free-root tests for pressure, timing and support loss."""

import unittest

import mujoco as mj
import numpy as np

from DataAugment.balance import screen
from Video2Sim.retargeting.balance import audit, balance_trace, derivatives


class BalanceTests(unittest.TestCase):
    def setUp(self):
        soles = ""
        for side, y in (("left", 0.1), ("right", -0.1)):
            spheres = "".join(
                f'<geom type="sphere" pos="{x} {dy} 0" size=".005" mass=".01"/>'
                for x in (-0.1, 0.1)
                for dy in (-0.04, 0.04)
            )
            soles += f'<body name="{side}_ankle_roll_link" pos="0 {y} -.695">{spheres}</body>'
        self.m = mj.MjModel.from_xml_string(f"""<mujoco><worldbody>
        <geom type="plane" size="2 2 .1"/>
        <body name="pelvis" pos="0 0 .7"><freejoint/><geom type="sphere" size=".1" mass="35"/>
        {soles}</body>
        <body name="payload" pos=".4 0 .5"><freejoint/><geom type="sphere" size=".03" mass="5"/></body>
        </worldbody></mujoco>""")
        self.t = np.arange(12) / 30
        self.q = np.tile(self.m.qpos0, (len(self.t), 1))

    def test_static_support_and_payload_wrench(self):
        self.assertTrue(screen(self.m, self.q, self.t, [], 9)["passed"])
        e = {
            "kind": "grasp",
            "target_body": self.m.body("payload").id,
            "start_frame": 0,
            "end_frame": 12,
            "opening_frame": 5,
        }
        _, zmp, *_ = balance_trace(self.m, self.q, self.t, [e, e])
        np.testing.assert_allclose(zmp[:5, 0], 0.4 * 5 / 40.08, atol=1e-7)
        np.testing.assert_allclose(zmp[5:, 0], 0.0, atol=1e-7)

    def test_accelerating_pelvis_and_missing_support_fail(self):
        self.q[4, 0] = 0.01
        self.assertGreater(audit(self.m, self.q, self.t, [])["zmp"]["outside_frames"], 0)
        self.q[:, 2] += 0.04
        with self.assertRaisesRegex(ValueError, "balance failed"):
            screen(self.m, self.q, self.t, [], 9)
        self.assertEqual(audit(self.m, self.q, self.t, [])["zmp"]["unresolved_frames"], 12)

    def test_nonuniform_clock(self):
        t = self.t**2
        self.q[:, 0] = 0.5 * t * t
        _, a = derivatives(self.m, self.q, t)
        np.testing.assert_allclose(a[:, 0], 1.0)
        with self.assertRaises(ValueError):
            derivatives(self.m, self.q, -t)
