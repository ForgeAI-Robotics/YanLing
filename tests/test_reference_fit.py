"""Regression tests for the controller-independent G1 fit."""

import unittest
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from Video2Sim.retargeting.reference_fit import limit_acceleration, refine_reference
from Video2Sim.retargeting.surface_repair import toward_surface
from Video2Sim.retargeting.temporal import motion_metrics


class ReferenceFitTests(unittest.TestCase):
    def setUp(self):
        self.model = mj.MjModel.from_xml_string("""
        <mujoco><compiler angle="radian"/><worldbody>
          <body name="pelvis" pos="0 0 .7"><freejoint/><geom size=".03"/>
            <body pos="0 0 .1"><joint name="knee" range="-1 1"/><geom size=".02"/></body>
            <body pos="0 .1 0"><joint name="left_o6_a" range="0 1"/><geom size=".02"/></body>
            <body pos="0 -.1 0"><joint name="left_o6_b" range="0 1"/><geom size=".02"/></body>
          </body>
          <body name="lid"><joint name="lid_hinge"/><geom size=".1"/></body>
        </worldbody><equality>
            <joint joint1="left_o6_b" joint2="left_o6_a" polycoef="0 2 0 0 0"/>
        </equality></mujoco>""")

    def test_linkage_motion_budget_and_scene_identity(self):
        m = self.model
        q = np.tile(m.qpos0, (11, 1))
        q[5, 7] = 0.07
        q[5, 8] = 0.06
        q[5, -1] = 1
        start = q.copy()
        result = refine_reference(m, q, 30)
        np.testing.assert_array_equal(start, q)
        np.testing.assert_array_equal(result[:, :7], q[:, :7])
        np.testing.assert_array_equal(result[:, -1], q[:, -1])
        np.testing.assert_allclose(result[:, 9], 2 * result[:, 8])
        info = motion_metrics(m, result, np.arange(len(q)) / 30)
        self.assertLessEqual(info["body_max_acceleration_rad_s2"], 35)
        self.assertLessEqual(info["hand_max_acceleration_rad_s2"], 60)

    def test_incompatible_bounds_are_rejected(self):
        q = np.array([[0.0], [2.0], [0.0]])
        with self.assertRaises(ValueError):
            limit_acceleration(q, 0.02, q, q)

    def test_closest_points_independent_of_dispatch_order(self):
        data = SimpleNamespace(geom_xpos=np.array([[0.0, 0, 0], [1.0, 0, 0]]))
        segment = np.array([[0.49, 0.0, 0.0], [0.51, 0.0, 0.0]])
        for pair in (segment, segment[::-1]):
            x, n = toward_surface(data, 0, 1, pair.flatten(), 0.02)
            np.testing.assert_allclose(x, segment[0])
            np.testing.assert_allclose(n, [1, 0, 0])
