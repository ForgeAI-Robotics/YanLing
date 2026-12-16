"""CPU-only regression checks for contact-preserving handoffs."""

import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from DataAugment.handoff import LIMITS, approach_clock, assess, select, window_end
from Video2Sim.simulation.contact_audit import ContactAudit
from Video2Sim.simulation.g1 import JOINT_NAMES


def model():
    joints = "".join(
        f'<body><joint name="{joint}"/><geom type="sphere" size=".01"/></body>'
        for joint in JOINT_NAMES
    )
    feet = "".join(
        f'<body name="{side}_ankle_roll_link" pos="0 {y} -.70">'
        '<geom type="sphere" pos=".10 0 0" size=".02"/>'
        '<geom type="sphere" pos="-.10 0 0" size=".02"/></body>'
        for side, y in (("left", 0.1), ("right", -0.1))
    )
    return mj.MjModel.from_xml_string(
        '<mujoco><worldbody><geom type="plane" size="2 2 .1"/>'
        '<body name="pelvis" pos="0 0 .719"><freejoint/>'
        '<geom type="sphere" size=".03"/><body name="torso_link"/>'
        f'{joints}{feet}</body><body name="object" pos=".5 0 .1">'
        '<freejoint/><geom type="sphere" size=".05"/></body></worldbody></mujoco>'
    )


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.m = model()
        self.q = np.tile(self.m.qpos0, (60, 1))
        self.times = np.arange(60) / 30
        self.obj = self.m.body("object").id

    def test_clock_preserves_contact_schedule_and_suffix(self):
        events = [
            {"source": "stance_approach_foot_ik", "start_frame": 0, "end_frame": 15},
            {"start_frame": 0, "opening_frame": 21, "end_frame": 42},
            {"start_frame": 25, "end_frame": 29},
        ]
        events.append({"kind": "support", "target_body": 0, "start_frame": 15, "end_frame": 24})
        self.assertEqual(window_end(self.times, events, 15), 21)
        t = approach_clock(self.times, 17, 0.88)
        self.assertTrue(np.all(np.diff(t) > 0))
        np.testing.assert_allclose(np.diff(t[17:]), np.diff(self.times[17:]))
        self.assertLess(t[17], self.times[17])

    def test_relative_offset_and_support(self):
        q = self.q.copy()
        addr = self.m.body("object").jntadr[0]
        q[:, self.m.jnt_qposadr[addr]] += 0.06
        failed = assess(self.m, self.q, self.times, q, 15, [], self.obj)
        self.assertFalse(failed["passed"])
        q[:, 0] += 0.06
        self.assertTrue(assess(self.m, self.q, self.times, q, 15, [], self.obj)["passed"])
        q[:, 2] += 0.02
        self.assertFalse(assess(self.m, self.q, self.times, q, 15, [], self.obj)["near_floor"])

    def test_never_cross_contact_or_accept_one_lucky_frame(self):
        q = self.q.copy()
        q[:18, 0] += 0.05
        result = assess(self.m, self.q, self.times, q, 15, [], self.obj)
        self.assertGreaterEqual(result["frame"], 20)
        self.assertTrue(result["passed"])
        events = [{"start_frame": 20, "end_frame": 22}]
        self.assertFalse(assess(self.m, self.q, self.times, q, 15, events, self.obj)["passed"])
        self.assertFalse(
            assess(self.m, self.q, self.times, q, 15, [], self.obj, entry=18)["passed"]
        )

    def test_reprobe_and_complete_failure(self):
        def probe(q, t, stop):
            observed = q[:stop].copy()
            if t[1] >= self.times[1]:
                observed[:, 0] += 2 * LIMITS["foot_m"]
            return observed

        before = self.q.copy()
        clock, decision = select(self.m, self.q, self.times, 15, [], self.obj, probe)
        self.assertTrue(decision["passed"])
        self.assertEqual(len(decision["trials"]), 2)
        self.assertLess(clock[15], self.times[15])
        np.testing.assert_array_equal(before, self.q)
        _, failed = select(self.m, self.q, self.times, 15, [], self.obj, lambda q, t, stop: q[:3])
        self.assertFalse(failed["passed"])

    def test_sole_spheres_do_not_widen_user_point_contact(self):
        data = mj.MjData(self.m)
        mj.mj_forward(self.m, data)
        e = {
            "effector": "left_foot",
            "target_body": 0,
            "kind": "support",
            "start_frame": 0,
            "end_frame": 1,
            "point_local_m": [0, 0.1, 0],
            "sole_points_m": [[0.10, 0.1, 0], [-0.10, 0.1, 0]],
        }
        audit = ContactAudit(self.m, [e, {**e, "source": "stance_approach_foot_ik"}], 1)
        with patch("mujoco.mj_contactForce", side_effect=lambda *args: args[-1].fill(10)):
            audit.sample(data, 0)
        self.assertEqual([row["passed"] for row in audit.report()], [False, True])
