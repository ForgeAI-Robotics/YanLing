"""Small CPU-only regression cases for G1 training resets and handoff fitting."""

import unittest
from unittest.mock import patch

import numpy as np

from Policy import handoff
from Policy.stance import StandingStart, mj, request


def scene():
    limbs = ""
    for side, sign in (("left", 1), ("right", -1)):
        limbs += f"""
        <body pos="0 {0.11 * sign} 0">
            <joint name="{side}_hip_pitch_joint" axis="0 1 0"/>
            <joint name="{side}_hip_roll_joint" axis="1 0 0"/>
            <joint name="{side}_hip_yaw_joint" axis="0 0 1"/>
            <geom size=".01"/>
            <body pos="0 0 -.36">
                <joint name="{side}_knee_joint" axis="0 1 0"/><geom size=".01"/>
                <body pos="0 0 -.36" name="{side}_ankle_roll_link">
                    <joint name="{side}_ankle_pitch_joint" axis="0 1 0"/>
                    <joint name="{side}_ankle_roll_joint" axis="1 0 0"/>
                    <geom size=".035"/>
                </body>
            </body>
        </body>
        <body pos="0 {0.25 * sign} .2" name="{side}_o6_hand_base_link">
            <joint name="{side}_shoulder_pitch_joint" axis="0 1 0"/>
            <joint name="{side}_elbow_joint" axis="1 0 0"/>
            <geom size=".01"/>
        </body>"""
    m = mj.MjModel.from_xml_string(f"""
    <mujoco><compiler angle="radian"/><default><joint range="-2 2"/></default>
    <worldbody><geom type="plane" size="2 2 .1"/>
    <body name="pelvis" pos="0 0 .755" euler="0 0 1.2">
        <freejoint/><geom size=".02"/>{limbs}
    </body>
    <body name="reference_paper" pos=".5 0 1"><freejoint/><geom size=".01"/></body>
    </worldbody></mujoco>""")
    return m, m.qpos0.copy()


class StanceTests(unittest.TestCase):
    def test_ground_and_local_axes(self):
        m, q = scene()
        s = StandingStart(m, q)
        pose = s.solve(np.array([27, -3, 2, -10, 10]))
        self.assertIsNotNone(pose)
        np.testing.assert_array_equal(pose[-7:], q[-7:])
        self.assertTrue(s.grounded())
        np.testing.assert_allclose(s.data.xmat[s.feet].reshape(2, 3, 3), s.rot, atol=1e-4)
        a, b = s.data.xpos[s.feet]
        np.testing.assert_allclose(s.heading.inv().apply(a - b), [-0.03, 0.27, 0], atol=1e-5)
        np.testing.assert_array_equal(q, m.qpos0)
        q[2] += 0.02
        self.assertFalse(StandingStart(m, q).eligible)

    def test_paper_remains_in_hand_frame(self):
        m, q = scene()
        s = StandingStart(m, q, carry_paper=True)
        new = s.solve(np.array([23, 2, -2, -8, 8]))
        self.assertIsNotNone(new)
        np.testing.assert_allclose(
            s.hand_rot.inv().apply(q[-7:-4] - s.hand_pos),
            s.data.xmat[s.palm].reshape(3, 3).T @ (new[-7:-4] - s.data.xpos[s.palm]),
            atol=1e-7,
        )

    def test_holdout_and_reproducibility(self):
        np.testing.assert_array_equal(request(42, 0), request(42, 0))
        np.testing.assert_array_equal(request(2, 0, held_out=True), request(42, 0, held_out=True))
        self.assertFalse(np.array_equal(request(0, 0), request(0, 0, held_out=True)))

    def test_partial_reset_excludes_mid_motion(self):
        import torch

        from Policy.native.stance_bank import StanceBank

        bank = StanceBank.__new__(StanceBank)
        bank.poses = torch.arange(2 * 3 * 9).view(2, 3, 9, 1).float()
        bank.counts = torch.tensor([[0, 0, 0], [1, 3, 8]])
        q = torch.zeros(5, 1)
        with patch("torch.rand", return_value=torch.tensor([0.1, 0.99, 0.9])):
            bank.apply(
                q,
                torch.tensor([True, False, True, True, True]),
                torch.tensor([1, 1, 1, 0]),
                torch.tensor([0, 5, 0, 0]),
                1,
            )
        self.assertEqual(q.flatten().tolist(), [36.0, 0.0, 0.0, 39.0, 9.0])

    def test_handoff(self):
        joints = np.zeros((3, 4, 29))
        joints[:, :, 0] = np.arange(3)[:, None] * 0.1
        gravity = np.tile([0.0, 0.0, -1.0], (3, 1))
        model = handoff.fit(joints, 0 * joints, gravity, 2 * joints, 1e-10)
        cmd, q, v = handoff.predict(model, joints[1, 0], gravity[1])
        np.testing.assert_allclose(cmd, 2 * joints[1], atol=1e-6)
        np.testing.assert_allclose(q, joints[1], atol=1e-6)
        self.assertFalse(v.any())
        with self.assertRaises(ValueError):
            handoff.fit(joints, joints, gravity, joints * np.nan)
