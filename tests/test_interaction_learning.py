"""Local grasp edits, ego-frame invariance and differentiable policy updates."""

import unittest
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import torch

from DataAugment.grasp import release_checks, transfer
from Policy.learning import Learner
from Policy.simulation import object_state

XML = """<mujoco><compiler angle="radian"/><worldbody>
<body name="pelvis" pos="0 0 1"><freejoint/><geom size=".02"/>
<body name="arm"><joint name="right_shoulder_yaw_joint" axis="0 0 1" range="-1 1"/>
<geom size=".01"/><body name="right_o6_hand_base_link" pos=".5 0 0">
<joint name="right_wrist_yaw_joint" axis="0 0 1" range="-1 1"/><geom size=".01"/>
<body name="finger"><joint name="right_o6_index_mcp_pitch"/><geom size=".005"/></body>
</body></body></body>
<body name="object_cup" pos=".55 0 1"><freejoint/><geom size=".02"/></body>
</worldbody></mujoco>"""


class InteractionTests(unittest.TestCase):
    def setUp(self):
        self.m = mujoco.MjModel.from_xml_string(XML)
        self.times = np.linspace(0, 1, 51)
        self.q = np.tile(self.m.qpos0, (51, 1))
        self.q[:, 9] = np.linspace(0.5, 0, 51)
        self.event = {
            "effector": "right_hand",
            "target_body": self.m.body("object_cup").id,
            "kind": "grasp",
            "start_frame": 12,
            "opening_frame": 40,
            "end_frame": 44,
        }

    def test_transfer(self):
        q, audit = transfer(self.m, self.q, self.times, [self.event], [0, 0.01])
        self.assertLess(audit["peak_position_error_m"], 0.002)
        np.testing.assert_allclose(q[:, 9], self.q[:, 9])
        np.testing.assert_allclose(q[40:], self.q[40:])
        np.testing.assert_allclose(q[:, :7], self.q[:, :7])
        np.testing.assert_allclose(q[12, 11], 0.01)
        self.assertGreater(q[12, 7], 0)
        np.testing.assert_array_equal(self.q[:, 11], 0)

    def test_unreachable_and_multiple(self):
        with self.assertRaisesRegex(ValueError, "Unreachable"):
            transfer(self.m, self.q, self.times, [self.event], [0.03, 0])
        _, audit = transfer(self.m, self.q, self.times, [self.event] * 2, [0.02, 0])
        self.assertIsNone(audit)

    def test_release_requires_loss_of_contact(self):
        q = self.q.copy()
        q[:, 10] = 0.529
        checks = release_checks(self.m, q, self.times, [self.event])
        self.assertFalse(checks[0]["passed"])
        q[42:, 10] = 0.58
        checks = release_checks(self.m, q, self.times, [self.event])
        self.assertEqual(checks[0]["detachment_frame"], 42)

    def test_heading_invariance(self):
        d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, d)
        initial = object_state(d, ["object_cup"], [])
        d.qpos[:2] = [2, 3]
        d.qpos[10:12] = [2, 3.55]
        d.qpos[3:7] = d.qpos[13:17] = np.array([1, 0, 0, 1]) / np.sqrt(2)
        mujoco.mj_forward(self.m, d)
        np.testing.assert_allclose(object_state(d, ["object_cup"], []), initial, atol=1e-8)
        d.qpos[11] += 0.04
        mujoco.mj_forward(self.m, d)
        self.assertAlmostEqual(object_state(d, ["object_cup"], [])[0], initial[0] + 0.04)

    def test_train_only_on_complete_dataset(self):
        from yanling.__main__ import main

        run = Path("/test/run")
        report = "data-augment/search/results/result.json"
        state = {
            "requested_through": "data-augment",
            "request": {"routes": ["search"]},
            "status": "complete",
            "stages": {"data-augment/search": {"status": "dataset_ready", "report": report}},
        }
        with (
            patch("sys.argv", ["yanling", "--train-episodes", "3"]),
            patch("yanling.__main__.execute", return_value=(run, state)),
            patch("Policy.__main__.main") as train,
        ):
            self.assertEqual(main(), 0)
            train.assert_called_once_with([str(run / report), "--episodes", "3"])
            state["status"] = "partial"
            with self.assertRaises(SystemExit):
                main()
            train.assert_called_once()

    def test_policy_steps(self):
        torch.manual_seed(11)
        learner = Learner(98, np.tile([-1, 1], (41, 1)), "cpu")
        tape = [torch.randn(n, k) * 0.1 for n, k in [(9, 98), (8, 41), (8, 41), (8, 98)]]
        args = (tape[0][0], tape[3][0], tape[2][0])
        learner.update(tape, 3, batch=4, warmup=True)
        self.assertEqual(learner.actor(*args).abs().max().item(), 0)
        loss = learner.update(tape, 3, batch=4)
        self.assertTrue(np.isfinite(loss["imagined_cost"]))
        self.assertGreater(learner.actor(*args).abs().max().item(), 0)
        self.assertTrue((learner.actor(*args).abs() <= learner.actor.limit).all())
        self.assertTrue(all(p.requires_grad for p in learner.dynamics.parameters()))
