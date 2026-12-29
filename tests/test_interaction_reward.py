"""Shared contact reward, task phase gates and development feedback."""

import importlib.util
import unittest
from types import SimpleNamespace

from Policy.interaction.conditions import validation_cases
from Policy.interaction.reward_curriculum import RewardCurriculum


class FeedbackTests(unittest.TestCase):
    def report(self, task):
        rows = [
            {
                "name": c.name,
                "contact_ok": True,
                "progress_ok": False,
                "goal": False,
                "passed": False,
                "veto": [],
            }
            for c in validation_cases()
        ]
        return {"task": task, "mode": "validation", "iteration": 1000, "trials": rows}

    def test_same_feedback_and_limits(self):
        for task in ("jug", "bag", "panel"):
            controller = RewardCurriculum(task)
            report = self.report(task)
            for i in range(6):
                update = controller.update(dict(report, iteration=1000 * (1 + i)))
            self.assertEqual(update["focus"], "press")
            self.assertEqual(
                update["weights"], {"grasp": 0.8, "press": 1.4, "deposit": 1.0, "balance": 0.8}
            )
            for r in report["trials"]:
                r.update(progress_ok=True, goal=True, passed=True)
            controller.update(dict(report, iteration=7000))
            for r in report["trials"][:2]:
                r.update(passed=False)
            rollback = controller.update(dict(report, iteration=8000))
            self.assertTrue(rollback["restored_for_regression"])
            self.assertEqual(set(rollback["weights"].values()), {1.0})

    def test_reject_held_out_or_missing_trials(self):
        report = self.report("bag")
        for change in [{"mode": "full"}, {"task": "jug"}, {"trials": report["trials"][:-1]}]:
            with self.assertRaises(ValueError):
                RewardCurriculum("bag").update(dict(report, **change))
        for field in ("perturbed", "blocked", "mask_objects"):
            with self.assertRaises(ValueError):
                RewardCurriculum().update({field: True, "trials": [{}] * 51})


@unittest.skipUnless(importlib.util.find_spec("mujoco_warp"), "Native BONES runtime")
class RewardTests(unittest.TestCase):
    def test_object_relative_fingers(self):
        import torch

        from Policy.interaction.finger_geometry import in_object

        fingers = torch.randn(2, 2, 5, 3, dtype=torch.double, requires_grad=True)
        obj = torch.tensor([[1.0, 2.0, -3.0, 0.5, 0.5, -0.5, 0.5]], dtype=torch.double).repeat(2, 1)
        wrists = obj[:, None, :].repeat(1, 2, 1)
        local = in_object(fingers, wrists, obj)
        torch.testing.assert_close(local, fingers)
        local.sum().backward()
        torch.testing.assert_close(fingers.grad, torch.ones_like(fingers))

    def test_grip_opposition_slip_and_tilt(self):
        import torch

        from Policy.interaction.interaction_reward import grip_quality, stability

        centre = torch.zeros(1, 1, 3)
        points = torch.zeros(1, 5, 3)
        points[:, :, 0] = 0.02
        points[:, 0, 0] = -0.02
        good = grip_quality(points, points, centre)
        same_side = points.abs()
        self.assertGreater(good.item(), grip_quality(same_side, same_side, centre).item())
        slip = (points + 0.06).requires_grad_()
        score = grip_quality(slip, points, centre)
        self.assertLess(score.item(), good.item())
        score.sum().backward()
        self.assertTrue(torch.isfinite(slip.grad).all() and slip.grad.norm() > 0)
        states = torch.zeros(3, 42)
        states[:, 2] = 0.7
        states[1, 4] = 1.0
        states[2, 36] = 1.0
        steady, fallen, moving = stability(states).tolist()
        self.assertEqual(steady, 1)
        self.assertEqual(fallen, 0)
        self.assertLess(moving, steady)

    def test_button_press_gate_and_withdrawal(self):
        import torch

        from Policy.interaction.interaction_reward import InteractionReward

        obj = SimpleNamespace(
            cmd=SimpleNamespace(traj=torch.tensor([[0.005], [0.005], [0.0], [0.005]])),
            active=torch.tensor([1.0, 1.0, 0.0, 1.0]),
            approach=torch.zeros(4),
            terminal=torch.zeros(4),
            withdraw=torch.tensor([0.0, 0.0, 1.0, 0.0]),
        )
        state = torch.zeros(4, 80)
        state[:, 78] = torch.tensor([0.005, 0.0, 0.0, 0.005])
        index = torch.zeros(4, 3)
        index[3, 1] = 0.06
        scores = InteractionReward.button(
            obj, state, torch.arange(4), index, torch.zeros_like(index)
        )
        self.assertTrue((scores >= 0).all() and (scores <= 1).all())
        pressed, idle, withdrawn, missed = scores[:, 3].tolist()
        self.assertGreater(pressed, 0.9)
        self.assertLess(max(idle, missed), 0.1)
        self.assertGreater(scores[2, 2], 0)
        self.assertEqual(withdrawn, 0)


class InvalidRolloutTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires torch")
    def test_invalid_actor_does_not_feed_critic(self):
        import torch

        from Policy.interaction.numerics import guard

        wm, actor, critic = [torch.nn.Linear(1, 1) for _ in range(3)]
        p = SimpleNamespace(
            wm=wm,
            critic=critic,
            opt=torch.optim.Adam(actor.parameters()),
            critic_opt=torch.optim.Adam(critic.parameters()),
        )

        def update():
            wm.requires_grad_(False)
            critic.requires_grad_(False)
            actor.weight.grad = torch.full_like(actor.weight, torch.nan)
            p.opt.step()
            self.fail("Should not update the critic with invalid returns")

        p.update = update
        trainer = SimpleNamespace(
            policy_trainer=p,
            wm_trainer=SimpleNamespace(opt=torch.optim.Adam(wm.parameters())),
            iteration=80,
        )
        guard(trainer)
        for _ in range(7):
            self.assertEqual(p.update()["invalid_rollout"], 1)
            self.assertTrue(wm.weight.requires_grad and critic.weight.requires_grad)
            self.assertFalse(p.opt.state or p.critic_opt.state)
        with self.assertRaisesRegex(FloatingPointError, "Eight invalid"):
            p.update()

    def test_reject_only_bad_replay_rows(self):
        import torch

        from Policy.interaction.numerics import guard_replay

        class Buffer:
            ptr = torch.tensor([0, 1, 2])
            valid = torch.zeros(3, 3, dtype=torch.bool)
            episodes = torch.zeros(3, dtype=torch.long)

            def add(self, ids, *args):
                self.valid[ids, self.ptr[ids]] = True
                self.ptr[ids] = (self.ptr[ids] + 1) % 3

            def end_episode(self, ids):
                self.episodes[ids] += 1

        b = Buffer()
        guard_replay(b)
        x = torch.ones(2, 3)
        b.add(torch.tensor([2, 0]), x, x, x, x, torch.tensor([float("inf"), 0.0]))
        self.assertTrue(b.valid[0, 0])
        self.assertFalse(b.valid[2, 2])
        self.assertEqual(b.episodes.tolist(), [0, 0, 1])
