"""Regression coverage for retention, measured contact, and event scoring."""

import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from Policy.interaction.conditions import validation_cases
from Policy.interaction.events import score
from Policy.interaction.repeated_course import RepeatedCourse, aggregate
from Policy.interaction.reward_curriculum import RetentionCourse


def panel(hits, iteration=0):
    rows = []
    for i, case in enumerate(validation_cases()):
        passed = i in hits
        rows.append(
            {
                "name": case.name,
                "passed": passed,
                "contact_ok": passed,
                "progress_ok": passed,
                "goal": passed,
                "veto": [],
            }
        )
    return {"task": "jug", "iteration": iteration, "mode": "validation", "trials": rows}


class RepeatedCourseTests(unittest.TestCase):
    def test_inconsistent_membership_does_not_force_a_rollback(self):
        course = RepeatedCourse("jug")
        course.update([panel({1}), panel({2}), panel({3})])
        better = course.update([panel({4, 5, 6}, 200)] * 3)
        self.assertTrue(better["promote"])
        self.assertFalse(better["rollback"])
        self.assertEqual(better["total"], 36)
        self.assertEqual(better["complete"], 9)
        self.assertEqual(len(better["consistent"]), 3)
        noisy = course.update([panel(range(i, i + 4), 400) for i in (0, 4, 8)])
        self.assertFalse(noisy["promote"])
        self.assertFalse(noisy["rollback"])
        self.assertEqual(course.champion["iteration"], 200)

    def test_two_regressions_restart_bounded_schedule(self):
        course = RepeatedCourse("jug")
        course.update([panel(range(8))] * 3)
        self.assertFalse(course.update([panel({1}, 200)] * 3)["rollback"])
        self.assertTrue(course.update([panel({1}, 400)] * 3)["rollback"])
        self.assertEqual(course.actor_lr(400, 600, 1), 0.75)
        self.assertGreater(course.actor_lr(600, 600, 1), 0.5)
        self.assertEqual(course.actor_lr(1000, 600, 1), 0.25)
        self.assertEqual(course.residual_settings(400, 600), (0.05, 0.02, 0.2))
        self.assertFalse(course.update([panel({1}, 600)] * 3)["rollback"])

    def test_guard_saturated_actor_and_reject_mixed_reviews(self):
        course = RepeatedCourse("jug")
        course.update([panel(range(12))] * 3)
        body, hand, cost = course.residual_settings(600, 600)
        self.assertAlmostEqual(body, 0.1)
        self.assertAlmostEqual(hand, 0.04)
        self.assertGreater(cost, 0.15)
        for invalid in (
            [panel({0})] * 2,
            [panel({0})] * 2 + [panel({0}, 200)],
            [dict(panel({0}), mode="full")] * 3,
        ):
            with self.assertRaises(ValueError):
                aggregate("jug", invalid)


class RetentionTests(unittest.TestCase):
    def test_repeated_regression_keeps_target(self):
        course = RetentionCourse("jug")
        self.assertTrue(course.update(panel({0, 1}))["promote"])
        for step in range(1, 6):
            row = course.update(panel(set(), step))
            self.assertTrue(row["rollback"])
            self.assertEqual(row["focus"], "grasp")
        self.assertEqual(row["weights"]["grasp"], 1.4)
        self.assertEqual(row["lr_factor"], 0.125)
        self.assertEqual(course.champion, {"layout-val-00", "layout-val-01"})
        swap = course.update(panel({0, 2, 3}, 6))
        self.assertFalse(swap["promote"])
        self.assertTrue(swap["rollback"])
        improved = course.update(panel({0, 1, 2}, 7))
        self.assertTrue(improved["promote"])
        self.assertFalse(improved["rollback"])
        self.assertGreater(improved["lr_factor"], 0.125)

    def test_progression_and_rejection_of_holdout(self):
        course = RetentionCourse("jug")
        for i in range(4):
            out = course.update(panel(range(12), i))
        self.assertEqual(out["level"], 2)
        self.assertEqual(course.update(panel(range(3), 5))["level"], 1)
        with self.assertRaises(ValueError):
            course.update(dict(panel([]), mode="full"))

    def test_frozen_review_verifies_decisions_and_rejected_proposals(self):
        from Policy.interaction.refine_review import verify_selection
        from Text2Video.artifacts import sha256, write_json

        course = RetentionCourse("jug")
        with TemporaryDirectory() as tmp:
            job = Path(tmp)
            (job / "training").mkdir()
            schedule = {"total_iterations": 400, "checkpoint_interval": 200}
            write_json(
                job / "training/config.json",
                {"schedule": schedule, "reward_profile": "contact-v2"},
            )
            reviews = []
            for step, hits in [(0, {1}), (200, {1, 2}), (400, {2})]:
                dest = job / "evaluation" / str(step)
                dest.mkdir(parents=True)
                checkpoint = dest / "candidate.pt"
                checkpoint.write_bytes(str(step).encode())
                raw = dict(panel(hits, step), sha256=sha256(checkpoint))
                for trial in raw["trials"]:
                    trial["mode"] = "validation"
                write_json(dest / "evaluation.json", raw)
                decision = course.update(raw)
                row = {"iteration": step, "sha256": raw["sha256"], "score": [len(hits)]}
                if decision["promote"]:
                    best = row
                    (job / "best.pt").write_bytes(checkpoint.read_bytes())
                reviews.append(
                    {"candidate": row, "decision": decision, "retained": best["iteration"]}
                )
            summary = {
                "task": "jug",
                "frozen_prior_verified": True,
                "planned": 400,
                "reviews": reviews,
                "best": best,
            }
            selected = verify_selection(job, summary)
            self.assertEqual([r["iteration"] for r in selected.values()], [0, 400, 200])
            reviews[-1]["retained"] = 400
            with self.assertRaisesRegex(ValueError, "selection disagrees"):
                verify_selection(job, summary)
            reviews[-1]["retained"] = 200
            checkpoint.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "development checkpoint"):
                verify_selection(job, summary)

    def test_spilled_jug_has_no_progress(self):
        state = np.zeros((50, 139))
        state[:, 2] = 0.72
        state[:, -10:-8] = np.sqrt(0.5)
        contact = np.zeros((49, 4))
        target = np.zeros((50, 13))
        spilled = score("jug", state, contact, target, 1, True)
        self.assertFalse(spilled["progress_ok"])
        self.assertFalse(spilled["passed"])
        contact[-15:, [0, 3]] = 1
        carried = score("jug", state, contact, target, 1, True)
        self.assertTrue(carried["progress_ok"])
        self.assertTrue(carried["passed"])


@unittest.skipUnless(importlib.util.find_spec("mujoco_warp"), "Native BONES runtime")
class ContactActorTests(unittest.TestCase):
    def test_initial_identity_frozen_parameters_and_bounds(self):
        from dataclasses import asdict

        import torch
        from supermimic.policy.nets import PolicyCfg

        from Policy.interaction.contact_control import ContactControl, ContactManipulationActor
        from Policy.interaction.evaluate_manipulation import load_actor
        from Policy.interaction.reference_tracking import RIGHT_WRIST

        cfg = PolicyCfg(encoder_hidden=(32,), decoder_hidden=(32,))
        agent = ContactManipulationActor(cfg, "jug")
        cmd = SimpleNamespace(
            cfg=SimpleNamespace(body_names=[RIGHT_WRIST]),
            device="cpu",
            traj=torch.zeros(3, 13),
            library=SimpleNamespace(last_frame_of=lambda x: x.new_full(x.shape, 2)),
            hand_targets=torch.zeros(3, 12),
            contact=torch.tensor([True, False, False]),
            approach=torch.zeros(3, dtype=torch.bool),
        )
        cmd.traj[:, 3] = 1.0
        agent.bind_relative(cmd)
        agent.motion = cmd
        agent.active = cmd.contact
        agent.hand_default = torch.zeros(12)
        agent.limits = torch.tensor([[-1.0, 1.0]] * 12)
        obs = torch.zeros(2, 930)
        goal = torch.zeros(2, 680)
        state = torch.zeros(2, 139)
        state[:, [3, 74, 129]] = 1.0
        frame = torch.arange(2)
        wrist = cmd.traj[:2, :7]
        inp = (obs, goal, state, frame)
        base = super(ContactControl, agent).act_for_frame(*inp)
        result = agent.act_for_frame(*inp, wrist_pose=wrist)
        torch.testing.assert_close(result, base, rtol=0, atol=0)
        result.sum().backward()
        for k, v in agent.named_parameters():
            self.assertEqual(v.grad is not None, k.startswith("correction."))
        with torch.no_grad():
            agent.correction[-1].bias.fill_(10.0)
        diff = agent.act_for_frame(*inp, wrist_pose=wrist) - base
        self.assertLessEqual(float(diff[:, :29].detach().max()), 0.12001)
        self.assertAlmostEqual(float(diff[0, 29].detach()), 0.08, places=5)
        restored = load_actor(
            {"config": {"policy": asdict(cfg)}, "policy": agent.state_dict()}, "jug"
        )
        self.assertIsInstance(restored, ContactManipulationActor)
        agent.enable_schedule()
        agent.residual_bounds.copy_(torch.tensor([0.2, 0.075]))
        diff = agent.act_for_frame(*inp, wrist_pose=wrist) - base
        self.assertAlmostEqual(float(diff[0, 0].detach()), 0.20, places=5)
        self.assertAlmostEqual(float(diff[0, 29].detach()), 0.15, places=5)
        self.assertAlmostEqual(float(diff[1, 29].detach()), 0.075, places=5)
        restored = load_actor(
            {"config": {"policy": asdict(cfg)}, "policy": agent.state_dict()}, "jug"
        )
        torch.testing.assert_close(restored.residual_bounds, agent.residual_bounds)

    def test_contact_replay_preserves_pairs_and_random_stream(self):
        import torch

        from Policy.interaction.refine import ContactReplay

        x = torch.arange(12, dtype=torch.float32).unsqueeze(1)
        y = torch.zeros(12, 11)
        y[0, 2] = 1
        state = torch.get_rng_state()
        replay = ContactReplay("cpu", batches=2)
        replay.sample(x, y)
        x1, y1 = replay.sample(x + 12, torch.zeros_like(y))
        self.assertGreaterEqual(int(y1[:, 2].sum()), 4)
        self.assertTrue(torch.equal(x1[:, 0] == 0, y1[:, 2].bool()))
        x2, y2 = replay.sample(x + 24, torch.zeros_like(y))
        self.assertGreaterEqual(float(x2.min()), 12)
        self.assertFalse(y2.any())
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_rollback_keeps_estimator(self):
        import copy

        import torch

        from Policy.interaction.refine import restore_correction

        actor = torch.nn.Module()
        actor.correction = torch.nn.Linear(3, 4)
        actor.contact_head = torch.nn.Linear(3, 4)
        opt = torch.optim.Adam(actor.parameters(), lr=0.01)
        winner = copy.deepcopy({"policy": actor.state_dict(), "policy_opt": opt.state_dict()})
        with torch.no_grad():
            actor.correction.weight.add_(1)
            actor.contact_head.bias.add_(2)
        current = actor.contact_head.bias.clone()
        opt.param_groups[0]["lr"] = 1.0
        restore_correction(actor, opt, winner)
        self.assertEqual(opt.param_groups[0]["lr"], 0.01)
        torch.testing.assert_close(actor.correction.weight, winner["policy"]["correction.weight"])
        torch.testing.assert_close(actor.contact_head.bias, current)

    def test_feedback_counts_only_active_environments(self):
        import torch

        from Policy.interaction.contact_control import ContactControl

        measured = torch.zeros(2, 11)
        measured[0, 0] = 1
        measured[1, 3] = 1
        hand = torch.tensor([[0.01], [0.04]])
        actor = SimpleNamespace(
            audit_samples=[],
            audit_sample=(measured, measured, torch.zeros(2, 29), hand),
            predict=lambda x: x,
        )
        active = torch.tensor([True, False])
        ContactControl.record_feedback(actor, active)
        active.fill_(False)
        result = ContactControl.feedback_metrics(actor)
        self.assertEqual(result["active_steps"], 1)
        self.assertEqual(result["true_positive"], [1, 0, 0, 0])
        self.assertAlmostEqual(result["hand_radians_rms"], 0.01)
        self.assertFalse(actor.audit_samples)

    def test_simulation_sampler_ignores_imagined_actions(self):
        import torch

        from Policy.interaction.interaction_reward import InteractionReward

        reward = InteractionReward.__new__(InteractionReward)
        reward.pose_indices = [0]
        reward.velocity_indices = ()
        reward.base = torch.ones(5)
        reward.weights = torch.ones(4)
        reward.task = "bag"
        state = torch.zeros(3, 139)
        frame = torch.arange(3)
        reward.cmd = SimpleNamespace(
            state_io=SimpleNamespace(read=lambda: state, origins=torch.zeros(3, 3)),
            robot_body_pos_w=torch.zeros(3, 1, 3),
            robot_body_quat_w=torch.zeros(3, 1, 4),
            frame=frame,
        )
        reward.components = lambda state, frame, poses: torch.zeros(len(state), 5)
        sensor = torch.zeros(3, 11)
        sensor[:, 1] = 1
        deviation = torch.ones(2, requires_grad=True)
        reward.feedback_actor = SimpleNamespace(
            active=torch.ones(3),
            sensor=SimpleNamespace(read=lambda cmd, state, wrist: sensor),
            features=lambda state, frame, wrist: state,
            predict=lambda state: torch.zeros(len(state), 11),
            deviation=deviation,
        )
        imagined = reward(state[:2], frame[:2], torch.zeros(2, 7))
        imagined.sum().backward()
        torch.testing.assert_close(deviation.grad, torch.full((2,), -0.4))
        measured = reward.in_simulation()
        self.assertFalse(measured.requires_grad)
        torch.testing.assert_close(measured, torch.full((3,), 0.35))

    def test_resets_within_clip(self):
        import torch

        from Policy.interaction.refine import apply_reset_course

        cmd = SimpleNamespace(
            device="cpu",
            onset=torch.tensor([20, 130]),
            library=SimpleNamespace(
                clip_start=torch.tensor([0, 100]), frame_clip=torch.arange(2).repeat_interleave(100)
            ),
            _sample_frames=lambda n: self.fail("Task-specific sampler was invoked"),
        )
        with patch(
            "Policy.interaction.refine.MultiClipMotionCommand._sample_frames",
            lambda self, n: torch.tensor([60, 160]).repeat(n // 2),
        ):
            draws = apply_reset_course(cmd, RetentionCourse("jug"))
        starts = cmd._sample_frames(2048)
        self.assertEqual(int(draws.sum()), 2048)
        self.assertTrue((draws > 0).all())
        self.assertTrue((starts[::2] < 100).all() and (starts[1::2] >= 100).all())


@unittest.skipUnless(importlib.util.find_spec("mujoco_warp"), "Native BONES runtime")
class DiagnosticTests(unittest.TestCase):
    def test_bound_review_preserves_learned_weights(self):
        import torch

        from Policy.interaction.bound_review import scale_candidate

        saved = {
            "iteration": 600,
            "policy": {"residual_bounds": torch.tensor([0.2, 0.08]), "weight": torch.ones(3)},
            "config": {},
            "policy_opt": {},
        }
        copy = scale_candidate(saved)
        torch.testing.assert_close(copy["policy"]["residual_bounds"], torch.tensor([0.05, 0.02]))
        torch.testing.assert_close(saved["policy"]["residual_bounds"], torch.tensor([0.2, 0.08]))
        self.assertIs(copy["policy"]["weight"], saved["policy"]["weight"])
        self.assertNotIn("policy_opt", copy)


class RepeatReportTests(unittest.TestCase):
    def test_failed_cases_remain_in_denominator(self):
        from Policy.interaction.repeat_report import summarize

        runs = [["nominal-00", "layout-01"], ["layout-01"], ["layout-01"]]
        result = summarize("jug", runs)
        self.assertEqual(result["all"]["consistent"], ["layout-01"])
        self.assertEqual(result["all"]["attempts"], 153)
        self.assertEqual(result["all"]["passes"], 4)
        self.assertEqual(result["push"]["attempts"], 36)
        self.assertEqual(result["push"]["passes"], 0)
        with self.assertRaises(ValueError):
            summarize("jug", [[], [], ["layout-01", "layout-01"]])
        with self.assertRaises(ValueError):
            summarize("pedal", [[], [], ["reference_0051"]])
