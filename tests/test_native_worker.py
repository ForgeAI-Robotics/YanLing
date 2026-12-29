"""Build the production worker adapters without simulating or optimizing."""

import importlib.util
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("mujoco_warp"), "Native BONES runtime")
class NativeWorkerTests(unittest.TestCase):
    def test_shared_native_config(self):
        from Policy.interaction.worker import BASE, configuration, stage_request, verify_config

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "manifest.json").write_text("{}")
            (root / "result.json").write_text("{}")
            for phase in ("foundation", "continuation"):
                parent = None if phase == "foundation" else root / "result.json"
                plans = []
                for task in ("pedal", "jug", "bag", "panel"):
                    job = root / phase
                    req = stage_request(task, job, root, {"base_actor": "digest"}, parent)
                    self.assertEqual(req["train"][3], "Policy.interaction.worker")
                    self.assertEqual(len(set(req["actuators"])), 41)
                    self.assertEqual(req["body_control"], "direct")
                    self.assertIn("--course", req["monitor"])
                    cfg = configuration(task, job, root, parent)
                    self.assertEqual(req["reward_profile"], "contact-v1")
                    self.assertEqual(cfg.reward_profile, req["reward_profile"])
                    self.assertTrue(cfg.adaptive_reward)
                    self.assertEqual(cfg.resume, parent)
                    self.assertEqual(cfg.source_checkpoint, None if parent else BASE)
                    self.assertEqual(cfg.policy_delay_updates, 0)
                    self.assertEqual(cfg.response_course, task == "pedal" and bool(parent))
                    plan = asdict(cfg)
                    for key in ("response_course", "grasp_safe", "pedal_alignment"):
                        del plan[key]
                    plans.append(plan)
                    with self.assertRaises(ValueError):
                        verify_config(dict(plan, reference_residual=True), bool(parent))
                self.assertTrue(all(plan == plans[0] for plan in plans))

    def test_first_update_and_feedback(self):
        from types import SimpleNamespace

        import torch

        from Policy.interaction.worker import track_updates

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            weights = torch.ones(4)
            actor = unittest.mock.Mock()
            trainer = SimpleNamespace(
                policy_trainer=actor,
                log_dir=root,
                start_iteration=21000,
                iteration=21550,
                num_updates=8600,
                cfg=SimpleNamespace(response_course=False, adaptive_reward=True),
                command=SimpleNamespace(objective=SimpleNamespace(weights=weights)),
            )
            (root / "reward_feedback.json").write_text(
                json.dumps(
                    {
                        "iteration": 21500,
                        "weights": {"balance": 1.1, "grasp": 1.0, "press": 1.0, "deposit": 1.5},
                    }
                )
            )
            with patch.object(actor, "update", return_value={"loss": 1}) as update:
                track_updates(trainer)
                self.assertEqual(actor.update("replay"), {"loss": 1})
                update.assert_called_once_with("replay")
            self.assertTrue(torch.allclose(weights, torch.tensor([1.0, 1.0, 1.5, 1.1])))
            self.assertEqual(
                json.loads((root / "warmup.json").read_text())["first_actor_iteration"], 21550
            )
