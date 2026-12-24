import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from Policy.interaction.plant import audit, training_signature
from Policy.interaction.progress import compare
from Policy.interaction.reward_curriculum import RewardCurriculum

try:
    import torch
except ImportError:
    torch = None


class ComparisonTest(unittest.TestCase):
    def test_snapshot_must_match_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = root / "training"
            train.mkdir()
            (train / "config.json").write_text('{"algorithm":"world"}')
            ckpt = root / "evaluation/1000/candidate.pt"
            with self.assertRaises(FileNotFoundError):
                training_signature(ckpt)
            expected = train / "plant.json"
            expected.write_text('{"sha256":"before"}')
            for path in (ckpt, train / "ckpt_0001000.pt", root / "best.pt", root / "final.pt"):
                self.assertEqual(training_signature(path), expected)
            env = SimpleNamespace(sim=SimpleNamespace(mj_model=None))
            with (
                patch("Policy.interaction.plant.signature", return_value={"sha256": "after"}),
                self.assertRaises(ValueError),
            ):
                audit(env, root / "result.json", training_signature(ckpt))

    def test_pair_by_id_and_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = []
            for branch in (0, 1):
                data = [{"clip": str(i), "success": i == branch} for i in range(51)]
                f = Path(tmp) / str(branch)
                f.write_text(json.dumps({"trials": data[::-1] if branch else data}))
                files.append({"source": str(f), "iteration": 1000})
            self.assertEqual(compare("paper", *files)["world_only"], 1)
            files[1]["iteration"] = 2000
            with self.assertRaises(ValueError):
                compare("paper", *files)

    def test_reward_restoration(self):
        row = {
            "grasp_frames": 60,
            "expected_grasp_frames": 60,
            "lid_opened_by_right_foot": True,
            "released_after_opening": True,
            "final_settled_frames": 18,
            "fell": False,
            "final_stable_frames": 16,
        }
        course = RewardCurriculum()
        report = {"iteration": 500, "successful": 51, "trials": [row] * 51}
        course.update(report)
        self.assertLess(course.update(dict(report, iteration=1000))["weights"]["press"], 1)
        feedback = course.update(dict(report, iteration=1500, successful=45))
        self.assertTrue(feedback["restored_for_regression"])
        self.assertEqual(feedback["weights"]["press"], 1)


@unittest.skipIf(torch is None, "Requires Torch")
class InteractionTest(unittest.TestCase):
    def test_release_dwell_per_episode(self):
        from Policy.interaction.response import ReleaseMonitor

        gate = ReleaseMonitor(torch.ones(2, 6))
        action = torch.zeros(2, 41)
        release = torch.tensor([True, True])
        for second in (0.8, float("nan"), 0.8):
            output = gate.filter(action, torch.tensor([0.8, second]), release)
        self.assertEqual(output[:, :35].count_nonzero(), 0)
        self.assertEqual(output[0].count_nonzero(), 0)
        self.assertEqual(output[1, 35:].sum(), 6)
        output = gate.filter(action, torch.tensor([0.0, 0.8]), release)
        self.assertEqual(output[0].count_nonzero(), 0)
        output = gate.filter(action, torch.tensor([0.0, 0.8]), release)
        self.assertEqual(output.count_nonzero(), 0)

    @unittest.skipUnless(
        importlib.util.find_spec("supermimic") and importlib.util.find_spec("mjlab"),
        "Requires BONES-SEED runtime",
    )
    def test_distinct_input_masks_preserve_hands(self):
        from supermimic.policy.nets import PolicyCfg
        from supermimic.world_model.state_spec import StateSpecCfg

        from Policy.interaction.paper_dynamics import HAND_END, PaperPolicy, PaperStateSpec

        state = torch.full((2, HAND_END + 13), 0.4)
        for start in (3, 74, HAND_END + 3):
            state[:, start : start + 4] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        state[:, 71] = 1.2
        state[:, HAND_END] = 1.3
        policy = PaperPolicy(PolicyCfg(), ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]), compact_objects=True)
        active = policy.task_object_observation(state)
        self.assertEqual(active.shape[-1], 13)
        self.assertGreater(active.count_nonzero(), 0)
        policy.mask_actor = True
        self.assertEqual(policy.task_object_observation(state).count_nonzero(), 0)
        spec = PaperStateSpec(StateSpecCfg(), "cpu")
        features = spec.canonical(state)
        masked = spec.canonical(state, mask_objects=True)
        torch.testing.assert_close(features, spec.canonical(state))
        self.assertEqual(masked[:, 71:80].count_nonzero(), 0)
        self.assertEqual(masked[:, -15:].count_nonzero(), 0)
        self.assertGreater(masked[:, 80:-15].count_nonzero(), 0)
        torch.testing.assert_close(masked[:, 80:-15], features[:, 80:-15])
        torch.testing.assert_close(masked[:, :71], features[:, :71])

        from supermimic.world_model.world_model import WorldModelCfg

        from Policy.interaction.bin_dynamics import BinWorldModel
        from Policy.interaction.paper_dynamics import PaperWorldModel

        for net, dim, act in [(BinWorldModel, 82, 29), (PaperWorldModel, state.size(-1), 41)]:
            model = net(WorldModelCfg(hidden=(32, 32)), None, "cpu")
            model.mask_dynamics = True
            inputs = []
            model.dynamics.register_forward_pre_hook(
                lambda mod, args, inputs=inputs: inputs.append(args[0])
            )
            actions = torch.zeros((2, act), requires_grad=True)
            out = model.step(
                state[:, :dim], actions, torch.zeros_like(model.spec.xi_offset).expand(2, -1)
            )
            torch.testing.assert_close(inputs[0], masked[:, : inputs[0].size(-1)])
            torch.testing.assert_close(
                model.spec.canonical(state[:, :dim]), features[:, : inputs[0].size(-1)]
            )
            out.sum().backward()
            self.assertTrue(torch.isfinite(actions.grad).all())
