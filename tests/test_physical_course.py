"""Check physical feedback selection and training-only exploration."""

import importlib.util
import unittest
from types import SimpleNamespace


@unittest.skipUnless(importlib.util.find_spec("mujoco_warp"), "Native runtime")
class NativeTests(unittest.TestCase):
    def test_gains_are_conservative(self):
        import numpy as np

        from Policy.interaction.phase_search import DIM, expand, propose, update

        start = np.full(DIM, 0.25)
        pop = propose(np.random.default_rng(1), 16, start, start, start)
        self.assertEqual(expand(pop).shape, (16, 2, 41))
        self.assertTrue(np.allclose(expand(pop[0]), 0.25))
        self.assertTrue(np.all((pop >= 0) & (pop <= 0.6)))
        kept, _, _ = update(pop, np.ones(len(pop)), start, start)
        self.assertTrue(np.all(kept == 0))

    def test_one_step_lag_ablation(self):
        import numpy as np

        from Policy.interaction.phase_search import DIM, grip_parameters, propose

        center = np.r_[np.full(DIM, 0.25), np.zeros(8)]
        p = propose(np.random.default_rng(7), 64, center, np.ones_like(center), center)
        self.assertTrue(np.allclose(p[4, :-1], p[2, :-1]))
        self.assertEqual(p[4, -1], 1)
        self.assertEqual(p[2, -1], 0)
        self.assertLessEqual(np.max(np.abs(grip_parameters(p)[:, :6])), 0.06)

    def test_registration_inverse_and_calibration(self):
        import numpy as np
        import torch

        from Policy.interaction.wrist_servo import ApproachServo, damped_inverse

        J = np.eye(3, 7)
        inverse = damped_inverse(J, np.zeros_like(J), np.full(7, 0.5))
        self.assertTrue(np.allclose(J @ inverse * 0.5, np.eye(3), atol=0.003))
        controller = SimpleNamespace(
            recording=[
                (
                    torch.tensor([0, 0, 0, 0]),
                    torch.arange(12).reshape(4, 3).float(),
                    torch.tensor([True, True, False, True]),
                )
            ]
        )
        calibration = ApproachServo.fit(controller, torch.tensor([True, False, True, True]))
        self.assertTrue(torch.allclose(calibration[0], torch.tensor([4.5, 5.5, 6.5])))
        self.assertTrue((calibration[1:] == 0).all())
        self.assertIsNone(controller.recording)

    def test_registration_ablation(self):
        import numpy as np

        from Policy.interaction.phase_search import DIM, propose

        for width in (9, 12):
            mean = np.r_[np.full(DIM, 0.25), np.zeros(width)]
            pop = propose(np.random.default_rng(77), 32, mean, np.ones_like(mean), mean)
            self.assertTrue(np.all(pop[2] == mean))
            self.assertTrue(np.all(pop[4:7, :DIM] == 0.25))
            self.assertTrue(np.all(np.abs(pop[:, DIM:]) <= 1))

    def test_joint_proposals_separate_grip_and_registration(self):
        import numpy as np

        from Policy.interaction.phase_search import DIM, grip_parameters, propose

        for width in (9, 12):
            mean = np.r_[np.full(DIM, 0.25), np.zeros(8), np.full(width, 0.2)]
            pop = propose(np.random.default_rng(94), 40, mean, np.ones_like(mean), mean)
            self.assertEqual(grip_parameters(pop).shape, (40, 8))
            self.assertTrue(np.all(pop[5::6, DIM + 8 :] == 0))
            self.assertTrue(np.all(pop[6::6, : DIM + 8] == mean[: DIM + 8]))
            self.assertTrue(np.all(pop[:, DIM + 7] >= 0))


class PhysicalCourseTests(unittest.TestCase):
    def test_stable_cases_decide_early_stop(self):
        from Policy.interaction.physical_course import next_stage

        high = {"complete": 35, "total": 36, "consistent": list(range(11))}
        self.assertIsNone(next_stage(high, {}))
        self.assertEqual(next_stage(dict(high, complete=33), {}), "servo")
        self.assertIsNone(next_stage(dict(high, complete=33), {"servo"}))
        self.assertIsNone(next_stage(high, {"servo"}))
        self.assertEqual(next_stage(dict(high, complete=16), {}), "grip")
        self.assertEqual(next_stage(dict(high, consistent=list(range(9))), {"grip"}), "balanced")
        self.assertEqual(
            next_stage(dict(high, complete=25), {"grip", "balanced", "joint", "robust"}), "aligned"
        )
        self.assertIsNone(
            next_stage(dict(high, complete=23), {"grip", "joint", "aligned", "balanced", "robust"})
        )

    @unittest.skipUnless(importlib.util.find_spec("mujoco_warp"), "Native runtime")
    def test_training_groups_and_worst_group_penalty(self):
        import numpy as np
        import torch

        from Policy.interaction.phase_search import balanced_return, training_groups

        offsets = training_groups(torch.ones(36, 6))
        self.assertTrue((offsets[::3, 3:] == 0).all())
        self.assertTrue((offsets[1::3, :3] == 0).all())
        self.assertTrue((offsets[2::3] > 0).all())
        success = np.array([[1, 1, 0, 1, 1, 0], [1, 1, 1, 1, 0, 0]])
        balanced = balanced_return(success)
        self.assertLess(balanced[0], balanced[1])

    def test_paired_confirmation_requires_broad_progress(self):
        import numpy as np

        from Policy.interaction.physical_course import next_stage, paired_check

        point = {"complete": 36, "total": 36, "consistent": list(range(12))}
        self.assertEqual(next_stage(point, {"balanced"}, 0.73), "robust")
        self.assertIsNone(next_stage(point, {"balanced"}, 0.92))
        self.assertEqual(next_stage(point, {"balanced", "robust"}, 0.74), "closure")
        self.assertIsNone(next_stage(point, {"balanced", "robust", "retained_robust"}, 0.74))
        trials = np.zeros((3, 32, 42), dtype=bool)
        trials[:, 1::2, :] = True
        self.assertTrue(paired_check([{"outcomes": x} for x in trials])["passed"])
        trials[:, 1::2, 2::3] = False
        trials[:, 0::2, 2::3] = True
        self.assertFalse(paired_check([{"outcomes": x} for x in trials])["passed"])

    @unittest.skipUnless(importlib.util.find_spec("mujoco_warp"), "Native runtime")
    def test_closure_respects_phase_and_load(self):
        import torch

        from Policy.interaction.contact_control import ContactControl

        phase = SimpleNamespace(
            age=torch.tensor([-50, 10, 10, 150]), weight=torch.tensor([1, 1, 1, 0])
        )
        actor = SimpleNamespace(approach_controller=phase, closure_parameters=torch.ones(12))
        load = torch.zeros(4, 11)
        load[2, 4:7] = 1
        out = ContactControl.closure(actor, load, torch.arange(4))
        self.assertTrue(torch.allclose(out[:, 0], torch.tensor([0.045, 0.06, -0.06, 0.0])))

    def test_confirmation_rank_ignores_final_replays(self):
        from Policy.interaction.physical_review import rank

        entry = {
            "seed": 1,
            "development": {
                "complete": 33,
                "total": 36,
                "consistent": list(range(11)),
                "repeats": [11, 11, 11],
            },
        }
        self.assertEqual(rank(entry), rank(dict(entry, scores={"passes": 153})))
        self.assertGreater(rank(dict(entry, seed=0)), rank(entry))

    def test_calibration_cli_modes(self):
        import os
        from pathlib import Path
        from unittest.mock import patch

        from Policy.__main__ import main

        with (
            patch.dict(os.environ),
            patch("Policy.interaction.inputs.bind", return_value="jug"),
            patch("Policy.interaction.physical_course.run") as run,
        ):
            main(["policy.json", "--physical-from", "bound", "--seed", "2", "--reuse-stages"])
            run.assert_called_once_with("jug", Path("bound"), 2, reuse=True, confirm=False)
            main(["policy.json", "--confirm-from", "bound"])
            run.assert_called_with("jug", Path("bound"), 0, reuse=False, confirm=True)
            for invalid in (
                ["--seed", "0"],
                ["--physical-from", "bound", "--seed", "-1"],
                ["--confirm-from", "bound", "--reuse-stages"],
            ):
                with self.assertRaises(SystemExit), patch("sys.stderr"):
                    main(["policy.json", *invalid])

    def test_confirmation_rejects_stale_and_unfinished_seeds(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from Policy.interaction.physical_review import confirm
        from Text2Video.artifacts import write_json

        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "physical-course"
            write_json(root.parent / "summary.json", {"task": "bag"})
            with self.assertRaisesRegex(ValueError, "No completed"):
                confirm(root, "bag", 1)
            dest = root / "seed-0" / "1Z"
            dest.mkdir(parents=True)
            row = {"seed": 0, "validation_sha256": "old"}
            write_json(dest / "selection.json", row)
            write_json(dest / "summary.json", row)
            with self.assertRaisesRegex(ValueError, "Unmatched bound"):
                confirm(root, "bag", 1)
            write_json(dest / "selection.json", dict(row, seed=1))
            with self.assertRaisesRegex(ValueError, "Selection changed"):
                confirm(root, "bag", 1)
            (dest.parent / "2Z").mkdir()
            with self.assertRaisesRegex(ValueError, "Unfinished"):
                confirm(root, "bag", 1)
