"""Exercise the release interface without a private recording or a GPU."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from Policy.__main__ import main
from Policy.interaction import inputs
from Text2Video.artifacts import pipeline_run, sha256, write_json


class PolicyInputTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        _, self.run = pipeline_run(Path(temporary.name), "test scene")
        self.data = self.run / "data-augment/interaction/results"
        self.data.mkdir(parents=True)
        self.index = self.data / "policy.json"
        self.audit = {
            "passed": True,
            "independent": True,
            "tracker_loaded": False,
            "veto": [],
            "max_state_velocity_error": 0,
        }
        write_json(self.data / "independent.json", self.audit)
        write_json(
            self.data / "manifest.json",
            {
                "task": "jug",
                "hand_names": [str(i) for i in range(22)],
                "timestep": 0.002,
                "pairs": [],
                "servo": {"kp": 4.0, "kd": 0.08, "effort_limit_nm": 0.6},
            },
        )
        for file in ("target.xml", "robot.xml"):
            (self.data / file).write_text("<mujoco/>")
        n = 24
        self.tensors = {
            "fps": np.array([50]),
            "joint_pos": np.zeros((n, 29)),
            "joint_vel": np.zeros((n, 29)),
            "hand": np.zeros((n, 44)),
            "hand_targets": np.zeros((n, 12)),
            "body_names": np.array(["root"]),
            "object_pose": np.zeros(7),
            "target": np.zeros((n, 13)),
            "contact": np.ones(n, dtype=bool),
        }
        for field, width in (("pos", 3), ("quat", 4), ("lin_vel", 3), ("ang_vel", 3)):
            self.tensors["body_" + field + "_w"] = np.zeros((n, 1, width))
        self.clip = self.data / "reference_0000.npz"
        np.savez(self.clip, **self.tensors)
        write_json(self.index, inputs.describe(self.data, "jug"))
        for context in (
            patch.dict(os.environ),
            patch.object(inputs, "BASE", self.data / "robot.xml"),
            patch.object(inputs, "WEIGHTS_SHA256", sha256(self.data / "robot.xml")),
        ):
            context.start()
            self.addCleanup(context.stop)

    def test_check_selects_adapter_and_does_not_start_training(self):
        with patch("Policy.interaction.course.run") as run:
            self.assertEqual(main([str(self.index), "--check", "--gpu", "2"]), 0)
            run.assert_called_once_with("jug", check=True, resume=False)
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "2")
        owner, data, digests = inputs.resolve_inputs("jug")
        self.assertTrue(owner.is_relative_to(self.run))
        self.assertFalse(owner.exists())
        self.assertEqual(data, self.data)
        self.assertEqual(digests["policy.json"], sha256(self.index))
        (self.data / "target.xml").write_text("<mujoco model='other'/>")
        with self.assertRaisesRegex(ValueError, "Changed training inputs"):
            inputs.resolve_inputs("jug")

    def test_invalid_motor_evidence(self):
        for change in [
            {"independent": False},
            {"passed": False},
            {"tracker_loaded": True},
            {"veto": ["contact"]},
            {"max_state_velocity_error": 1e-7},
        ]:
            write_json(self.data / "independent.json", dict(self.audit, **change))
            with self.assertRaisesRegex(ValueError, "independent motor replay"):
                inputs.describe(self.data, "jug")

    def test_incompatible_scene_settings(self):
        manifest = self.data / "manifest.json"
        original = inputs.load(manifest)
        for change in [
            {"timestep": 0.003},
            {"pairs": None},
            {"servo": None},
            {"servo": dict(original["servo"], effort_limit_nm=0)},
        ]:
            write_json(manifest, dict(original, **change))
            with self.assertRaises(ValueError):
                inputs.describe(self.data, "jug")

    def test_invalid_motion_and_adapter(self):
        with self.assertRaises(ValueError):
            inputs.describe(self.data, "panel")
        for change in [
            {"hand_targets": np.ones((24, 11))},
            {"fps": np.array([30])},
            {"target": np.full((24, 13), np.nan)},
            {"contact": np.zeros(24)},
        ]:
            np.savez(self.clip, **dict(self.tensors, **change))
            with self.assertRaises(ValueError):
                inputs.describe(self.data, "jug")
