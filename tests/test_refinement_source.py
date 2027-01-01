"""Checkpoint selection for the native course and contact refinement."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Policy.interaction import course_review


class RefinementSourceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "native-course" / "run"
        self.foundation = self.root / "foundation"
        self.continuation = self.root / "continuation"
        self.foundation.mkdir(parents=True)
        self.first = {"iteration": 13000, "score": [0, 0, -2]}
        self.second = {"iteration": 24000, "score": [2, 5, -10]}
        (self.foundation / "panel.json").write_text(json.dumps({"best": self.first}))

    def prepare(self, recorded):
        self.continuation.mkdir(exist_ok=True)
        for folder in (self.foundation, self.continuation):
            (folder / "request.json").write_text(
                json.dumps({"reward_profile": "contact-v1", "task": "jug"})
            )
        summary = {"task": "jug", "selected": recorded, "reviews": {"full": {"passed": 0}}}
        (self.root / "summary.json").write_text(json.dumps(summary))
        mock = patch.object(
            course_review,
            "selection",
            side_effect=[
                (self.first, self.foundation / "best.pt"),
                (self.second, self.continuation / "best.pt"),
            ],
        )
        self.addCleanup(mock.stop)
        return mock.start()

    def test_continuation_wins_on_development(self):
        select = self.prepare(self.second)
        self.assertEqual(
            course_review.refinement_source("jug", self.root),
            (self.second, self.continuation / "best.pt"),
        )
        self.assertEqual(select.call_count, 2)

    def test_tie_keeps_foundation(self):
        self.second["score"] = self.first["score"]
        self.prepare(self.first)
        self.assertEqual(
            course_review.refinement_source("jug", self.root),
            (self.first, self.foundation / "best.pt"),
        )

    def test_historical_foundation_only(self):
        self.assertEqual(
            course_review.refinement_source("jug", self.root),
            (self.first, self.foundation / "best.pt"),
        )

    def test_disagreeing_summary_is_rejected(self):
        self.prepare(self.first)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            course_review.refinement_source("jug", self.root)

    def test_mixed_reward_profiles_are_rejected(self):
        self.prepare(self.second)
        (self.continuation / "request.json").write_text(json.dumps({"reward_profile": "other"}))
        with self.assertRaisesRegex(ValueError, "reward changed"):
            course_review.refinement_source("jug", self.root)

    @unittest.skipUnless(importlib.util.find_spec("mujoco_warp"), "Native BONES runtime")
    def test_refinement_hands_the_reviewed_continuation_to_the_trainer(self):
        from Policy.interaction import refine
        from Text2Video.artifacts import sha256, write_json

        base = self.root.parent
        self.continuation.mkdir()
        checkpoint = self.continuation / "best.pt"
        checkpoint.write_bytes(b"reviewed")
        self.second["sha256"] = sha256(checkpoint)
        self.prepare(self.second)
        (self.continuation / "evaluation/24000").mkdir(parents=True)
        write_json(base / "latest.json", {"name": "run"})
        write_json(self.root / "inputs.json", {})
        write_json(base / "manifest.json", {})
        write_json(self.continuation / "evaluation/24000/evaluation.json", {"iteration": 24000})
        with (
            patch.object(refine.worker, "resolve_inputs", return_value=(base, base, {})),
            patch.object(refine, "counts") as count,
            patch.object(refine, "train") as train,
        ):
            job = refine.refine("jug")
        count.assert_called_once_with("jug", {"iteration": 24000}, sha256(checkpoint), "validation")
        self.assertEqual(train.call_args.args[-1], checkpoint)
        self.assertEqual(train.call_args.args[-2].source_checkpoint, checkpoint)
        self.assertEqual(
            json.loads((job / "request.json").read_text())["source_review"], self.second
        )
