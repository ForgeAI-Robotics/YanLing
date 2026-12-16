"""Small checks that do not require proprietary scenes or a GPU."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from Policy.native.bank import WEIGHTS_SHA256, closing, opening, response_frames, verify
from Policy.native.calibration import LAYOUTS, refine


class BankChecks(unittest.TestCase):
    def test_export_bound_to_receiver(self):
        from Policy.native.bank import validate_export

        cfg = {"task": "jug", "digest": "bank", "xml_sha256": "xml", "motor_profile": "boneseed"}
        meta = {"task": "jug", "digest": "bank", "memsize": 7}
        validate_export(cfg, meta, "bank", "xml")
        for k, v in [
            ("memsize", True),
            ("memsize", 0),
            ("memsize", 5000),
            ("digest", "wrong"),
            ("task", "chair"),
            ("motor_profile", "native_pd"),
        ]:
            with self.subTest(field=k, value=v), self.assertRaises(ValueError):
                validate_export(cfg, {**meta, k: v}, "bank", "xml")
        for bank, scene in [("other", "xml"), ("bank", "other")]:
            with self.assertRaises(ValueError):
                validate_export(cfg, meta, bank, scene)

    def test_search_only_retries_failed_layout(self):
        initial = [
            {"case": i, "screen": i != 4, "rank": 0, "params": np.zeros(8)} for i in range(13)
        ]
        calls = []

        def evaluate(jobs):
            calls.append([(j[0], j[3]) for j in jobs])
            return [
                {"case": i, "screen": True, "rank": 10, "params": params}
                for i, _, params, _ in jobs
            ]

        results = refine("chair", initial, evaluate)
        self.assertEqual(len(np.unique(LAYOUTS, axis=0)), 13)
        self.assertEqual(calls, [[(4, False)] * 12, [(i, True) for i in range(13)]])
        self.assertEqual(len(results), 13)

    def test_no_unverified_or_duplicate_layouts(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "staging").mkdir()
            data = {
                "weights": WEIGHTS_SHA256,
                "task": "chair",
                "grasp_rule": False,
                "cases": [{"case": i, "offset": [0, 0, 0]} for i in range(13)],
            }
            (folder / "staging/index.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "13 distinct"):
                verify(folder, "chair")

    def test_reaction_must_use_the_expected_channels_and_time(self):
        for task, frame, joint in [("jug", 205, 39), ("pedal", 160, 36), ("chair", 155, 16)]:
            normal = np.zeros((550, 41))
            recovery = normal.copy()
            recovery[:10, joint] = 1
            recovery[:, 0] = 1
            self.assertEqual(response_frames(task, normal, recovery), 0)
            recovery[frame : frame + 5, joint] = 0.04
            self.assertEqual(response_frames(task, normal, recovery), 5)

    def test_opposing_thumb_and_flexion(self):
        hand = np.ones(6)
        self.assertTrue(closing(hand, hand))
        hand[1] = 0
        self.assertFalse(closing(np.ones(6), hand))
        self.assertTrue(opening(hand))


class RecoveryChecks(unittest.TestCase):
    def test_no_credit_for_inaction(self):
        from Policy.native.metrics import fault_veto

        targets = np.zeros((200, 41))
        self.assertEqual(fault_veto("chair", targets, [], False, 0), "missing_blocked_attempt")
        self.assertIsNone(fault_veto("chair", targets, [], True, 0.02))
        self.assertEqual(fault_veto("jug", targets, [False], False, 0), "missing_grasp_attempt")
        targets[185:192, -4:] = 0.75
        self.assertIsNone(fault_veto("jug", targets, [False], False, 0))
        self.assertEqual(fault_veto("pedal", targets, [True, False, True], False, 0), "paper_lost")
        self.assertEqual(fault_veto("pedal", targets, [True], False, 0), "missing_pedal_attempt")
        self.assertIsNone(fault_veto("pedal", targets, [True], True, 0))
