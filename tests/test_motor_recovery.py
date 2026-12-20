"""Deterministic CPU checks for measured motor recovery."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from Policy.demonstrations import pipeline
from Policy.demonstrations.carry import CarryAudit, phase_events
from Policy.native.calibration import cross_entropy
from Video2Sim.simulation.g1 import validate_retention


class SearchTests(unittest.TestCase):
    def test_safety_precedes_score_and_only_winner_is_exported(self):
        initial = [{"params": [4.0], "case": 0, "screen": False, "rank": 100.0}]
        batches = []

        def measure(jobs):
            batches.append(jobs)
            return [
                {"case": i, "params": x, "rank": -k, "screen": k == 0}
                for k, (i, _, x, _) in enumerate(jobs)
            ]

        result = cross_entropy([0], initial, [0.1], measure)
        self.assertTrue(result[0]["screen"])
        self.assertEqual([len(b) for b in batches], [12, 1])
        self.assertTrue(
            all(abs(x[0] - 4.0) <= 0.300001 and not export for _, _, x, export in batches[0])
        )
        self.assertTrue(batches[1][0][3])
        np.testing.assert_array_equal(batches[1][0][2], batches[0][0][2])

    def test_missing_samples_fail_closed(self):
        start = [{"params": [0.0], "case": 0, "screen": False, "rank": 0}]
        with self.assertRaises(ValueError):
            cross_entropy([0], start, [0.01], lambda _: [])

    def test_final_replay_can_reject_a_search_winner(self):
        def fake_map(fn, jobs):
            for job in jobs:
                if fn is pipeline.initial_fit:
                    yield {
                        "params": [0.0] * 8,
                        "retreat": [70, 0.25],
                        "screen": True,
                        "rank": 1,
                        "case": job,
                    }
                else:
                    i, params, _, export = job
                    self.assertTrue(export)
                    yield {"params": params, "case": i, "screen": i != 2, "rank": 0, "audits": []}

        with (
            tempfile.TemporaryDirectory() as folder,
            self.assertRaisesRegex(pipeline.RejectedPair, "layouts .*2"),
        ):
            pipeline.recover(fake_map, Path(folder))

    def test_retreat_search_keeps_reach_fixed(self):
        row = {"case": 4, "params": [0.01] * 8, "retreat": [70, 0.25], "screen": False, "rank": 0}

        def measure(fn, jobs):
            for i, params, retreat, export in jobs:
                self.assertEqual(i, 4)
                self.assertEqual(params, row["params"])
                yield {**row, "retreat": retreat, "screen": True, "export": export}

        with tempfile.TemporaryDirectory() as folder:
            final = pipeline.tune_withdrawal(row, measure, Path(folder))
        self.assertTrue(final["export"])
        self.assertNotEqual(row["retreat"], final["retreat"])


class ContactTests(unittest.TestCase):
    def test_retention_requires_known_object_and_disabled_weld(self):
        xml = """<mujoco><worldbody>
        <body name="right_o6_hand_base_link"><freejoint/><geom size=".01"/></body>
        <body name="reference_paper"><freejoint/><geom size=".01"/></body>
        </worldbody><equality><weld name="right_o6_pregrasped_paper"
        body1="right_o6_hand_base_link" body2="reference_paper" active="false"/></equality></mujoco>"""
        m = mj.MjModel.from_xml_string(xml)
        self.assertEqual(validate_retention(m, "pedal"), 0)
        with self.assertRaises(ValueError):
            validate_retention(m, "jug")
        m.eq_active0[0] = True
        with self.assertRaises(ValueError):
            validate_retention(m, "pedal")
        m.eq_active0[0] = False
        m.eq_obj2id[0] = 0
        with self.assertRaises(ValueError):
            validate_retention(m, "pedal")

    def test_source_clock_and_immutable_contact(self):
        event = {
            "kind": "grasp",
            "effector": "left_hand",
            "target_body": 5,
            "start_frame": 6,
            "opening_frame": 18,
            "end_frame": 30,
        }
        (row,) = phase_events([event], 2 + np.arange(30) / 30, 49)
        self.assertEqual(
            [row[k] for k in ("start_frame", "opening_frame", "end_frame")], [10, 30, 49]
        )
        self.assertEqual(event["start_frame"], 6)
        with self.assertRaises(ValueError):
            phase_events([event, {**event, "target_body": 6}], np.arange(30) / 30, 49)

    def test_contact_alone_or_a_bounce_cannot_pass_pickup(self):
        audit = CarryAudit.__new__(CarryAudit)
        audit.ref = np.zeros((100, 65))
        audit.ref[20:60, 60] = 0.30
        audit.window = np.arange(100) < 60
        audit.lift = 0.30
        audit.max_depth = 0.001
        audit.last_touch = 59
        with patch.object(audit, "contacts", create=True) as contacts:
            contacts.report.return_value = [{"passed": True}]
            motion = audit.ref.copy()
            self.assertTrue(audit.report(motion)["passed"])
            motion[21:60, 60] = 0
            self.assertFalse(audit.report(motion)["passed"])
            contacts.report.return_value = [{"passed": False}]
            self.assertFalse(audit.report(audit.ref)["passed"])
