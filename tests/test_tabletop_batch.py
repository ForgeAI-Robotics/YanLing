"""CPU tests for batch accounting and sampled physical outcome checks."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from Video2Sim.contracts import SCHEMA
from Video2Sim.tabletop_batch import batch, measure


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.plan = self.root / "plan.json"
        self.case = {"source_sha256": "1" * 64, "object": "block", "side": "left", "results": "."}
        self.manifest = {
            "schema": SCHEMA,
            "status": "failed",
            "termination_reason": "execution_error",
        }

    def test_unavailable_replays_stay_in_denominator(self):
        (self.root / "result.json").write_text(json.dumps(self.manifest))
        self.plan.write_text(
            json.dumps([self.case, {**self.case, "source_sha256": "2" * 64, "results": "absent"}])
        )
        summary = batch(self.plan)
        self.assertEqual((summary["total"], summary["evaluated"], summary["passed"]), (2, 0, 0))
        self.assertEqual(
            [r["outcome"] for r in summary["cases"]], ["missing_replay", "invalid_artifact"]
        )

    def test_duplicate_and_mismatched_sources(self):
        self.plan.write_text(json.dumps([self.case, self.case]))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            batch(self.plan)
        self.plan.write_text(json.dumps([self.case]))
        self.manifest.update(source={"source_sha256": "2" * 64}, files={"physical-trajectory": {}})
        (self.root / "result.json").write_text(json.dumps(self.manifest))
        self.assertIn("digest mismatch", batch(self.plan)["cases"][0]["reason"])

    def test_bad_artifact_hash(self):
        self.plan.write_text(json.dumps([self.case]))
        self.manifest.update(
            source={"source_sha256": "1" * 64},
            files={
                "physical-trajectory": {},
                "physics": {"path": "result.json", "sha256": "0" * 64},
            },
        )
        (self.root / "result.json").write_text(json.dumps(self.manifest))
        self.assertIn("Invalid artifact: physics", batch(self.plan)["cases"][0]["reason"])


class OutcomeTests(unittest.TestCase):
    def setUp(self):
        import mujoco as mj

        self.model = mj.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <body name="object_table"><geom type="box" size=".4 .4 .05" pos="0 0 .0501"/></body>
          <body name="object_block" pos="0 0 .12"><freejoint/><geom type="box" size=".02 .02 .02"/></body>
          <body name="left_o6_thumb" pos=".2 0 .12"><freejoint/><geom size=".01"/></body>
        </worldbody></mujoco>""")
        self.times = np.arange(12) / 30
        self.states = np.tile(self.model.qpos0, (12, 1))
        self.states[4:7, 2] += 0.06
        self.states[2:9, 7] = 0.029
        self.states[:, 9] = self.states[:, 2]
        self.events = [
            {
                "effector": "left_hand",
                "kind": "grasp",
                "target_body": self.model.body("object_block").id,
                "start_frame": 2,
                "end_frame": 9,
            }
        ]
        self.report = {
            "free_mechanisms": True,
            "active_object_state_writes": 0,
            "object_welds_added": 0,
            "hold_continuity": [{"passed": True}],
            "holding_continuity_passed": True,
            "held_samples": [
                {
                    "effector": "left_hand",
                    "object": "object_block",
                    "frame": i,
                    "normal_force_by_region_n": {"thumb": 1, "index": 1},
                }
                for i in range(2, 9)
            ],
            "autonomous_balance_verified": False,
            "max_robot_penetration_m": 0.001,
            "integrated_motion_quality": {
                "body_rms_acceleration_rad_s2": 1,
                "hand_rms_acceleration_rad_s2": 1,
            },
        }

    def score(self, side="left", expected=1):
        return measure(
            self.model,
            self.states,
            self.times,
            self.events,
            self.report,
            name="block",
            side=side,
            expected=expected,
        )

    def test_single_lift_and_wrong_count_or_hand(self):
        self.assertTrue(self.score()["passed"])
        self.assertFalse(self.score(expected=2)["passed"])
        self.assertFalse(self.score(side="right")["passed"])

    def test_drop_and_late_contact(self):
        self.states[6:, 7] = 0.2
        self.assertFalse(self.score()["checks"]["placed_before_release"])
        self.states[6:, 7] = 0.029
        self.assertFalse(self.score()["checks"]["ending_supported"])

    def test_unloaded_and_overwritten(self):
        self.report["held_samples"][0]["normal_force_by_region_n"]["thumb"] = 0
        self.report["active_object_state_writes"] = 1
        checks = self.score()["checks"]
        self.assertFalse(checks["continuous_grip"])
        self.assertFalse(checks["free_object"])

    def test_invalid_time(self):
        self.times[2] = self.times[1]
        with self.assertRaises(ValueError):
            self.score()
