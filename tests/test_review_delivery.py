"""Offline contract tests for the review workflow, without learned model assets."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from DataAugment.verification import check_events
from Text2Video.artifacts import sha256
from Video2Sim.review import CORE, SCHEMA, artifacts, load_reference, scene_assets
from yanling.review import execute


class ReviewDeliveryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "result.json"
        (self.root / "scene.xml").write_text(
            '<mujoco><worldbody><body name="target"><joint name="hinge"/>'
            '<geom type="sphere" size=".02"/></body></worldbody></mujoco>'
        )
        self.events = [
            {
                "start_frame": 0,
                "opening_frame": 2,
                "end_frame": 3,
                "kind": "grasp",
                "effector": "right_hand",
                "target_body": 1,
                "target_name": "target",
            }
        ]
        (self.root / "contacts.json").write_text(json.dumps(self.events))
        np.savez(
            self.root / "reference.npz",
            qpos=np.zeros((3, 1)),
            time_s=np.arange(3) / 30,
            joint_names=["hinge"],
        )
        self.manifest = {
            "schema": SCHEMA,
            "status": "kinematic_review",
            "training_approved": False,
            "dynamic_execution_verified": False,
            "prompt": "Lift an object.",
            "geometry_checks": dict.fromkeys(
                [
                    "joint_limits",
                    "body_acceleration",
                    "hand_acceleration",
                    "geometric_contacts",
                    "collision_depth",
                ],
                True,
            ),
            "files": artifacts(self.root, [self.root / k for k in CORE]),
        }
        self.save()

    def save(self):
        self.source.write_text(json.dumps(self.manifest))

    def test_legacy_and_accepted_handoffs(self):
        load_reference(self.source)
        self.manifest.update(
            schema="yanling.video2sim.v1", status="reference_ready", kinematic_quality_passed=True
        )
        self.manifest["files"] = dict(
            zip(
                ("scene", "contacts", "kinematic-reference"),
                self.manifest["files"].values(),
                strict=True,
            )
        )
        self.save()
        load_reference(self.source)
        self.manifest["status"] = "failed"
        self.save()
        with self.assertRaisesRegex(ValueError, "not accepted"):
            load_reference(self.source)

    def test_review_never_claims_training(self):
        self.manifest["training_approved"] = True
        self.save()
        with self.assertRaisesRegex(ValueError, "approval"):
            execute(self.source, self.root / "out", 1, 42, "search")
        run = next((self.root / "out").glob("*/runs/*/run.json"))
        state = json.loads(run.read_text())
        self.assertFalse(state["training_approved"])
        self.assertEqual(state["status"], "failed")

    def test_tampering_and_contact_clock(self):
        contacts = self.root / "contacts.json"
        contacts.write_text(json.dumps([{**self.events[0], "end_frame": 4}]))
        with self.assertRaisesRegex(ValueError, "artifact"):
            load_reference(self.source)
        self.manifest["files"]["contacts.json"]["sha256"] = sha256(contacts)
        self.save()
        with self.assertRaisesRegex(ValueError, "interval"):
            load_reference(self.source)
        shifted = [{**self.events[0], "opening_frame": 9, "end_frame": 10}]
        check_events(self.events, shifted, 7)
        shifted[0]["opening_frame"] -= 1
        with self.assertRaisesRegex(ValueError, "timing"):
            check_events(self.events, shifted, 7)

    def test_asset_escape(self):
        (self.root / "scene.xml").write_text('<mujoco><asset><mesh file="../x"/></asset></mujoco>')
        with self.assertRaisesRegex(ValueError, "local scene"):
            scene_assets(self.root)

    def test_cli_with_headless_runtime(self):
        for module in (["yanling", "review"], ["DataAugment.review"]):
            result = subprocess.run(
                [sys.executable, "-m", *module, "--help"],
                env={**os.environ, "MUJOCO_GL": "disable"},
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("--per-band", result.stdout)
