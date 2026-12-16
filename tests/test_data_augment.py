"""Augmentation preserves reference frames and gates publication on real integration."""

import json
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from DataAugment.approach import check_join, check_steps
from DataAugment.pipeline import generate
from DataAugment.transforms import parameters, transform
from Text2Video.artifacts import pipeline_run, sha256, write_json
from Video2Sim.simulation.constraints import ACCEPTANCE_POLICY, rollout

SCENE = """<mujoco><worldbody>
<geom name="floor" type="plane" size="2 2 .1"/>
<body name="pelvis" pos="0 0 1"><freejoint/><geom type="sphere" size=".05" mass="1"/>
<body name="joint_link"><joint name="test_hinge"/><geom type="capsule" size=".01 .03"/></body>
</body>
<body name="object_fixture" pos=".4 .1 .4"><geom type="box" size=".02 .02 .02"/>
<body name="object_lid"><joint name="object_lid_joint" axis="0 1 0"/>
<geom type="box" pos=".03 0 0" size=".03 .02 .01" mass=".2"/></body>
</body></worldbody></mujoco>"""


class AugmentationTests(unittest.TestCase):
    def test_approach_preserves_interaction_and_clock(self):
        ref = np.arange(6, dtype=float).reshape(3, 2)
        q = np.vstack([ref[0], ref[0], ref])
        clock = np.arange(5) / 30
        times = clock[:3].copy()
        check_join(ref, q, times, clock, 2)
        with self.assertRaisesRegex(ValueError, "clock"):
            check_join(ref, q, times * 1.1, clock, 2)
        for i, message in ((1, "endpoint"), (4, "samples")):
            changed = q.copy()
            changed[i, 0] += 0.001
            with self.assertRaisesRegex(ValueError, message):
                check_join(ref, changed, times, clock, 2)

    def test_review_rejects_rotation_of_a_planted_foot(self):
        xml = """<mujoco><worldbody>
          <body name="left_ankle_roll_link"><joint range="-90 90"/>
          <geom type="sphere" pos=".1 0 0" size=".01"/></body>
          <body name="right_ankle_roll_link" pos="0 -.2 0">
          <geom type="sphere" size=".01"/></body></worldbody></mujoco>"""
        model = mujoco.MjModel.from_xml_string(xml)
        events = [
            {
                "source": "stance_approach_foot_ik",
                "start_frame": 0,
                "end_frame": 5,
                "effector": "left_foot",
            }
        ] * 3
        q = np.arange(5, dtype=float)[:, None] * 0.02
        with self.assertRaisesRegex(ValueError, "stance drift"):
            check_steps(model, q, np.arange(5) / 30, 5, events)
        q[-1] = 2
        with self.assertRaisesRegex(ValueError, "joint limit"):
            check_steps(model, q, np.arange(5) / 30, 5, events)

    def test_world_transform_preserves_local_contact_and_clock(self):
        model = mujoco.MjModel.from_xml_string(SCENE)
        tree = ET.fromstring(SCENE)
        q = np.repeat(model.qpos0[None], 3, axis=0)
        times = np.array([0.0, 0.1, 0.2])
        contacts = [
            {"target_body": 0, "point_local_m": [0.0, 0.0, 0.0]},
            {"target_body": model.body("object_fixture").id, "point_local_m": [0.1, 0.0, 0.0]},
        ]
        changed, clock, events = transform(
            model,
            tree,
            q,
            times,
            contacts,
            {"translation_m": [0.2, 0.3], "yaw_deg": 90, "duration_scale": 1.2},
        )
        np.testing.assert_allclose(changed[:, :2], np.repeat([[0.2, 0.3]], 3, axis=0))
        np.testing.assert_allclose(clock, [0.0, 0.12, 0.24])
        np.testing.assert_allclose(events[0]["point_local_m"], [0.2, 0.3, 0.0])
        self.assertEqual(events[1], contacts[1])
        transformed_model = mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
        np.testing.assert_allclose(transformed_model.body("object_fixture").pos, [0.1, 0.7, 0.4])
        self.assertEqual(list(parameters(3, 42, 2)), list(parameters(3, 42, 2)))

    def test_dataset_keeps_failed_artifacts_private(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp)
            task, run = pipeline_run(results, "Stand next to a bin.")
            folder = run / "video-to-sim/search/results"
            folder.mkdir(parents=True)
            paths = {
                "scene": folder / "scene.xml",
                "reference": folder / "reference.npz",
                "contacts": folder / "contacts.json",
            }
            # A fixed, non-interacting fixture permits a real constrained replay.
            paths["scene"].write_text(
                SCENE.split('<body name="object_fixture"')[0] + "</worldbody></mujoco>"
            )
            model = mujoco.MjModel.from_xml_path(str(paths["scene"]))
            q = np.repeat(model.qpos0[None], 5, axis=0)
            times = np.arange(5) / 30
            np.savez_compressed(paths["reference"], qpos=q, time_s=times)
            write_json(paths["contacts"], [])
            source = folder / "result.json"
            evidence = {
                "physics": {"passed": True},
                "motion-fidelity": {"passed": True},
                "kinematic-assessment": {"kinematic_quality_passed": True},
            }
            for name, assessment in evidence.items():
                write_json(folder / f"{name}.json", assessment)

            def publish(policy=None):
                write_json(
                    source,
                    {
                        "schema": "yanling.video2sim.v1",
                        "prompt": "Stand next to a bin.",
                        "task": task.name,
                        "status": "reference_ready",
                        **({"acceptance_policy": policy} if policy else {}),
                        "files": {
                            kind: {"path": path.name, "sha256": sha256(path)}
                            for kind, path in zip(
                                ("scene", "kinematic-reference", "physical-contacts"),
                                paths.values(),
                                strict=True,
                            )
                        }
                        | {
                            name: {
                                "path": f"{name}.json",
                                "sha256": sha256(folder / f"{name}.json"),
                            }
                            for name in evidence
                        },
                    },
                )

            write_json(folder / "motion-fidelity.json", {"passed": False})
            write_json(
                folder / "physics.json",
                {
                    "passed": True,
                    "acceptance_policy": ACCEPTANCE_POLICY,
                    "acceptance_checks": {"goal_passed": True, "tracking_passed": True},
                },
            )
            publish(ACCEPTANCE_POLICY)
            report_path, report = generate(
                source, run=run, results=results, route="search", count=1, seed=42
            )
            self.assertEqual(report["status"], "dataset_ready")
            passed = report["candidates"][0]
            self.assertTrue(passed["accepted"])
            self.assertEqual(json.loads(report_path.read_text())["source_sha256"], sha256(source))
            self.assertTrue((report_path.parent / passed["output"] / "scene.xml").is_file())
            self.assertFalse(report["dynamic_execution_verified"])
            from Policy.dataset import verified_samples

            state = json.loads((run / "run.json").read_text())
            for key, path, status in (
                ("video-to-sim/search", source, "reference_ready"),
                ("data-augment/search", report_path, "dataset_ready"),
            ):
                state["stages"][key] = {
                    "report": str(path.relative_to(run)),
                    "report_sha256": sha256(path),
                    "status": status,
                }
            write_json(run / "run.json", state)
            _, _, samples = verified_samples(report_path)
            self.assertEqual(len(samples), 1)
            (samples[0] / "replay.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Unverified training file"):
                verified_samples(report_path)
            write_json(folder / "physics.json", {"passed": False})
            publish(ACCEPTANCE_POLICY)
            _, rejected = generate(
                source, run=run, results=results, route="search", count=1, seed=42
            )
            self.assertEqual(rejected["status"], "failed")
            self.assertEqual(
                rejected["reason"], "ValueError: Simulation handoff failed the physics gate"
            )
            self.assertEqual(rejected["accepted"], 0)
            self.assertFalse((report_path.parent / passed["output"]).exists())
            self.assertTrue(
                (
                    Path(rejected["work_directory"])
                    / "previous_publication"
                    / passed["output"]
                    / "scene.xml"
                ).is_file()
            )

    def test_unmoved_passive_mechanism_fails_motion_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            path = base / "scene.xml"
            path.write_text(SCENE)
            model = mujoco.MjModel.from_xml_path(str(path))
            q = np.repeat(model.qpos0[None], 7, axis=0)
            q[:, model.joint("object_lid_joint").qposadr[0]] = np.linspace(0, -0.6, len(q))
            report, _ = rollout(path, q, np.arange(len(q)) / 50, [], base / "physics")
            self.assertTrue(report["tracking_passed"])
            self.assertFalse(report["holding_required"])
            self.assertFalse(report["mechanism_passed"])
            self.assertFalse(report["passed"])

    def test_proposed_mechanism_retains_passive_linkage(self):
        from Video2Sim.scene.build import proposed
        from Video2Sim.scene.specification import validate

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            robot = base / "robot.xml"
            robot.write_text(
                SCENE.split('<body name="object_fixture"')[0] + "</worldbody></mujoco>"
            )
            model = mujoco.MjModel.from_xml_path(str(robot))
            shapes = [
                {
                    "shape": "box",
                    "size_m": [0.1, 0.1, 0.1],
                    "position_m": [0, 0, 0],
                    "rgba": [1, 1, 1, 1],
                    "mass_kg": 0.1,
                }
            ]
            pos, quat = [0.3, 0, 0.4], [1, 0, 0, 0]
            asset = {
                "id": "fixture",
                "mobility": "articulated",
                "position_m": pos,
                "quaternion_wxyz": quat,
                "confidence": 1.0,
                "parts": [{"id": "base", "position_m": [0, 0, 0], "geometry": shapes}]
                + [
                    {
                        "id": part,
                        "parent": "base",
                        "position_m": shift,
                        "geometry": shapes,
                        "joint": {"type": "hinge", "axis": [1, 0, 0], "range": [0, 1.5]},
                    }
                    for part, shift in (("pedal", [0, 0.2, 0]), ("lid", [0, 0, 0.2]))
                ],
                "couplings": [{"dependent_part": "lid", "driver_part": "pedal", "ratio": 6.0}],
                "keyframes": [
                    {
                        "time_s": t,
                        "position_m": pos,
                        "quaternion_wxyz": quat,
                        "joint_values": {"pedal": v, "lid": v * 6},
                    }
                    for t, v in ((0.0, 0.0), (1.0, 0.1))
                ],
            }
            spec = {
                "schema": "yanling.scene.v1",
                "coordinate_system": "meters_z_up",
                "objects": [asset],
                "contacts": [],
                "uncertainties": [],
            }
            validate(spec, 1.0)
            assembled, q = proposed(
                robot,
                spec,
                np.array([0.0, 1.0]),
                {"smpl_scale": [1], "ground_z": [0]},
                np.repeat(model.qpos0[None], 2, axis=0),
                base / "compiled",
            )
            self.assertEqual(assembled.neq, 1)
            self.assertAlmostEqual(assembled.eq_data[0, 1], 6)
            self.assertAlmostEqual(
                q[-1, assembled.joint("object_fixture_lid_joint").qposadr[0]], 0.6
            )
            asset["keyframes"][-1]["joint_values"]["lid"] = 0.2
            with self.assertRaisesRegex(ValueError, "violate a mechanism coupling"):
                validate(spec, 1.0)

    def test_native_evidence_uses_local_geometry(self):
        from Video2Sim.scene.contact_process import local_native_process

        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><geom type="plane" pos="0 0 .2" size="2 2 .1"/>'
            '<body name="fixture" pos=".6 0 .7"><geom name="fixture_shell" type="box" '
            'size=".1 .1 .1"/></body></worldbody></mujoco>'
        )
        times = np.arange(10) / 30
        joints = np.full((10, 55, 3), 2.0)
        joints[:, [21, 40, 43, 46]] = [0.50, 0, 0.7]
        joints[:, 10] = [0, 0, 0.21]
        observed = np.ones((10, 2), dtype=bool)
        states = np.repeat(model.qpos0[None], len(times), axis=0)
        result = local_native_process(model, states, joints, times, observed, 0.02, None)
        self.assertEqual(result["source"], "local_native_geometry")
        self.assertEqual(result["coverage"]["right_hand"]["status"], "inferred")
        self.assertTrue(any(event["object"] == "ground" for event in result["events"]))
        observed[:, 1] = False
        partial = local_native_process(model, states, joints, times, observed, 0.02, None)
        self.assertEqual(partial["coverage"]["right_hand"]["status"], "unknown")
        self.assertTrue(all(e["effector"] != "right_hand" for e in partial["events"]))
