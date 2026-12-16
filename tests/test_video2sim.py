"""CPU contracts and geometry checks; no model weights or API credentials needed."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from Video2Sim.adapters import ingest
from Video2Sim.artifacts import Stages
from Video2Sim.contracts import validate_motion
from Video2Sim.perception.timeline import uniform_motion
from Video2Sim.scene.build import proposed
from Video2Sim.scene.director import sdk_query
from Video2Sim.scene.specification import validate


def motion():
    n = 3
    return {
        "time_s": np.array([0.0, 0.03, 0.1]),
        "translation": np.zeros((n, 3)),
        "root_axis_angle": np.zeros((n, 3)),
        "body_axis_angle": np.zeros((n, 63)),
        "hand_axis_angle": np.zeros((n, 2, 45)),
        "hand_observed": np.ones((n, 2), bool),
        "betas": np.zeros(10),
        "gender": "neutral",
        "up_axis": "z",
    }


def scene():
    part = {
        "id": "base",
        "parent": None,
        "position_m": [0, 0, 0],
        "joint": None,
        "geometry": [
            {
                "shape": "box",
                "size_m": [0.2, 0.1, 0.3],
                "position_m": [0, 0, 0],
                "rgba": [1, 0, 0, 1],
                "mass_kg": 1,
            }
        ],
    }
    return {
        "schema": "yanling.scene.v1",
        "coordinate_system": "meters_z_up",
        "uncertainties": ["Fixture"],
        "objects": [
            {
                "id": "parcel",
                "label": "Parcel",
                "mobility": "free",
                "position_m": [1, 0, 1],
                "quaternion_wxyz": [1, 0, 0, 0],
                "confidence": 0.8,
                "parts": [part],
                "keyframes": [
                    {
                        "time_s": t,
                        "position_m": [1 + t, 0, 1],
                        "quaternion_wxyz": [1, 0, 0, 0],
                        "joint_values": {},
                    }
                    for t in (0, 1)
                ],
            }
        ],
        "contacts": [],
    }


class Contracts(unittest.TestCase):
    def test_both_hands_required(self):
        data = motion()
        data["hand_axis_angle"] = np.zeros((3, 45))
        with self.assertRaises(ValueError):
            validate_motion(data)

    def test_nonfinite_motion_rejected(self):
        data = motion()
        data["translation"][1, 0] = np.nan
        with self.assertRaises(ValueError):
            validate_motion(data)

    def test_variable_rate_resampling_preserves_endpoints_and_rotations(self):
        data = motion()
        data["translation"][:, 0] = data["time_s"]
        data["root_axis_angle"][:, 2] = data["time_s"] * 2
        out = uniform_motion(data)
        validate_motion(out)
        self.assertTrue(np.allclose(np.diff(out["time_s"]), np.diff(out["time_s"])[0]))
        np.testing.assert_allclose(out["translation"][:, 0], out["time_s"])
        np.testing.assert_allclose(out["root_axis_angle"][:, 2], out["time_s"] * 2, atol=1e-6)
        self.assertIn("source_time_s", out)

    def test_distinct_video_ports(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("Video2Sim.adapters.video.probe", return_value={"sha256": "ok"}),
        ):
            for route in ("search", "generate"):
                b = ingest(
                    route, Path(tmp) / "input.mp4", prompt="Lift a parcel", name="lift-parcel"
                )
                self.assertEqual(b.route, route)
                self.assertEqual(b.provenance["synthetic_video"], route == "generate")

    def test_animation_never_silently_falls_back_to_video(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("Video2Sim.adapters.video.probe", return_value={"sha256": "ok"}),
        ):
            p = Path(tmp) / "result.json"
            p.write_text(
                json.dumps(
                    {
                        "route": "interaction",
                        "status": "media_ready",
                        "video": {"path": "input.mp4"},
                    }
                )
            )
            with self.assertRaises(ValueError):
                ingest("interaction", p)

    def test_source_hash_checked(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("Video2Sim.adapters.video.probe", return_value={"sha256": "changed"}),
        ):
            p = Path(tmp) / "result.json"
            p.write_text(
                json.dumps(
                    {
                        "route": "search",
                        "status": "media_ready",
                        "video": {"path": "input.mp4", "sha256": "original"},
                    }
                )
            )
            with self.assertRaises(ValueError):
                ingest("search", p)

    def test_stage_cache_detects_changed_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = Stages(Path(tmp))
            calls = []

            def action(p):
                calls.append(1)
                (p / "data.txt").write_text("valid")

            first = stage.run("observe", {"version": 1}, action)
            self.assertEqual(first, stage.run("observe", {"version": 1}, action))
            (first / "data.txt").write_text("damaged")
            self.assertNotEqual(first, stage.run("observe", {"version": 1}, action))
            self.assertEqual(len(calls), 2)


class SceneTests(unittest.TestCase):
    def test_generic_scene(self):
        validate(scene(), 1)

    def test_invalid_geometry(self):
        for value in (0, float("nan")):
            s = scene()
            s["objects"][0]["parts"][0]["geometry"][0]["size_m"][0] = value
            with self.assertRaises(ValueError):
                validate(s, 1)

    def test_fixed_base_motion_is_not_silently_discarded(self):
        s = scene()
        s["objects"][0]["mobility"] = "static"
        with self.assertRaises(ValueError):
            validate(s, 1)

    def test_contact_must_reference_real_part(self):
        s = scene()
        s["contacts"] = [
            {
                "effector": "right_foot",
                "object": "parcel",
                "part": "missing",
                "start_s": 0,
                "end_s": 1,
                "confidence": 1,
                "point_local_m": [0, 0, 0],
            }
        ]
        with self.assertRaises(ValueError):
            validate(s, 1)

    def test_sdk_request_includes_images_and_configurable_model(self):
        calls = []

        def create(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(output_text=json.dumps(scene()))

        client = SimpleNamespace(responses=SimpleNamespace(create=create))
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"TEST_SCENE_MODEL": "endpoint-model"}),
        ):
            p = Path(tmp) / "frame.jpg"
            p.write_bytes(b"image")
            result = sdk_query(
                "Return JSON",
                {"task": "Lift parcel"},
                [p],
                {"api": {"model_env": "TEST_SCENE_MODEL"}},
                client,
            )
        validate(result, 1)
        self.assertEqual(calls[0]["model"], "endpoint-model")
        self.assertEqual(calls[0]["input"][0]["content"][1]["type"], "input_image")

    def test_collision_refinement_reduces_floor_penetration(self):
        import mujoco

        from Video2Sim.retargeting.contacts import refine

        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><geom type="plane" size="5 5 .1"/><body name="robot"><freejoint/><geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>'
        )
        q = np.tile([0, 0, 0.04, 1, 0, 0, 0], (2, 1)).astype(float)
        refined, _ = refine(model, q, np.array([0.0, 0.1]), [], 7, 30)
        self.assertGreater(refined[:, 2].min(), 0.095)
        self.assertTrue(np.isfinite(refined).all())

    def test_legacy_mechanism_uses_joint_names(self):
        from Video2Sim.scene.build import native_states

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            xml = p / "scene.xml"
            xml.write_text(
                '<mujoco><compiler angle="radian"/><worldbody><body name="lid"><joint name="lid_hinge"/><geom type="sphere" size=".1" mass="1"/></body><body name="pedal"><joint name="pedal_hinge"/><geom type="sphere" size=".1" mass="1"/></body><body name="paper"><freejoint/><geom type="sphere" size=".01" mass=".1"/></body></worldbody></mujoco>'
            )
            np.savez(
                p / "objects.npz",
                paper_position=np.ones((2, 3)),
                paper_rotation=np.tile(np.eye(3), (2, 1, 1)),
                native_pedal_lid_states=np.tile([0.15, 1.0], (2, 1)),
            )
            model, states = native_states(xml, p / "objects.npz")
            np.testing.assert_allclose(states[:, model.joint("lid_hinge").qposadr[0]], 1.0)
            np.testing.assert_allclose(states[:, model.joint("pedal_hinge").qposadr[0]], 0.15)

    def test_compiled_object_transform_and_portable_scene(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            robot = root / "robot.xml"
            robot.write_text(
                '<mujoco><worldbody><body name="robot"><freejoint/><geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>'
            )
            s = scene()
            body = {"smpl_scale": np.array([0.5]), "ground_z": np.array([0.2])}
            rq = np.tile([0, 0, 1, 1, 0, 0, 0], (3, 1))
            model, q = proposed(robot, s, np.array([0, 0.5, 1]), body, rq, root / "out")
            a = model.joint("object_parcel_free").qposadr[0]
            np.testing.assert_allclose(q[:, a], [0.5, 0.75, 1])
            np.testing.assert_allclose(q[:, a + 2], 0.4)
            np.testing.assert_allclose(
                model.geom("object_parcel_base_0").size, [0.05, 0.025, 0.075]
            )
            self.assertTrue((root / "out/scene.xml").is_file())


if __name__ == "__main__":
    unittest.main()
