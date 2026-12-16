"""Task-independent contact selection, absence and uncertainty regression checks."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from Video2Sim.retargeting.contacts import contact_target, from_proposal, surface_point
from Video2Sim.scene.contact_process import (
    bind_scene,
    contact_requirements,
    select_native,
    validate_process,
)
from Video2Sim.scene.director import analyze
from Video2Sim.scene.specification import validate


class MeshContactTests(unittest.TestCase):
    def test_idle_arm_clearance_preserves_the_contacting_arm(self):
        import mujoco

        from Video2Sim.retargeting.clearance import project_idle_arms

        model = mujoco.MjModel.from_xml_string("""
            <mujoco><worldbody>
              <body name="left_hip"><geom type="sphere" pos=".30 -.03 0" size=".03"/></body>
              <body name="left_shoulder">
                <joint name="left_shoulder_yaw" axis="0 0 1" range="-90 90"/>
                <geom type="sphere" pos=".30 0 0" size=".03" mass=".1"/>
              </body>
              <body name="right_shoulder" pos="0 1 0">
                <joint name="right_shoulder_yaw" axis="0 0 1" range="-90 90"/>
                <geom type="sphere" pos=".30 0 0" size=".03" mass=".1"/>
              </body>
            </worldbody></mujoco>
        """)
        input_margin = model.geom_margin.copy()
        q = np.tile(model.qpos0, (5, 1))
        q[:, 1] = .1
        event = {"effector": "right_hand", "start_frame": 0, "end_frame": len(q)}
        fixed, report = project_idle_arms(model, q, np.arange(len(q)) / 30., [event])
        self.assertLess(report["minimum_before_m"], -.02)
        self.assertGreater(report["minimum_after_m"], .002)
        self.assertGreater(report["minimum_midpoint_m"], .002)
        self.assertEqual(report["penetrating_frames"], [])
        np.testing.assert_array_equal(fixed[:, 1], q[:, 1])
        np.testing.assert_array_equal(model.geom_margin, input_margin)

        # A fast sweep can collide even when neither sampled pose overlaps.
        sweep = q[:2].copy()
        sweep[:, 0] = [-.5, .5]
        _, between_frames = project_idle_arms(model, sweep, np.arange(2) / 30., [event])
        self.assertEqual(between_frames["penetrating_frames"], [])
        self.assertEqual(between_frames["penetrating_midpoints"], [0])

    def test_planar_touch_offset_follows_rotated_surface_normal(self):
        from types import SimpleNamespace

        data = SimpleNamespace(
            xpos=np.array([[0., 0., 0.], [1., 2., 3.]]),
            xmat=np.array([np.eye(3).ravel(), [0., -1., 0., 1., 0., 0., 0., 0., 1.]]),
        )
        event = {
            "kind": "touch", "target_body": 1, "point_local_m": [.1, 0., 0.],
            "surface_normal_local": [0., -1., 0.], "surface_offset_m": .018,
        }
        np.testing.assert_allclose(contact_target(data, event), [1.018, 2.1, 3.])

    def test_contact_distance_reaches_the_face_between_sparse_vertices(self):
        import mujoco

        model = mujoco.MjModel.from_xml_string("""
            <mujoco>
              <asset>
                <mesh name="cube" vertex="
                  -.1 -.1 -.1   -.1 -.1 .1   -.1 .1 -.1   -.1 .1 .1
                   .1 -.1 -.1    .1 -.1 .1    .1 .1 -.1    .1 .1 .1"/>
              </asset>
              <worldbody>
                <geom name="mesh" type="mesh" mesh="cube"/>
              </worldbody>
            </mujoco>
        """)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        nearest, distance = surface_point(model, data, 0, np.array([.11, 0., 0.]))
        self.assertAlmostEqual(distance, .01, places=6)
        np.testing.assert_allclose(nearest, [.1, 0., 0.], atol=1e-6)


def process(effector=None, status="observed"):
    value = {
        "schema": "yanling.contact-process.v1",
        "summary": "Fixture",
        "coverage": {
            s: {"status": "none", "evidence": "Visible without non-ground object contact"}
            for s in ("left_hand", "right_hand", "left_foot", "right_foot")
        },
        "objects": [],
        "events": [],
        "uncertainties": [],
    }
    if effector:
        value["objects"] = [
            {
                "id": "parcel",
                "label": "Parcel",
                "role": "direct_contact",
                "reason": "Touched in video",
            }
        ]
        value["events"] = [
            {
                "id": "event_01",
                "effector": effector,
                "body_part": effector,
                "object": "parcel",
                "part": "base",
                "start_s": 0.0,
                "end_s": 1.0,
                "kind": "touch",
                "status": status,
                "confidence": 0.9,
                "evidence": "Visible frame sequence",
            }
        ]
        if effector in value["coverage"]:
            value["coverage"][effector]["status"] = (
                "observed" if status == "observed" else "unknown"
            )
    return value


def empty_scene():
    return {
        "schema": "yanling.scene.v1",
        "coordinate_system": "meters_z_up",
        "objects": [],
        "contacts": [],
        "uncertainties": [],
    }


class ContactProcessTests(unittest.TestCase):
    def test_hand_only_and_foot_only_need_no_other_contact(self):
        for effector in ("right_hand", "left_foot"):
            p = process(effector)
            validate_process(p, 1)
            self.assertEqual(len(p["events"]), 1)

    def test_no_contact_can_have_no_reconstructed_objects(self):
        p = process()
        validate_process(p, 1)
        s = bind_scene(validate(empty_scene(), 1), p)
        self.assertEqual(s["objects"], [])
        result = contact_requirements([], p, np.zeros((2, 2), bool), np.array([0.0, 1.0]))
        self.assertTrue(result["contact_evidence_passed"])
        self.assertTrue(result["no_object_contact_required"])

    def test_hidden_hand_is_unknown_not_negative(self):
        p = process()
        p["coverage"]["left_hand"]["status"] = "unknown"
        validate_process(p, 1)
        r = contact_requirements([], p, np.zeros((2, 2), bool), np.array([0.0, 1.0]))
        self.assertFalse(r["contact_evidence_passed"])

    def test_contradictory_absence_rejected(self):
        p = process("left_foot")
        p["coverage"]["left_foot"]["status"] = "none"
        with self.assertRaises(ValueError):
            validate_process(p, 1)

    def test_evidence_and_finite_time_required(self):
        p = process("right_hand")
        p["events"][0]["end_s"] = float("nan")
        with self.assertRaises(ValueError):
            validate_process(p, 1)

    def test_unused_hand_visibility_not_a_requirement(self):
        events = [{"effector": "right_hand", "start_frame": 1, "end_frame": 3}]
        hands = np.zeros((4, 2), bool)
        hands[1:3, 1] = True
        r = contact_requirements(events, process("right_hand"), hands, np.arange(4))
        self.assertTrue(r["contact_evidence_passed"])
        self.assertEqual(r["required_effectors"], ["right_hand"])

    def test_uncertain_contact_not_imposed_even_at_high_confidence(self):
        import mujoco

        m = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
        spec = {"contacts": [{"effector": "right_hand", "status": "uncertain", "confidence": 0.99}]}
        self.assertEqual(from_proposal(spec, np.array([0.0, 1.0]), m, 1.0), [])

    def test_scene_cannot_add_background_objects(self):
        s = empty_scene()
        s["objects"] = [{"id": "unrelated_chair"}]
        with self.assertRaises(ValueError):
            bind_scene(s, process())

    def test_scene_cannot_invent_contact_or_extend_after_release(self):
        p = process("right_hand")
        s = empty_scene()
        s["objects"] = [{"id": "parcel"}]
        s["contacts"] = [{**p["events"][0], "event_id": "event_01", "end_s": 1.2}]
        with self.assertRaises(ValueError):
            bind_scene(s, p)
        s["contacts"] = []
        with self.assertRaises(ValueError):
            bind_scene(s, p)

    def test_ground_is_implicit_and_transformed_once(self):
        import mujoco

        m = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><geom type="plane" size="1 1 .1"/></worldbody></mujoco>'
        )
        s = empty_scene()
        s["contacts"] = [
            {
                "effector": "left_foot",
                "object": "ground",
                "part": "floor",
                "start_s": 0.0,
                "end_s": 1.0,
                "confidence": 0.9,
                "point_local_m": [1.0, 0.0, 0.2],
            }
        ]
        validate(s, 1)
        events = from_proposal(s, np.array([0.0, 1.0]), m, 0.5, 0.2)
        self.assertEqual(events[0]["target_body"], 0)
        np.testing.assert_allclose(events[0]["point_local_m"], [0.5, 0, 0])

    def test_native_contacts_are_clipped_to_visual_phase(self):
        import mujoco

        m = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body name="object_base"><geom type="sphere" size=".1"/></body></worldbody></mujoco>'
        )
        p = process("right_hand")
        p["events"][0].update(start_s=0.25, end_s=0.5)
        raw = [
            {
                "target_body": m.body("object_base").id,
                "effector": "right_hand",
                "start_frame": 0,
                "end_frame": 5,
                "confidence": 0.8,
            }
        ]
        events, missing = select_native(raw, p, m, np.linspace(0, 1, 5))
        self.assertEqual(missing, [])
        self.assertEqual((events[0]["start_frame"], events[0]["end_frame"]), (1, 3))

    def test_two_pass_director_uses_analysis_for_geometry(self):
        replies = [process(), empty_scene()]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("Text2Video.director.query", side_effect=replies) as query,
        ):
            result = analyze(
                "Walk without objects",
                [],
                1.0,
                {"provider": "codex-cli", "max_repairs": 0},
                Path(tmp),
            )
            self.assertEqual(query.call_count, 2)
            self.assertEqual(query.call_args_list[1].args[1]["contact_process"]["events"], [])
            self.assertEqual(result["contacts"], [])

    def test_other_body_part_is_not_silently_mapped_to_a_hand(self):
        p = process("other")
        validate_process(p, 1)
        r = contact_requirements([], p, np.ones((2, 2), bool), np.array([0.0, 1.0]))
        self.assertIn("event_01", r["unresolved_event_ids"])


if __name__ == "__main__":
    unittest.main()
