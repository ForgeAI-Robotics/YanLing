import copy
import unittest

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from Video2Sim.scene.contact_placement import source_layout
from Video2Sim.scene.orientation import (
    cameras,
    local_point,
    relative_audit,
    solve,
    validate_evidence,
)


class SceneOrientationTests(unittest.TestCase):
    def test_camera_transforms_the_shaped_pelvis_consistently(self):
        rest = np.array([0.03, -0.38, 0.07])
        world_translation = np.array([[0.2, 1.1, 0.3]])
        camera_translation = np.array([[0.15, 0.1, 3.0]])
        source_pose = {"transl": world_translation, "global_orient": np.zeros((1, 3))}
        image_pose = {
            "transl": camera_translation,
            "global_orient": np.array([[2.1, 0.3, 0.1]]),
            "intrinsics": np.eye(3)[None],
        }
        world_pelvis = Rotation.from_euler("x", 90, degrees=True).apply(world_translation + rest)[0]
        rotation, shift, _ = cameras(source_pose, image_pose, world_pelvis)
        np.testing.assert_allclose(
            rotation[0] @ world_pelvis + shift[0], camera_translation[0] + rest
        )

    def fixture(self):
        obj = {
            "id": "receiver",
            "mobility": "static",
            "position_m": [0.10, 0.20, 0.0],
            "quaternion_wxyz": [0, 0, 0, 1],
            "parts": [
                {
                    "id": "base",
                    "parent": None,
                    "position_m": [0, 0, 0],
                    "geometry": [
                        {"position_m": xyz, "size_m": [0.05] * 3}
                        for xyz in ([0, -0.23, 0.09], [-0.20, 0.19, 0.5], [0.17, 0.1, 0.29])
                    ],
                }
            ],
        }
        frames = {f"frame_{i}.jpg": i for i in range(4)}
        view = Rotation.from_euler("x", -82, degrees=True).as_matrix()
        rot = np.tile(view, (4, 1, 1))
        shift = np.array([[0.05 * i, 0.12, 2.0] for i in range(4)])
        intrinsics = np.tile([[650, 0, 400], [0, 650, 300], [0, 0, 1]], (4, 1, 1))
        size = np.array([800, 600])
        rows = []
        for frame, i in frames.items():
            for j in range(3):
                row = {
                    "object": "receiver",
                    "frame": frame,
                    "part": "base",
                    "geometry": j,
                    "point": "center",
                    "evidence": "visible asymmetric feature",
                }
                world = local_point(obj, row, i) + [0.15, 0.31, 0]
                xyz = intrinsics[i] @ (rot[i] @ world + shift[i])
                rows.append({**row, "uv": (xyz[:2] / xyz[2] / size).tolist()})
        return {"objects": [obj]}, frames, rows, (rot, shift, intrinsics, size)

    def test_reprojection_corrects_a_reversed_asset_and_rejects_bad_held_out_evidence(self):
        initial, frames, rows, camera = self.fixture()
        validate_evidence(
            {"schema": "yanling.orientation-evidence.v1", "observations": rows},
            initial["objects"],
            frames,
        )
        corrected, report = solve(initial, rows, frames, np.arange(4), camera)
        self.assertEqual(report["receiver"]["status"], "visual_reprojection_passed")
        self.assertAlmostEqual(abs(report["receiver"]["yaw_correction_deg"]), 180, places=4)
        np.testing.assert_allclose(
            corrected["objects"][0]["position_m"], [0.15, 0.31, 0], atol=1e-6
        )
        self.assertEqual(initial["objects"][0]["quaternion_wxyz"], [0, 0, 0, 1])
        wrong = copy.deepcopy(rows)
        wrong[6]["uv"][0] += 0.1
        rejected, report = solve(initial, wrong, frames, np.arange(4), camera)
        self.assertEqual(rejected, initial)
        self.assertEqual(report["receiver"]["reason"], "landmarks_do_not_reproject")

    def test_holdout_uses_an_informative_frame_if_the_midpoint_is_sparse(self):
        initial, frames, rows, camera = self.fixture()
        trimmed = [row for row in rows if row["frame"] != "frame_2.jpg" or row["geometry"] == 0]
        _, report = solve(initial, trimmed, frames, np.arange(4), camera)
        self.assertEqual(report["receiver"]["status"], "visual_reprojection_passed")
        self.assertNotEqual(report["receiver"]["held_out_source_frame"], 2)

    def test_evidence_cannot_name_unsupplied_frames_or_duplicate_landmarks(self):
        initial, frames, rows, _ = self.fixture()
        response = {"schema": "yanling.orientation-evidence.v1", "observations": [rows[0], rows[0]]}
        with self.assertRaises(ValueError):
            validate_evidence(response, initial["objects"], frames)
        response["observations"] = [{**rows[0], "frame": "unsupplied.jpg"}]
        with self.assertRaises(ValueError):
            validate_evidence(response, initial["objects"], frames)

    def test_relative_audit_detects_rotated_object_even_when_robot_turn_is_unchanged(self):
        model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
          <body name='pelvis'><freejoint/><geom size='.1'/></body>
          <body name='object_receiver' pos='.7 0 .2'><geom size='.1'/></body>
        </worldbody></mujoco>""")
        body = model.body("object_receiver").id
        event = {"target_body": body, "start_frame": 0, "end_frame": 2}
        states = np.tile(model.qpos0, (2, 1))
        xy, yaw = np.zeros((2, 2)), np.zeros(2)
        layout = source_layout(model, [event], xy[0], yaw[0], states[0])
        self.assertTrue(
            all(
                c["passed"]
                for c in relative_audit(model, states, [event], layout, xy, yaw, limit_deg=25)
            )
        )
        model.body_quat[body] = [0, 0, 0, 1]
        checks = relative_audit(model, states, [event], layout, xy, yaw, limit_deg=25)
        self.assertFalse(any(c["passed"] for c in checks))
        self.assertAlmostEqual(checks[0]["yaw_error_deg"], 180)
        self.assertAlmostEqual(checks[0]["bearing_error_deg"], 0)
