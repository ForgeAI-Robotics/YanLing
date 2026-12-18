"""CPU tests for the tabletop candidate search and free-object replay boundary."""

import itertools
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from Video2Sim.retargeting import grasp_search as search
from Video2Sim.retargeting.contact_search import register, resting_transform
from Video2Sim.retargeting.mesh_grasp import resolve_profile


class SupportTests(unittest.TestCase):
    def test_level_and_reverse_without_rescaling(self):
        box = np.array(list(itertools.product([-1, 1], repeat=3))) * [0.02, 0.052, 0.035]
        tilt = Rotation.from_euler("xyz", [0.13, 0.07, -0.27])
        points = tilt.apply(box)
        straight = resting_transform(points, np.zeros(3)).apply(points)
        reverse = resting_transform(points, np.zeros(3), reverse=True).apply(points)
        np.testing.assert_allclose(np.ptp(straight, axis=0), [0.04, 0.104, 0.07], atol=1e-10)
        np.testing.assert_allclose(reverse, straight * [-1, -1, 1], atol=1e-10)

    def test_no_stable_face_and_degenerate_geometry(self):
        box = np.array(list(itertools.product([-1, 1], repeat=3)))
        with self.assertRaisesRegex(ValueError, "support"):
            resting_transform(box, [5.0, 5.0, 0.0])
        with self.assertRaisesRegex(ValueError, "volumetric"):
            resting_transform(box * [1, 1, 0], np.zeros(3))

    def test_registration_preserves_support_height_and_original_state(self):
        import mujoco as mj

        model = mj.MjModel.from_xml_string("""
        <mujoco><asset><mesh name="box" scale=".02 .05 .03"
        vertex="-1 -1 -1 1 -1 -1 1 1 -1 -1 1 -1 -1 -1 1 1 -1 1 1 1 1 -1 1 1"/></asset>
        <worldbody><body pos=".4 -.2 .76" euler="12 5 8"><freejoint/>
        <geom type="mesh" mesh="box"/></body></worldbody></mujoco>""")
        pose = model.qpos0.copy()
        before = search.mesh_grasp._mesh_offsets(model, pose, 0)
        adjusted, vertices = register(model, pose, 0, 0)
        np.testing.assert_array_equal(pose, model.qpos0)
        self.assertAlmostEqual(before[:, 2].min() + pose[2], vertices[:, 2].min() + adjusted[2])
        self.assertAlmostEqual(np.linalg.norm(adjusted[3:]), 1.0)


class SearchTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.model = SimpleNamespace(body_weldid=[0, 1], body_jntadr=[0, 1], jnt_qposadr=[0, 1])
        self.q = np.zeros((8, 8))
        self.q[:, 4] = 1
        self.q[1:, 3] = 0.6
        self.times = np.arange(8) / 30
        self.event = {
            "target_body": 1,
            "start_frame": 1,
            "end_frame": 6,
            "tabletop_release": {"destination": "table", "time_s": 7 / 30},
        }
        self.report = {
            "active_object_state_writes": 0,
            "object_welds_added": 0,
            "free_mechanisms": True,
            "tabletop_return": {
                "lifts": [{"peak_frame": 3, "opposed_fraction": 1, "rise_m": 0.05}],
                "final_tilt_deg": 1,
            },
            "max_robot_penetration_m": 0.002,
            "passed": True,
        }
        self.states = self.q.copy()
        self.states[:, 3] = 0
        self.states[3, 3] = 0.05

    def select(self, **settings):
        return search.select_grasp(
            self.model,
            self.q,
            self.times,
            [self.event],
            [self.event],
            resolve_profile({"upright_mesh_grasp": settings}),
            "scene.xml",
            self.path,
        )

    def test_screen_uses_only_initial_pose_and_rejects_extra_lift(self):
        self.states[6, 3] = 0.04
        with patch.object(
            search.constraints, "rollout", return_value=(self.report, self.states)
        ) as sim:
            _, passed, peaks = search._screen(
                "scene", self.path, self.q, self.times, [self.event], 1
            )
        self.assertFalse(passed)
        self.assertEqual(peaks, [3, 6])
        np.testing.assert_array_equal(sim.call_args.args[1][:, 3], np.zeros(8))
        np.testing.assert_array_equal(sim.call_args.args[2], self.times)
        self.assertEqual(self.q[-1, 3], 0.6)

    def test_no_object_writes_or_welds(self):
        for field in ("active_object_state_writes", "object_welds_added"):
            result = dict(self.report, **{field: 1})
            with (
                patch.object(search.constraints, "rollout", return_value=(result, self.states)),
                self.assertRaisesRegex(ValueError, "free object"),
            ):
                search._screen("scene", self.path, self.q, self.times, [self.event], 1)

    def test_retry_preserves_release_and_stops_on_first_pass(self):
        release = self.event["tabletop_release"].copy()
        with (
            patch.object(
                search.mesh_grasp,
                "calibrate",
                side_effect=[ValueError("infeasible"), (self.q, {"mesh_grasp": {}})],
            ) as fit,
            patch.object(
                search.constraints, "rollout", return_value=(self.report, self.states)
            ) as sim,
        ):
            _, report = self.select()
        self.assertEqual(fit.call_count, 2)
        self.assertEqual(sim.call_count, 1)
        self.assertEqual(report["mesh_grasp"]["search"]["accepted"], 1)
        self.assertTrue(sim.call_args.args[3][0]["overhand_pinch"])
        self.assertEqual(self.event["tabletop_support"], "table")
        self.assertEqual(self.event["tabletop_release"], release)

    def test_rejection_does_not_promote_a_grip_or_leak_support_settings(self):
        self.report["passed"] = False
        with (
            patch.object(search.mesh_grasp, "calibrate", return_value=(self.q, {"mesh_grasp": {}})),
            patch.object(
                search.constraints, "rollout", return_value=(self.report, self.states)
            ) as sim,
        ):
            _, report = self.select(search_attempts=2)
        self.assertEqual(sim.call_count, 2)
        self.assertIsNone(report["mesh_grasp"]["search"]["accepted"])
        self.assertNotIn("overhand_pinch", self.event)
        self.assertNotIn("tabletop_support", self.event)

    def test_explicit_placement_and_budget(self):
        with (
            patch.object(search.mesh_grasp, "calibrate") as fit,
            patch.object(search.constraints, "rollout") as sim,
        ):
            self.select(shift_x_m=0.0)
            self.select(search_attempts=1)
            self.assertEqual(fit.call_count, 2)
            sim.assert_not_called()
            for invalid in (0, 14, True, 1.5):
                with self.assertRaises(ValueError):
                    self.select(search_attempts=invalid)

    def test_no_feasible_pose_records_rejections(self):
        with (
            patch.object(search.mesh_grasp, "calibrate", side_effect=ValueError("infeasible")),
            self.assertRaisesRegex(ValueError, "No feasible"),
        ):
            self.select()
        record = json.loads((self.path / "selection.json").read_text())
        self.assertIsNone(record["accepted"])
        self.assertEqual(len(record["attempts"]), 9)

    def test_numerical_failure_is_recorded_and_never_accepted(self):
        with (
            patch.object(search.mesh_grasp, "calibrate", return_value=(self.q, {"mesh_grasp": {}})),
            patch.object(
                search.constraints,
                "rollout",
                side_effect=[FloatingPointError("bad acceleration"), (self.report, self.states)],
            ),
        ):
            _, report = self.select()
        log = report["mesh_grasp"]["search"]
        self.assertIn("simulation_error", log["attempts"][0])
        self.assertEqual(log["accepted"], 1)

    def test_search_revisions_invalidate_contact_stage(self):
        from Video2Sim.artifacts import stage_inputs

        for module in ("contact_search", "grasp_search", "mesh_grasp", "grip_feedback"):
            code = {f"Video2Sim/retargeting/{module}.py": "changed"}
            self.assertEqual(stage_inputs("06_scene_and_contacts", {"code": code})["code"], code)
            self.assertEqual(stage_inputs("02_human", {"code": code})["code"], {})
