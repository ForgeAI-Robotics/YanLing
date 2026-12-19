"""CPU regressions for measured mesh anchors and independent tabletop replay."""

import unittest

import numpy as np

from Video2Sim.retargeting.contacts import bind_image_anchors
from Video2Sim.retargeting.mesh_grasp import _flat_mesh, _placement, observed_lifts, resolve_profile
from Video2Sim.simulation.tabletop import audit_return, configure_support, free_object, lift_peaks

SCENE = """
<mujoco>
<asset><mesh name="block" scale=".02 .022 .05" vertex="
-1 -1 -1  1 -1 -1  1 1 -1  -1 1 -1
-1 -1 1  1 -1 1  1 1 1  -1 1 1"/></asset>
<worldbody>
<body name="object_table"><geom type="box" size=".5 .5 .025" pos="0 0 .9251"/></body>
<body name="object_item" pos="0 0 1"><freejoint/>
<body name="object_item_base"><geom type="mesh" mesh="block"/></body></body>
<body name="left_o6_thumb_distal" pos=".4 0 1"><freejoint/><geom size=".01"/></body>
<body name="left_o6_hand_base_link" pos=".45 0 1"><freejoint/><geom size=".01"/></body>
</worldbody></mujoco>
"""


class MeshGraspTests(unittest.TestCase):
    def setUp(self):
        import mujoco as mj

        self.m = mj.MjModel.from_xml_string(SCENE)
        self.obj = self.m.body("object_item_base").id
        self.t = np.arange(31) / 30
        self.q = np.tile(self.m.qpos0, (len(self.t), 1))
        self.q[12:18, 2] += 0.08
        self.q[12:18, 16] += 0.08
        self.event = {
            "target_body": self.obj,
            "effector": "left_hand",
            "kind": "grasp",
            "event_id": "lift",
            "point_local_m": [0.0, 0.0, 0.0],
            "status": "observed",
            "start_frame": 10,
            "end_frame": 22,
        }
        self.release = {"grasp_event": "lift", "destination": "table", "time_s": 1.0}

    def ray(self, x):
        camera = (
            np.eye(3)[None],
            np.zeros((1, 3)),
            np.array([[[500, 0, 50], [0, 500, 50], [0, 0, 1]]]),
        )
        event = dict(self.event, image_anchor={"time_s": 0.0, "uv_normalized": [x, 0.5]})
        failures = bind_image_anchors(
            self.m, self.q, self.t, [event], camera, np.array([0.0]), np.array([100, 100]), 1.0, 0.0
        )
        return event, failures

    def test_visible_mesh_is_bound_in_part_frame(self):
        event, failures = self.ray(0.5)
        self.assertEqual(failures, [])
        np.testing.assert_allclose(event["point_local_m"], [0, 0, -0.05], atol=1e-6)
        self.assertEqual(event["image_anchor_binding"], "measured_ray_intersection")

    def test_near_and_distant_misses_remain_unverified(self):
        near, missed = self.ray(0.62)
        self.assertEqual(missed, ["lift"])
        self.assertEqual(near["image_anchor_binding"], "estimated_nearby_mesh_intersection")
        far, missed = self.ray(0.95)
        self.assertEqual(missed, ["lift"])
        self.assertNotIn("image_anchor_offset_px", far)

    def test_default_profile_and_overrides(self):
        defaults = resolve_profile({})
        self.assertEqual(defaults, resolve_profile({"upright_mesh_grasp": True}))
        self.assertIsNone(resolve_profile({"upright_mesh_grasp": False}))
        custom = resolve_profile({"upright_mesh_grasp": {"shift_x_m": 0.0}})
        self.assertEqual(custom["pitch_rad"], defaults["pitch_rad"])
        lifts = [dict(self.event, tabletop_release=self.release)]
        points = np.zeros((len(self.t), 3))
        initial = _placement(self.m, self.q, lifts, points, 0, custom)
        np.testing.assert_allclose(initial, [0, 0, 0.99995])
        with self.assertRaises(ValueError):
            _placement(self.m, self.q, lifts, points, 0, {"shift_x_m": 0.20})
        self.q[0, 2] += 0.02
        with self.assertRaises(ValueError):
            _placement(self.m, self.q, lifts, points, 0, custom)

    def test_automatic_grasp_requires_confirmed_grasp_and_release(self):
        feet = [
            {
                "target_body": 0,
                "effector": side + "_foot",
                "kind": "support",
                "start_frame": 0,
                "end_frame": 31,
            }
            for side in ("left", "right")
        ]
        grip, _ = self.ray(0.5)

        def detect(event, releases, coverage=True, evidence=None):
            return observed_lifts(
                self.m,
                self.q,
                self.t,
                [*feet, event],
                {"releases": releases, "coverage": evidence or {}},
                np.full((len(self.t), 2), coverage),
            )

        self.assertTrue(detect(grip, [self.release]))
        self.assertIsNone(detect(dict(grip, kind="push"), [self.release]))
        self.assertIsNone(detect(grip, []))
        self.assertIsNone(detect(grip, [self.release], False))
        evidence = {"left_hand": {"status": "observed", "evidence": "Visible enclosure"}}
        for x in (0.62, 0.95):
            miss = dict(self.ray(x)[0], confidence=0.95)
            self.assertIsNone(detect(miss, [self.release]))
            self.assertTrue(detect(miss, [self.release], evidence=evidence))
            self.assertNotEqual(miss["image_anchor_binding"], "measured_ray_intersection")
            self.assertIsNone(detect(miss, [self.release], False, evidence))
            self.assertIsNone(detect(dict(miss, kind="push"), [self.release], evidence=evidence))
        # Future object motion cannot create or suppress a lift.
        self.q[:, 2] = 1
        self.assertTrue(detect(grip, [self.release]))
        self.q[12:18, 2] += 0.08
        self.q[:, 16] = 1
        self.assertIsNone(detect(grip, [self.release]))

    def test_automatic_placement_is_independent_of_source_xy(self):
        lifts = [dict(self.event, tabletop_release=self.release)]
        points = np.tile([0.38, 0.15, 1.0], (len(self.t), 1))
        # Separate the synthetic pelvis from the object free joint.
        q = np.column_stack([np.zeros((len(self.q), 7)), self.q])
        q[:, 3] = 1.0
        import mujoco as mj

        model = mj.MjModel.from_xml_string(
            SCENE.replace(
                "<worldbody>",
                '<worldbody><body name="pelvis"><freejoint/><geom size=".01"/></body>',
            )
        )
        lifts[0]["target_body"] = model.body("object_item_base").id
        for xy in ([0.1, 0.1], [-0.3, -0.25]):
            q[:, 7:9] = xy
            wrist = _placement(model, q, lifts, points, 7, {})
            np.testing.assert_allclose(wrist[:2], points[10, :2])
            pinch = _placement(model, q, lifts, points, 7, {}, [0.35, 0.21])
            np.testing.assert_allclose(pinch[:2], [0.35, 0.21])
        with self.assertRaises(ValueError):
            _placement(model, q, lifts, points, 7, {}, [0.85, 0.21])

    def test_right_hand_uses_its_own_observations_and_wrist(self):
        import mujoco as mj

        model = mj.MjModel.from_xml_string(SCENE.replace("left_o6_", "right_o6_"))
        feet = [
            {"target_body": 0, "effector": side + "_foot", "kind": "support", "start_frame": 0, "end_frame": 31}
            for side in ("left", "right")
        ]
        grip = dict(self.ray(0.5)[0], effector="right_hand")
        process = {"releases": [self.release]}
        obs = np.zeros((len(self.t), 2), bool)
        obs[:, 1] = True

        def detect(visible):
            return observed_lifts(model, self.q, self.t, [*feet, grip], process, visible)

        self.assertTrue(detect(obs))
        self.assertIsNone(detect(~obs))
        self.q[:, 16] = 1.0
        self.assertIsNone(detect(obs))

    def test_flat_hull_uses_resting_orientation(self):
        import mujoco as mj

        model = mj.MjModel.from_xml_string(SCENE.replace(".02 .022 .05", ".015 .022 .08"))
        geom = model.body_geomadr[self.obj]
        pose = model.qpos0.copy()
        self.assertIsNone(_flat_mesh(model, pose, geom))
        pose[3:7] = np.array([1, 0, 1, 0]) / np.sqrt(2)
        angle, length = _flat_mesh(model, pose, geom)
        self.assertAlmostEqual(angle, 0, places=5)
        self.assertAlmostEqual(length, 0.16, places=5)

    def test_only_static_support_is_stiffened(self):
        before = self.m.geom_solref.copy()
        configure_support(self.m, "table")
        self.assertAlmostEqual(self.m.geom_solref[0, 0], 0.003)
        np.testing.assert_array_equal(self.m.geom_solref[1:], before[1:])
        with self.assertRaises(ValueError):
            configure_support(self.m, "item")

    def test_transverse_grasp_needs_observed_opening_without_release(self):
        import mujoco as mj

        names = ["thumb_cmc_yaw", "thumb_cmc_pitch"] + [
            digit + "_mcp_pitch" for digit in ("index", "middle", "ring", "pinky")
        ]
        joints = "".join(
            f'<body pos="{i} 0 2"><joint name="left_o6_{name}"/><geom size=".01"/></body>'
            for i, name in enumerate(names)
        )
        scene = SCENE.replace(".02 .022 .05", ".017 .042 .025").replace(
            "</worldbody>", joints + "</worldbody>"
        )
        model = mj.MjModel.from_xml_string(scene)
        q = np.tile(model.qpos0, (len(self.t), 1))
        q[12:18, 16] += 0.08
        q[10:22, -4:] = 0.7
        feet = [
            {
                "target_body": 0,
                "effector": side + "_foot",
                "kind": "support",
                "start_frame": 0,
                "end_frame": 31,
            }
            for side in ("left", "right")
        ]
        process = {"objects": [{"id": "table", "role": "interaction_dependency"}], "releases": []}
        obs = np.ones((len(self.t), 2), bool)

        def detect():
            grip = dict(
                self.event, confidence=0.94, image_anchor_binding="measured_ray_intersection"
            )
            return observed_lifts(model, q, self.t, [*feet, grip], process, obs)

        candidate = detect()[0]
        self.assertTrue(candidate["overhand_pinch"])
        self.assertEqual(candidate["tabletop_support"], "table")
        self.assertNotIn("tabletop_release", candidate)
        self.assertEqual(process["releases"], [])
        obs[22:, 0] = False
        self.assertIsNone(detect())
        obs[:, 0] = True
        q[22:, -4:] = 0.7
        self.assertIsNone(detect())

    def test_only_separate_excursions_above_threshold_count(self):
        height = np.array([0.0, 0.025, 0.03, 0.04, 0.03, 0.025, 0.05, 0.05, 0.0])
        self.assertEqual(lift_peaks(height), [3, 6])
        self.assertEqual(lift_peaks(height[:2]), [])

    def test_preexisting_object_constraints_and_fixed_support(self):
        import mujoco as mj

        self.assertTrue(free_object(self.m, self.obj))
        self.assertFalse(free_object(self.m, self.m.body("object_table").id))
        for link in (
            '<weld body1="object_item" body2="left_o6_hand_base_link"/>',
            '<connect body1="object_item_base" anchor="0 0 0"/>',
            '<weld site1="handle" site2="tip"/>',
        ):
            scene = SCENE.replace('<geom type="mesh"', '<site name="handle"/><geom type="mesh"')
            scene = scene.replace('pos=".4 0 1">', 'pos=".4 0 1"><site name="tip"/>')
            scene = scene.replace("</mujoco>", f"<equality>{link}</equality></mujoco>")
            with self.subTest(link=link):
                model = mj.MjModel.from_xml_string(scene)
                self.assertFalse(free_object(model, self.obj))

    def test_other_hand_cannot_hold_the_returned_mesh(self):
        import mujoco as mj

        scene = SCENE.replace("left_o6_hand_base_link", "right_o6_hand_base_link")
        model = mj.MjModel.from_xml_string(scene)
        event = dict(self.event, tabletop_support="table")
        report = {
            "held_samples": [
                {
                    "frame": i,
                    "effector": "left_hand",
                    "normal_force_by_region_n": {"thumb": 1.0, "index": 1.0},
                }
                for i in range(10, 22)
            ]
        }
        self.q[10:22, 7] = 0.029
        self.q[10:22, 9] = self.q[10:22, 2]
        self.assertTrue(audit_return(model, self.q, self.t, [event], report)["passed"])
        self.q[-1, 14] = -0.029
        result = audit_return(model, self.q, self.t, [event], report)
        self.assertTrue(result["final_hand_contact"])
        self.assertFalse(result["passed"])

    def test_audit_rejects_no_lift_no_opposition_and_no_release(self):
        event = dict(self.event, tabletop_release=self.release)
        self.q[10:22, 7] = 0.029
        self.q[10:22, 9] = self.q[10:22, 2]
        report = {
            "held_samples": [
                {
                    "frame": i,
                    "effector": "left_hand",
                    "normal_force_by_region_n": {"thumb": 1.0, "index": 1.0},
                }
                for i in range(10, 22)
            ]
        }

        def check(q, forces=report):
            return audit_return(self.m, q, self.t, [event], forces)["passed"]

        self.assertTrue(check(self.q))
        inferred = dict(self.event, tabletop_support="table")
        result = audit_return(self.m, self.q, self.t, [inferred], report)
        self.assertFalse(result["source_release_observed"])
        self.assertTrue(result["passed"])
        horizontal = self.q.copy()
        horizontal[:, 3:7] = np.array([1, 0, 1, 0]) / np.sqrt(2)
        tilt = audit_return(self.m, horizontal, self.t, [inferred], report)["final_tilt_deg"]
        self.assertAlmostEqual(tilt, 0, places=5)
        horizontal[-1, 3:7] = [1, 0, 0, 0]
        tilt = audit_return(self.m, horizontal, self.t, [inferred], report)["final_tilt_deg"]
        self.assertAlmostEqual(tilt, 90, places=5)
        floating = self.q.copy()
        floating[5, 2] += 0.04
        self.assertFalse(check(floating))
        attached = self.q.copy()
        attached[0, 7] = 0.029
        self.assertFalse(check(attached))
        gap = self.q.copy()
        gap[12:18, 7] = 0.4
        self.assertFalse(check(gap))
        self.assertFalse(check(self.q, {"held_samples": []}))
        static = self.q.copy()
        static[:, 2] = static[:, 9] = 1.0
        self.assertFalse(check(static))
        self.q[22:, 7] = 0.029
        self.assertFalse(check(self.q))

    def test_release_review_is_bounded_and_preserves_uncertainty(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from Video2Sim.scene.director import review_tabletop_release

        config = {
            "provider": "codex-cli",
            "asset_hints": [{"object": "cup", "shape": "cylinder"}],
        }
        process = {
            "schema": "yanling.contact-process.v1",
            "uncertainties": [],
            "objects": [
                {"id": "cup", "role": "direct_contact", "reason": "In hand"},
                {"id": "desk", "role": "interaction_dependency", "reason": "Support"},
            ],
            "events": [
                dict(
                    self.event,
                    id="lift",
                    object="cup",
                    part="base",
                    confidence=0.95,
                    start_s=0.3,
                    end_s=0.75,
                    evidence="Enclosed",
                    image_anchor={"time_s": 0.4, "uv_normalized": [0.5, 0.5]},
                )
            ],
            "coverage": {
                side: {
                    "status": "observed" if side == "left_hand" else "unknown",
                    "evidence": "Only the left grip is visible",
                }
                for side in ("left_hand", "right_hand", "left_foot", "right_foot")
            },
        }
        images = ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
        result = {
            "verdict": "detached",
            "support": "desk",
            "confirmation_frame": "d.jpg",
            "evidence": "A gap is visible",
        }
        with tempfile.TemporaryDirectory() as tmp, patch("Text2Video.director.query") as query:

            def review(name, source=process):
                return review_tabletop_release(source, images, 1.0, config, Path(tmp) / name)

            query.return_value = result
            updated = review("review")
            self.assertEqual(updated["releases"][0]["time_s"], 1.0)
            self.assertNotIn("releases", process)
            self.assertEqual(query.call_args.kwargs["images"], images[-3:])
            self.assertIs(review("existing", updated), updated)
            self.assertEqual(query.call_count, 1)
            right = {
                **process,
                "events": [dict(process["events"][0], effector="right_hand")],
                "coverage": {
                    **process["coverage"],
                    "left_hand": process["coverage"]["right_hand"],
                    "right_hand": {"status": "observed", "evidence": "Right hand visible"},
                },
            }
            self.assertTrue(review("right", right)["releases"])
            self.assertEqual(query.call_count, 2)
            query.return_value = dict(result, verdict="uncertain")
            self.assertIs(review("uncertain"), process)
            query.return_value = dict(result, confirmation_frame="a.jpg")
            self.assertIs(review("wrong"), process)
            self.assertEqual(query.call_count, 4)
