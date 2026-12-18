"""CPU regressions for measured mesh anchors and independent tabletop replay."""

import unittest

import numpy as np

from Video2Sim.retargeting.contacts import bind_image_anchors
from Video2Sim.retargeting.mesh_grasp import _placement, observed_lifts, resolve_profile
from Video2Sim.simulation.tabletop import audit_return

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
            query.return_value = dict(result, verdict="uncertain")
            self.assertIs(review("uncertain"), process)
            query.return_value = dict(result, confirmation_frame="a.jpg")
            self.assertIs(review("wrong"), process)
            self.assertEqual(query.call_count, 3)
