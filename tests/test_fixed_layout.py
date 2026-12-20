"""Small deterministic checks for fixed-layout event recovery."""

import unittest
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from DataAugment.fixed_layout import Layout, layout_panel, nearest_seed
from Policy.demonstrations.event_fit import event_command
from Policy.demonstrations.fixed import event_proposal, prepare_layout
from Policy.demonstrations.palm import PalmResidual
from Policy.demonstrations.rollout import UnstableTrial
from Policy.native.metrics import chair_heading, measure, topology


def fixture():
    joints = ["waist_yaw", "waist_pitch", "waist_roll"]
    joints += [
        f"{side}_{joint}"
        for side in ("left", "right")
        for joint in ("shoulder_pitch", "shoulder_roll", "elbow")
    ]
    joints += [f"extra_{i}" for i in range(51 - len(joints))]
    bodies = "".join(
        f'<body><joint name="{j}_joint" range="-1 1"/><geom size=".001" contype="0" conaffinity="0"/></body>'
        for j in joints
    )
    model = mj.MjModel.from_xml_string(f"""<mujoco>
      <compiler angle="radian"/>
      <worldbody>
        <body name="pelvis" pos="0 0 1"><freejoint/><geom size=".05"/>{bodies}</body>
        <body name="task_chair_base" pos=".5 0 .1"><freejoint/><geom name="task_back" size=".02"/></body>
        <body name="desk" pos="1 0 .1"><geom size=".02"/></body>
      </worldbody>
    </mujoco>""")
    q = np.tile(model.qpos0, (120, 1))
    q[-1, 58] += 0.15
    events = [
        {
            "effector": s + "_hand",
            "kind": "push",
            "point_local_m": [0, 0, 0],
            "target_body": model.body("task_chair_base").id,
            "start_frame": 40,
            "end_frame": 75,
        }
        for s in ("left", "right")
    ]
    return model, q, {"task": "chair", "events": events}


class LayoutTests(unittest.TestCase):
    def test_strata_are_fixed_and_unique(self):
        first = layout_panel(12)
        self.assertEqual(first, layout_panel(12))
        self.assertNotEqual(first, layout_panel(13))
        self.assertEqual(len(set(first)), 100)
        for name, n, lo, hi in (("easy", 30, 0, 5), ("medium", 40, 5, 15), ("hard", 30, 15, 30)):
            rows = [r for r in first if r.band == name]
            self.assertEqual(len(rows), n)
            for row in rows:
                self.assertLessEqual(lo, 100 * np.hypot(row.x_m, row.y_m))
                self.assertLessEqual(100 * np.hypot(row.x_m, row.y_m), hi)
                self.assertLessEqual(abs(row.yaw_deg), hi)

    def test_fixed_start_rotated_goal_and_static_support(self):
        model, q, profile = fixture()
        before = q.copy()
        request = Layout("test", 0, 0.12, -0.13, 90)
        m, ref, cmd = prepare_layout(model, q, q, request, profile)
        np.testing.assert_array_equal(q, before)
        np.testing.assert_array_equal(ref[0, :58], q[0, :58])
        np.testing.assert_allclose(ref[0, 58:61], [0.62, -0.13, 0.1])
        np.testing.assert_allclose(ref[-1, 58:61], [0.62, 0.02, 0.1])
        np.testing.assert_allclose(m.body("desk").pos, [0.62, 0.37, 0.1])
        np.testing.assert_allclose(model.body("desk").pos, [1, 0, 0.1])
        self.assertAlmostEqual(chair_heading(ref[-1]), np.pi / 2)
        _, proposal = event_proposal(
            m, None, cmd, profile["events"], np.full(12, 0.03), request, q[0, 58:61]
        )
        np.testing.assert_array_equal(proposal[0], ref[0])
        np.testing.assert_array_equal(proposal[:, 58:], ref[:, 58:])
        self.assertFalse(np.array_equal(proposal[:, 7:58], ref[:, 7:58]))

    def test_invalid_overlap_is_a_failure(self):
        m, q, p = fixture()
        q[:, 2] = 0.1
        with self.assertRaises(UnstableTrial):
            prepare_layout(m, q, q, Layout("test", 0, -0.5, 0, 0), p)

    def test_reject_inconsistent_source(self):
        m, q, p = fixture()
        layout = Layout("test", 0, 0.01, 0, 0)
        cmd = q.copy()
        cmd[30, 58] += 0.01
        with self.assertRaises(ValueError):
            prepare_layout(m, q, cmd, layout, p)
        p["events"] = p["events"][:1]
        with self.assertRaises(ValueError):
            prepare_layout(m, q, q, layout, p)

    def test_prior_band_only_and_no_alias(self):
        a, b, c = layout_panel(9)[0], layout_panel(9)[31], layout_panel(9)[75]
        params = np.array([0.2, 0.4])
        self.assertIsNone(nearest_seed(a, [(a, params), (c, params)]))
        result = nearest_seed(b, [(a, params), (b, params * 0)])
        np.testing.assert_array_equal(result, params)
        result[0] = 9
        self.assertEqual(params[0], 0.2)

    def test_contact_schedule_and_palm_frame(self):
        model, q, p = fixture()
        event = p["events"][0]
        result = event_command(model, q, [event], np.full(10, 0.06))
        np.testing.assert_array_equal(q[[0, -1]], result[[0, -1]])
        self.assertGreater(np.abs(result[40] - q[40]).sum(), 0)
        bad = dict(event, end_frame=len(q) - 1)
        with self.assertRaises(ValueError):
            event_command(model, q, [bad], np.zeros(10))
        base = SimpleNamespace(kp=1, kd=1, effort=1)
        with self.assertRaises(ValueError):
            PalmResidual(base, model, {"left": (np.zeros((4, 3)), -np.eye(3), np.zeros(4))})

    def test_rigid_and_swivel(self):
        m, q, _ = fixture()
        q[-1, 61:65] = np.roll(Rotation.from_euler("z", 0.42).as_quat(), 1)
        self.assertAlmostEqual(chair_heading(q[-1]), 0.42)
        self.assertAlmostEqual(chair_heading(np.r_[q[-1], 0.2]), 0.62)
        pairs = topology(m, "pivot")
        self.assertEqual(pairs[m.geom("task_back").id, -1], 4)

    def test_pivot_requires_motion_contact_and_release(self):
        n = 100
        q = np.zeros((n, 65))
        q[:, 2] = 0.8
        q[:, 61] = 1
        q[-1, 58] = 0.21
        q[-1, 61:65] = np.roll(Rotation.from_euler("z", -0.6).as_quat(), 1)
        v = np.zeros((n, 64))
        bodies = np.zeros((n, 13, 3))
        bodies[:, 5, 1] = 0.2
        flags = np.zeros((n - 1, 5))
        flags[:, :2] = 1
        flags[20:30, 3] = 1
        bank = {
            "q": np.arange(7, 36),
            "v": np.arange(6, 35),
            "kp": np.ones(29),
            "kd": np.ones(29),
            "limit": np.ones(29),
            "limits": np.tile([-1, 1], (29, 1)),
        }
        ref = q.copy()

        def success():
            return measure(
                "pivot",
                q,
                v,
                np.zeros((n - 1, 41)),
                bodies,
                np.ones((n, 13)),
                flags,
                bank,
                ref,
                False,
            )["passed"]

        self.assertTrue(success())
        flags[-1, 3] = 1
        self.assertFalse(success())
        flags[:, 3] = 0
        self.assertFalse(success())
        flags[20:30, 3] = 1
        q[-1, 58] = 0.1
        self.assertFalse(success())
        q[-1, 58] = 0.21
        q[-1, 64] *= -1
        self.assertFalse(success())


class ProgressiveTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / "test"
        self.requests = [
            Layout("easy", 0, 0.02, 0.01, 3),
            Layout("easy", 1, 0.025, 0.01, 2),
            Layout("medium", 0, 0.02, 0.08, 11),
        ]
        self.physics = {"passed": True, "acceptance_checks": {"goal": True}}

    def series(self, requests=None):
        from Policy.demonstrations.progressive import recover_series

        return recover_series(
            None,
            None,
            None,
            None,
            None,
            None,
            self.requests if requests is None else requests,
            self.out,
            physics=self.physics,
        )

    def test_rejected_source_cannot_seed_panel(self):
        from unittest.mock import patch

        with patch(
            "Policy.demonstrations.progressive.recover_fixed",
            return_value={"passed": True, "screen": True},
        ) as fit:
            self.assertEqual(self.series()["status"], "blocked")
            self.assertEqual(fit.call_count, 1)

    def test_reject_missing_source_and_duplicate_panel(self):
        with self.assertRaises(ValueError):
            self.series(self.requests * 2)
        with self.assertRaises(ValueError):
            self.series(self.requests[::-1])
        self.physics["acceptance_checks"]["goal"] = False
        with self.assertRaises(ValueError):
            self.series()
        self.assertFalse(self.out.exists())

    def test_panel_retains_failures_and_only_transfers_from_easier_bands(self):
        from unittest.mock import patch

        from Video2Sim.simulation.boneseed import WEIGHTS_SHA256

        good = {
            "passed": True,
            "export": True,
            "motor_sha256": "synthetic",
            "weights": WEIGHTS_SHA256,
            "params": [0.07, 0.09],
            "audit": {
                "passed": True,
                "goal": True,
                "stable": True,
                "error": 0.0,
                "legs": {"stance_preserved": True},
                "veto": [],
            },
        }
        with patch(
            "Policy.demonstrations.progressive.recover_fixed",
            side_effect=[good, good, {"passed": False}, good],
        ) as fit:
            report = self.series()
            self.assertEqual([x["passed"] for x in report["completed"]], [True, False, True])
            self.assertEqual((report["requested"], report["accepted"]), (3, 2))
            self.assertIsNone(fit.call_args_list[2].kwargs["initial_params"])
            np.testing.assert_array_equal(
                fit.call_args_list[3].kwargs["initial_params"], good["params"]
            )

    def test_braking_only_for_motion_toward_target(self):
        from Policy.demonstrations.braking import AnkleBrake

        base = SimpleNamespace(
            kp=1, kd=1, effort=1, create_tracking=lambda *args: lambda *args: np.array([1.0])
        )
        model = SimpleNamespace(joint=lambda name: SimpleNamespace(qposadr=[1]))
        brake = AnkleBrake(base, model, "left", (1, 4, 6, 9), margin=0.3)
        clock = np.arange(11) / 50
        step = brake.create_tracking(
            np.zeros((11, 2)), clock, clock, 0, np.array([1]), np.array([0])
        )
        data = SimpleNamespace(qpos=np.zeros(2), qvel=np.array([6.0]))
        self.assertAlmostEqual(step(4, data, None)[0], 0.3)
        self.assertEqual(step(10, data, None)[0], 1.0)
        data.qvel[0] *= -1
        self.assertEqual(step(4, data, None)[0], 1.0)

    def test_clearance_keeps_robot_start_and_object_motion(self):
        from Policy.demonstrations.clearance import Approach
        from Policy.demonstrations.strategies import Pickup

        m, q, p = fixture()
        p["task"] = "carry"
        for event in p["events"]:
            event.update(start_frame=80, opening_frame=98, end_frame=110)
        paths = {s: (np.zeros((len(q), 3)), np.eye(3), np.zeros(len(q))) for s in ("left", "right")}
        reach = Pickup(Approach(0, 0.84, 0.55, 0.25, 0.25, 65), paths)
        request = Layout("easy", 0, 0.02, 0.01, 1.0)
        original = q.copy()
        tracker, cmd = reach.propose(
            m,
            SimpleNamespace(kp=1, kd=1, effort=1),
            q,
            p,
            request,
            q[0, 58:61],
            reach.distribution()[0],
        )
        np.testing.assert_array_equal(q, original)
        np.testing.assert_array_equal(cmd[0], q[0])
        np.testing.assert_array_equal(cmd[:, 58:], q[:, 58:])
        self.assertAlmostEqual(tracker.paths["left"][0][26, 2], 0.8, delta=0.08)
        self.assertTrue(np.all(paths["left"][0] == 0))
        self.assertGreater(np.abs(cmd - q).max(), 0.1)

    def test_palm_rejects_malformed_motor_history(self):
        m, q, _ = fixture()
        base = SimpleNamespace(kp=1, kd=1, effort=1)
        path = {"right": (np.zeros((len(q), 3)), np.eye(3), np.zeros(len(q)))}
        bad = (q, np.zeros((len(q), 41)), np.arange(41))
        with self.assertRaisesRegex(ValueError, "41-motor"):
            PalmResidual(base, m, path, feedforward=bad)

    def test_event_anchors_and_clocks_fail_closed(self):
        m, q, p = fixture()
        for fields in [
            {"point_local_m": [1.0, 2.0]},
            {"start_frame": -1},
            {"end_frame": 300},
            {"target_body": 0},
        ]:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                modified = dict(p, events=[dict(p["events"][0], **fields), p["events"][1]])
                prepare_layout(m, q, q, Layout("easy", 0, 0.01, 0.01, 1.0), modified)
