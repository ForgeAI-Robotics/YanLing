import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from Video2Sim.simulation.constraints import rollout, tracking_model
from Video2Sim.simulation.validation import validate_reference

SCENE = """<mujoco><option timestep="0.001"/><worldbody>
<geom type="plane" size="2 2 .1"/>
<body name="pelvis" pos="0 0 2"><freejoint/><geom type="sphere" size=".05" mass="1"/>
<body name="finger"><joint name="finger_joint"/><geom type="capsule" size=".01 .03"/></body></body>
<body name="object_ball" pos=".5 0 1"><freejoint name="ball_free"/><geom type="sphere" size=".02" mass=".01"/></body>
</worldbody></mujoco>"""


class PhysicalReplayTests(unittest.TestCase):
    def test_quaternion_sign_change_does_not_change_physical_replay(self):
        import mujoco

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            scene = p / "scene.xml"
            scene.write_text(SCENE)
            model = mujoco.MjModel.from_xml_path(str(scene))
            q = np.tile(model.qpos0, (4, 1))
            times = np.arange(len(q)) / 30
            _, baseline = rollout(scene, q, times, [], p / "baseline", substeps=4)
            q[1::2, 3:7] *= -1
            _, alternate = rollout(scene, q, times, [], p / "alternate", substeps=4)
            np.testing.assert_allclose(abs(alternate), abs(baseline), atol=1e-10)
            q[1, 3:7] = 0.
            with self.assertRaisesRegex(ValueError, "unit quaternions"):
                rollout(scene, q, times, [], p / "invalid", substeps=4)

    def test_solver_reset_is_rejected_even_for_finite_state(self):
        import mujoco

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            scene = p / "scene.xml"
            scene.write_text(SCENE)
            model = mujoco.MjModel.from_xml_path(str(scene))
            q = np.tile(model.qpos0, (3, 1))
            with (
                patch("mujoco.mj_step", side_effect=lambda m, d: mujoco.mj_resetData(m, d)),
                self.assertRaisesRegex(FloatingPointError, "clock unexpectedly reset"),
            ):
                rollout(scene, q, np.arange(3) / 30, [], p / "reset", substeps=2)

    def test_o6_motor_probe_is_bounded_and_preserves_follower_coupling(self):
        from Video2Sim.simulation.o6 import O6_MOTORS

        names = ["right_o6_" + motor for motor in O6_MOTORS]
        fingers = "".join(
            f'<body name="{name}" pos="{i * .08} 0 0"><joint name="{name}"/>'
            '<geom type="capsule" size=".01 .03"/></body>'
            for i, name in enumerate(names)
        )
        motors = "".join(f'<motor name="{name}" joint="{name}" gear="2"/>' for name in names)
        xml = SCENE.replace(
            '<body name="finger"><joint name="finger_joint"/><geom type="capsule" size=".01 .03"/></body>',
            fingers + '<body pos="0 .08 0"><joint name="o6_follower"/>'
            '<geom type="capsule" size=".01 .03"/></body>',
        ).replace(
            "</mujoco>",
            f'<actuator>{motors}</actuator><equality><joint name="follower_coupling" '
            f'joint1="o6_follower" joint2="{names[0]}" polycoef="0 .5 0 0 0"/>'
            '</equality></mujoco>',
        )
        profile = {"sides": ["right"], "kp": 20., "kd": .08, "effort_limit_nm": .01}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            scene = p / "scene.xml"
            scene.write_text(xml)
            model, targets = tracking_model(scene, p / "tracking.xml", motor_control=profile)
            self.assertEqual(targets, [])
            self.assertGreaterEqual(model.equality("follower_coupling").id, 0)
            q = np.tile(model.qpos0, (6, 1))
            q[1:, [model.joint(name).qposadr[0] for name in names]] = .8
            report, states = rollout(scene, q, np.arange(6) / 100., [], p / "replay", motor_control=profile)
            control = report["o6_motor_control"]
            self.assertGreater(control["saturated_command_fraction"], 0)
            np.testing.assert_allclose(list(control["peak_commanded_joint_effort_nm"].values()), .01)
            ball = model.joint("ball_free").qposadr[0]
            self.assertLess(states[-1, ball + 2], q[-1, ball + 2])

            times = np.arange(21) / 100.
            q = np.tile(model.qpos0, (len(times), 1))
            motors_q = [model.joint(name).qposadr[0] for name in names]
            q[:6, motors_q] = .8
            event = {"effector": "right_hand", "target_body": model.body("object_ball").id,
                     "start_frame": 0, "opening_frame": 5, "end_frame": 12}
            weak = {**profile, "kp": .005, "kd": .001}
            release = {**weak, "release_pd": {"kp": .1, "kd": .002}}
            _, before = rollout(scene, q, times, [event], p / "soft", motor_control=weak)
            report, after = rollout(scene, q, times, [event], p / "release", motor_control=release)
            np.testing.assert_array_equal(after[:6], before[:6])
            self.assertLess(np.linalg.norm(after[12, motors_q]), np.linalg.norm(before[12, motors_q]))
            self.assertEqual(report["active_object_state_writes"], 0)
            self.assertEqual(report["release_tracking"][0]["detachment_frame"], 12)

    def test_free_object_falls_without_reference_writes(self):
        import mujoco

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            scene = p / "scene.xml"
            scene.write_text(SCENE)
            model = mujoco.MjModel.from_xml_path(str(scene))
            q = np.tile(model.qpos0, (11, 1))
            times = np.linspace(0, 0.2, 11)
            report, states = rollout(scene, q, times, [], p / "physical", substeps=20)
            ball = model.joint("ball_free").qposadr[0]
            self.assertLess(states[-1, ball + 2], q[-1, ball + 2] - 0.1)
            self.assertEqual(report["active_object_state_writes"], 0)
            self.assertEqual(report["object_welds_added"], 0)

    def test_cached_search_does_not_carry_targets_between_replays(self):
        import mujoco

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            scene = p / "scene.xml"
            scene.write_text(SCENE)
            model = mujoco.MjModel.from_xml_path(str(scene))
            q = np.tile(model.qpos0, (6, 1))
            times = np.arange(len(q)) / 30
            changed = q.copy()
            changed[:, model.joint("finger_joint").qposadr[0]] = 0.2
            cache = {}
            with patch("Video2Sim.simulation.constraints.tracking_model", wraps=tracking_model) as compile_scene:
                rollout(scene, changed, times, [], p / "a", _tracking_cache=cache)
                _, actual = rollout(scene, q, times, [], p / "b", _tracking_cache=cache)
                self.assertEqual(compile_scene.call_count, 1)
            _, expected = rollout(scene, q, times, [], p / "original")
            np.testing.assert_array_equal(actual, expected)

    def test_only_robot_joints_are_tracked(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            scene = p / "scene.xml"
            scene.write_text(SCENE)
            model, targets = tracking_model(scene, p / "tracking.xml")
            self.assertEqual([name for name, _ in targets], ["finger_joint"])
            self.assertEqual(model.neq, 2)

    def test_rollout_records_asset_friction_and_hand_target_error(self):
        import mujoco

        xml = SCENE.replace('name="finger"', 'name="right_o6_distal"').replace(
            'name="finger_joint"', 'name="right_o6_joint"'
        ).replace(
            'type="capsule" size=".01 .03"', 'type="capsule" size=".01 .03" friction=".5 .005 .0001"'
        ).replace('pos=".5 0 1"', 'pos=".026 0 2"').replace(
            'size=".02" mass=".01"', 'size=".02" mass=".01" friction=".85 .005 .0001"'
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            scene = p / "scene.xml"
            scene.write_text(xml)
            model = mujoco.MjModel.from_xml_path(str(scene))
            q = np.tile(model.qpos0, (11, 1))
            q[:, 7] = np.linspace(0, 0.1, len(q))
            report, _ = rollout(scene, q, np.linspace(0, 0.06, 11), [], p / "physical")
            contact = report["hand_object_friction"]["object_ball / right_o6_distal"]
            self.assertGreater(contact["frictional_contacts"], 0)
            self.assertAlmostEqual(contact["max_sliding_coefficient"], 0.85)
            self.assertIn("right_o6_joint", report["hand_joint_tracking"]["max_error_by_joint_rad"])


class AcceptanceTests(unittest.TestCase):
    def test_containment_and_actual_release_outweigh_reference_discrepancies(self):
        from Video2Sim.simulation.constraints import task_acceptance

        report = {
            "tracking_passed": True, "reference_motion_quality_passed": True,
            "holding_continuity_passed": True, "holding_passed": False, "goal_passed": True,
            "mechanism_passed": True, "carry_palm_orientation_passed": False,
            "release_alignment": [{
                "measured_detachment_frame": 131,
                "measured": {"passed": False, "mechanism_at_detachment": {"lid": {"passed": True}}},
            }],
        }
        self.assertTrue(all(task_acceptance(report).values()))
        for key in ("tracking_passed", "holding_continuity_passed", "goal_passed"):
            self.assertFalse(task_acceptance({**report, key: False})[key])
        report["release_alignment"][0]["measured_detachment_frame"] = None
        self.assertFalse(task_acceptance(report)["measured_release_passed"])

    def test_short_contact_gap_is_allowed_but_sustained_loss_is_rejected(self):
        from Video2Sim.simulation.constraints import hold_continuity

        times = np.arange(60) / 30
        short = [{"frame": i, "contact": i not in (1, 2)} for i in range(1, len(times))]
        sustained = [{"frame": i, "contact": not 6 <= i <= 9} for i in range(1, len(times))]
        self.assertTrue(hold_continuity(short, times)["passed"])
        self.assertGreater(hold_continuity(sustained, times)["contact_fraction"], .9)
        self.assertFalse(hold_continuity(sustained, times)["passed"])


class ResponsibilityTests(unittest.TestCase):
    def test_failed_physics_preserves_reference_exactly(self):
        reference = np.arange(12, dtype=float).reshape(3, 4)
        times = np.arange(3, dtype=float)
        failed = {"passed": False}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "Video2Sim.simulation.validation.rollout", return_value=(failed, reference + 0.1)
            ) as simulate,
        ):
            report, _states, output = validate_reference(
                "scene.xml", reference, times, [], Path(tmp)
            )
            self.assertEqual(simulate.call_count, 1)
            np.testing.assert_array_equal(output, reference)
            np.testing.assert_array_equal(np.load(Path(tmp) / "reference.npz")["qpos"], reference)
            self.assertFalse(report["reference_mutated"])
            self.assertFalse(report["hand_pose_synthesis_allowed"])
            self.assertFalse(report["passed"])

    def test_body_contact_refinement_preserves_finger_sequence(self):
        import mujoco

        from Video2Sim.retargeting.contacts import refine

        model = mujoco.MjModel.from_xml_string(
            SCENE.replace("finger_joint", "right_o6_index_mcp_pitch")
        )
        q = np.tile(model.qpos0, (7, 1))
        address = model.joint("right_o6_index_mcp_pitch").qposadr[0]
        q[:, address] = [0.0, 0.1, 0.3, 0.15, 0.05, 0.2, 0.0]
        refined, _ = refine(model, q, np.arange(7) / 30.0, [], 8, iterations=1)
        np.testing.assert_array_equal(refined[:, address], q[:, address])


if __name__ == "__main__":
    unittest.main()
