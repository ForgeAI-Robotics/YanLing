import unittest

import numpy as np

from Text2Video.interaction.grasp_quality import enclosure_metrics
from Video2Sim.retargeting.temporal import smooth_columns, smooth_robot


class GraspTemporalTests(unittest.TestCase):
    def test_wrench_fit_distinguishes_opposition_and_moment_arms(self):
        from Video2Sim.retargeting.wrench import load_support

        points = np.asarray([[.025, 0., 0.], [-.025, 0., 0.]])
        normals = points / .025
        loads = np.asarray([[0., 0., 1., 0., .01, 0.], [0., 0., 1., .01, 0., 0.]])
        support = load_support(points, normals, [.5, .5], loads, .025)
        self.assertAlmostEqual(support[0][0], 0.)
        self.assertGreaterEqual(support[0][1], 2.)
        self.assertGreater(support[1][0], .25)
        one_side = load_support(points[:1], normals[:1], [.5], loads, .025)
        self.assertGreater(one_side[0][0], .25)

    def test_o6_target_stays_closed_then_recovers_observed_opening(self):
        from Video2Sim.retargeting.grasp import closing_schedule

        source = np.linspace(.9, .1, 10)[:, None]
        times = np.arange(len(source)) / 30
        actual, stop = closing_schedule(source, [1.1], times, 1, 3, 7, np.array([[0., 1.2]]))
        self.assertEqual(stop, 7)
        np.testing.assert_allclose(actual[1:4], 1.1)
        np.testing.assert_array_equal(actual[:1], source[:1])
        np.testing.assert_array_equal(actual[7:], source[7:])
        self.assertTrue(np.all(np.diff(actual[3:8, 0]) < 0))
        source[5] += .3
        gentle, _ = closing_schedule(source, [1.1], times, 1, 3, 7, np.array([[0., 1.2]]),
                                     monotonic=True)
        self.assertTrue(np.all(np.diff(gentle[3:8, 0]) < 0))
        np.testing.assert_array_equal(gentle[7:], source[7:])

    def test_grasp_load_requires_opposing_contact(self):
        from Text2Video.interaction.grasp_load import minimum_normal_force

        points = np.array([[.025, 0, 0], [-.025, 0, 0]])
        normals = np.array([[1., 0, 0], [-1., 0, 0]])
        self.assertAlmostEqual(minimum_normal_force(points, normals, [0, 0, 1], [0, 0, 0], .5), 2.)
        self.assertIsNone(minimum_normal_force(points[:1], normals[:1], [0, 0, 1], [0, 0, 0], .5))
        self.assertIsNone(minimum_normal_force(points, normals, [0, 0, 1], [0, 0, 0], 0.))

    def test_anatomical_axes_flag_wrist_deviation_and_residual_twist(self):
        from Text2Video.interaction.biomechanics import anatomical_wrist_report

        rotations = np.deg2rad([[20., 5, 0], [0., 40, 0], [0., 0, 35]])
        report = anatomical_wrist_report(rotations, np.eye(3), [0, 1, 2])
        self.assertEqual(report["violation_frames"], [1, 2])
        self.assertAlmostEqual(report["maximum_deg"]["axial_residual"], 35.)

    def test_reach_audit_distinguishes_unreachable_goals_and_tracking_misses(self):
        from Text2Video.interaction.motion_constraints import arm_reach_metrics

        joints = np.zeros((4, 22, 3))
        joints[:, 9, 2] = .4
        joints[:, 19, 0] = .3
        joints[:, 21, :2] = [.3, .25]
        targets = np.array([[2., 0, 0], [.3, .25, 0], [.6, 0, 0], [.3, .20, 0]])
        result = arm_reach_metrics(joints, targets, [1, 2, 3])
        self.assertEqual(result["unreachable_frames"], [2])
        self.assertEqual(result["missed_target_frames"], [2, 3])
        self.assertAlmostEqual(result["peak_unreachable_distance_m"], .05)
        self.assertAlmostEqual(result["min_elbow_flexion_deg"], 90.)
        self.assertAlmostEqual(result["max_torso_inclination_deg"], 0.)

    def test_palm_wrap_requires_palm_and_opposing_fingers(self):
        from Text2Video.interaction.grasp_quality import palm_wrap_metrics

        palm = np.array([[.026, 0., z] for z in (-.01, 0., .01)])
        opposite = -palm
        gap = np.full(3, .001)
        band = (np.array([0., 0., 1.]), -.04, .04)
        self.assertTrue(palm_wrap_metrics([palm, opposite, opposite], [gap] * 3, band)["accepted"])
        self.assertFalse(palm_wrap_metrics([palm, palm, palm], [gap] * 3, band)["accepted"])
        self.assertFalse(palm_wrap_metrics([palm, opposite, opposite], [10 * gap, gap, gap], band)["accepted"])
        side = np.column_stack((np.zeros(3), palm[:, 0], palm[:, 2]))
        self.assertFalse(palm_wrap_metrics([palm, opposite, side], [gap] * 3, band)["accepted"])

    def test_cartesian_jerk_measures_rate_and_supports_autograd(self):
        import torch

        from Text2Video.interaction.motion_constraints import body_jerk_rms, trajectory_jerk

        fps = 30
        time = np.arange(30, dtype=float) / fps
        positions = np.zeros((len(time), 22, 3))
        positions[:, 0, 0] = time**2
        positions[:, 21, 2] = time**3
        metrics = body_jerk_rms(positions, fps)
        self.assertAlmostEqual(metrics["pelvis"], 0.)
        self.assertAlmostEqual(metrics["right_wrist"], 6.)
        tracked = torch.tensor(positions[:, 21], requires_grad=True)
        trajectory_jerk(tracked, 1 / fps).square().mean().backward()
        self.assertGreater(tracked.grad.abs().max().item(), 0.)

    def test_arm_recovery_preserves_carry_and_rejoins_body_motion(self):
        from Text2Video.interaction.motion_constraints import (
            arm_acceleration,
            restore_arm_after_release,
        )

        fps = 30
        times = np.arange(121) / fps
        original = np.zeros((len(times), 22, 3))
        original[:, 19, 0] = 0.03 * times
        solved = original.copy()
        solved[:, 19, 1] = 0.3
        solved[74, 19, 1] += 0.6
        solved[:, 8, 2] = 0.2
        motion = restore_arm_after_release(solved, original, [17, 19, 21], times, 2., 3.)
        np.testing.assert_allclose(motion[:61], solved[:61])
        np.testing.assert_allclose(motion[90:, [17, 19, 21]], original[90:, [17, 19, 21]])
        np.testing.assert_allclose(motion[:, 8], solved[:, 8])
        self.assertLess(arm_acceleration(motion, fps)["right_elbow"]["peak_rad_s2"], 5.)

    def test_collision_audit_uses_body_surface_and_nonadjacent_arm_faces(self):
        from scipy.spatial import ConvexHull

        from Text2Video.interaction.collision_audit import convex_contact, patch_hits

        box = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        depth, index = convex_contact(np.array([[0, .75, 0], [2, 2, 0]]), np.zeros(3),
                                      np.eye(3), ConvexHull(box).equations, box.min(0), box.max(0))
        self.assertAlmostEqual(depth, .25)
        self.assertEqual(index, 0)
        vertices = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0],
                             [0, .4, -1], [0, .4, 1], [0, -.5, .2]])
        self.assertGreater(patch_hits(vertices, [[0, 1, 2]], [[3, 4, 5]]), 0)
        vertices[3:, 0] += 3
        self.assertEqual(patch_hits(vertices, [[0, 1, 2]], [[3, 4, 5]]), 0)

    def test_arm_keeps_local_wrist_neutral_when_forearm_can_reach(self):
        from Text2Video.interaction.motion_constraints import arm_frames

        shoulder = np.zeros((1, 3))
        elbow = np.array([[0, .3, 0]])
        wrist = np.array([[.25, .3, 0]])
        rotation = np.eye(3)[None]
        _, forearm, actual = arm_frames(shoulder, wrist, rotation, elbow, rotation,
                                        np.array([.3, 0, 0]), np.array([.25, 0, 0]))
        np.testing.assert_allclose(forearm, rotation, atol=1e-7)
        np.testing.assert_allclose(actual, wrist, atol=1e-7)

    def test_wrist_audit_rejects_twist_during_release_and_vertical_bottle(self):
        from Text2Video.interaction.motion_constraints import (
            release_wrist_metrics,
            wrist_violations,
        )

        frames = np.zeros((16, 3))
        frames[7:, 0] = np.pi / 2
        metrics = release_wrist_metrics(frames, [1, 0, 0], np.repeat(np.eye(3)[None], 16, axis=0),
                                        [0, 0, 1], 4, 10, 30)
        self.assertIn("wrist_change_through_release_deg", wrist_violations(metrics))
        self.assertIn("max_local_wrist_twist_deg", wrist_violations(metrics))
        self.assertIn("max_held_bottle_tilt_from_horizontal_deg", wrist_violations(metrics))
        metrics["min_palm_inward_cosine"] = -.4
        self.assertIn("palm_facing_away_from_body", wrist_violations(metrics))

    def test_opening_templates_keep_long_fingers_synchronized(self):
        from Text2Video.interaction.parallel_grasp import parallel_finger_pose
        from Text2Video.interaction.release_motion import opening_templates

        grip = parallel_finger_pose(np.array([0., 0., 1.]), [.89] * 4).reshape(15, 3)
        rest = .12 * grip
        profiles = opening_templates(grip, rest, 17, 30)
        coupled = profiles[:, :, :12].reshape(len(profiles), 17, 4, 3, 3)
        np.testing.assert_array_equal(coupled, np.repeat(coupled[:, :, :1], 4, axis=2))
        np.testing.assert_allclose(profiles[:, 0], np.tile(grip, (len(profiles), 1, 1)))
        np.testing.assert_allclose(profiles[:, -1], np.tile(rest, (len(profiles), 1, 1)), atol=1e-7)

    def test_parallel_grasp_clearance_raise_preserves_release_xy(self):
        from Text2Video.interaction.planning import reachable_deposit_goal

        goal = np.array([0.0, 0.0, 0.75])
        shoulders = np.array([[0.3, 0.0, 1.3], [0.32, 0.0, 1.3]])
        offset = np.array([0.0, -0.1, 0.04])
        raised = reachable_deposit_goal(goal, offset, shoulders, 0.51)
        np.testing.assert_array_equal(raised[:2], goal[:2])
        self.assertGreater(raised[2], goal[2])
        self.assertLessEqual(np.linalg.norm(shoulders - raised - offset, axis=1).max(), 0.495001)

    def test_horizontal_drop_replans_hold_point_for_measured_release_offset(self):
        from unittest.mock import patch

        from Text2Video.interaction.planning import repaired_plan

        plan = {"targets": {"foot_target_offset_bin_m": [0., 0., 0.],
                            "arm_target_offset_world_m": [0., 0., 0.]}, "bin_yaw_rad": 0.}
        feedback = {"failures": [{"code": "paper_outside"}],
                    "release_clearance": {"settling_offset_world_m": [0., .016, 0.]}}
        with patch("Text2Video.interaction.planning.validate_plan"):
            adjusted, actions = repaired_plan(plan, feedback, None)
        self.assertEqual(adjusted["targets"]["settling_before_detachment_world_m"], [0., .016, 0.])
        self.assertEqual(adjusted["targets"]["arm_target_offset_world_m"], [0., 0., 0.])
        self.assertEqual(actions[0]["reason"], "align_fall_after_grip_settles")

    def test_parallel_template_keeps_one_axis_and_shared_four_finger_pose(self):
        from Text2Video.interaction.parallel_grasp import parallel_finger_pose

        axis = np.array([0.0, 0.0, 1.0])
        pose = parallel_finger_pose(axis, [0.89] * 4).reshape(5, 3, 3)
        np.testing.assert_array_equal(pose[:4], np.repeat(pose[:1], 4, axis=0))
        np.testing.assert_array_equal(pose[:4, :, :2], 0)
        self.assertFalse(np.array_equal(pose[0], pose[4]))
        flexion = [1.04, 1.04, .90, .96]
        graded = parallel_finger_pose(axis, [0.89] * 4, flexion).reshape(5, 3, 3)
        np.testing.assert_allclose(graded[:4, 0, 2], flexion)
        np.testing.assert_array_equal(graded[:4, :, :2], 0)

    def test_parallel_contact_patch_uses_palmar_skin_on_each_link(self):
        from Text2Video.interaction.parallel_grasp import palmar_patch

        chain = np.array([[0, 0, 0], [.01, 0, 0], [.02, 0, 0], [.03, 0, 0]])
        vertices = np.array([[.005, .002, 0], [.015, .002, 0], [.025, -.002, 0],
                             [.025, .002, 0], [.028, .002, 0]])
        weights = np.array([1, 1, 1, 0, 1])
        np.testing.assert_array_equal(palmar_patch(vertices, chain, weights, [0, 1, 0]), [0, 1, 4])

    def test_bottle_cap_pinches_fail_sidewall_grasp_in_rotated_asset_frame(self):
        from Text2Video.interaction.grasp_quality import body_contact_metrics, bottle_body_band

        # The modeled bottle's longitudinal axis is X. Near-zero cap contact
        # must fail even though the same signed gaps pass on the body.
        angles = np.arange(12) * (2 * np.pi / 12)
        vertices = np.array([[x, r * np.cos(a), r * np.sin(a)]
                             for x, r in [(-.08, .025), (-.04, .025), (.02, .025), (.08, .009)]
                             for a in angles])
        band = bottle_body_band(vertices)
        pads = [np.tile([0, 0.025, 0], (4, 1)) for _ in range(5)]
        signed = np.zeros((5, 4))
        self.assertTrue(body_contact_metrics(pads, signed, band)["accepted"])
        pads[0][:] = [0.08, 0.009, 0]
        self.assertFalse(body_contact_metrics(pads, signed, band)["accepted"])
        for pad in pads[1:]:
            pad[:] = [0.08, 0.009, 0]
        self.assertEqual(body_contact_metrics(pads, signed, band)["long_fingers_on_sidewall"], 0)

    def test_o6_flexion_prior_reads_mechanical_couplings_in_pose_order(self):
        import tempfile
        from pathlib import Path

        from Text2Video.interaction.grasp_quality import o6_flexion_coupling

        joints = []
        for finger, ratio in zip(("middle", "index", "ring", "pinky"), (0.2, 0.1, 0.4, 0.3)):
            prefix = f"right_o6_{finger}"
            joints.append(f'<joint joint1="{prefix}_dip" joint2="{prefix}_mcp_pitch" '
                          f'polycoef="0 {ratio} 0 0 0"/>')
        with tempfile.TemporaryDirectory() as directory:
            robot = Path(directory) / "robot.xml"
            robot.write_text("<mujoco><equality>" + "".join(joints) + "</equality></mujoco>")
            self.assertEqual(o6_flexion_coupling(robot), [0.1, 0.2, 0.3, 0.4])

    def test_deposit_orientation_depends_on_geometry_and_corridor(self):
        from Text2Video.interaction.planning import held_object_targets, insertion_geometry

        # The elongated mesh's main axis is X in local asset coordinates.
        elongated = np.array([[x, y, z] for x in (-0.1, 0.1) for y in (-0.01, 0.01)
                              for z in (-0.02, 0.02)])
        compact = np.array([[x, y, z] for x in (-0.01, 0.01) for y in (-0.01, 0.01)
                            for z in (-0.01, 0.01)])
        plan = {"targets": {"release_corridor_radius_m": 0.03}, "windows": {"hand_in": [1, 2]}}
        times = np.arange(0, 4, 0.1)
        for shape in (elongated, compact):
            centers, rotation = held_object_targets(
                plan, times, np.eye(3), shape, np.zeros(3), np.array([1, 0, 0])
            )
            np.testing.assert_array_equal(centers[times >= 2], np.tile([1, 0, 0], (20, 1)))
            axis, _ = insertion_geometry(shape)
            if axis is None:
                np.testing.assert_array_equal(rotation, np.eye(3))
            else:
                self.assertAlmostEqual(abs((rotation @ axis)[2]), 1.0)
        plan["targets"]["release_corridor_radius_m"] = 0.2
        _, rotation = held_object_targets(plan, times, np.eye(3), elongated, np.zeros(3), np.ones(3))
        np.testing.assert_array_equal(rotation, np.eye(3))

    def test_deposit_audit_detects_wrist_spin_and_moving_release(self):
        from scipy.spatial.transform import Rotation

        from Text2Video.interaction.planning import deposit_metrics

        times = np.arange(6) * 0.1
        rotation = Rotation.from_euler("x", [0, 0, 15, 30, 45, 45], degrees=True).as_matrix()
        centers = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0], [0.03, 0, 0],
                            [0.06, 0, 0], [3, 0, 0]])
        report = deposit_metrics(centers, rotation, times, 3, 4)
        self.assertAlmostEqual(report["max_held_rotation_deg"], 45)
        self.assertAlmostEqual(report["max_held_angular_speed_deg_s"], 150)
        self.assertAlmostEqual(report["max_speed_during_opening_m_s"], 0.3)

    def test_near_object_open_fingers_are_not_accepted(self):
        straight = np.tile(
            np.array([[0, 0, 0], [0.02, 0, 0], [0.04, 0, 0], [0.06, 0, 0]]), (5, 1, 1)
        )
        self.assertFalse(enclosure_metrics(straight, np.zeros(5), 0)["accepted"])

    def test_wrapped_fingers_need_thumb_and_multiple_contacts(self):
        bent = np.tile(
            np.array([[0, 0, 0], [0.02, 0, 0], [0.02, 0.02, 0], [0, 0.02, 0]]), (5, 1, 1)
        )
        self.assertTrue(enclosure_metrics(bent, np.zeros(5), 0.001)["accepted"])
        self.assertFalse(enclosure_metrics(bent, np.array([0.02, 0, 0, 0, 0]), 0)["accepted"])
        self.assertFalse(enclosure_metrics(bent, np.zeros(5), 0.01)["accepted"])

    def test_temporal_filter_suppresses_spikes_without_flattening_motion(self):
        t = np.arange(100) / 30
        clean = np.column_stack((0.4 * np.sin(t), 0.2 * t))
        noisy = clean.copy()
        noisy[50, 0] += 0.4
        fixed = smooth_columns(noisy, t)
        self.assertLess(
            abs(np.diff(fixed, n=2, axis=0)).max(), 0.1 * abs(np.diff(noisy, n=2, axis=0)).max()
        )
        self.assertLess(np.mean((fixed - clean) ** 2), np.mean((noisy - clean) ** 2))
        np.testing.assert_allclose(fixed[:, 1], clean[:, 1], atol=1e-10)

    def test_failed_animated_grasp_is_routed_back_to_grasp_not_foot_repair(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from Text2Video.interaction.workflow import animate_task

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            record = {"accepted": False, "attempts": []}
            with (
                patch("Text2Video.interaction.workflow.worker"),
                patch(
                    "Text2Video.interaction.workflow.check",
                    return_value={"accepted": False, "failures": [{"code": "grasp_not_enclosed"}]},
                ),
                patch("Text2Video.interaction.workflow.repaired_plan") as foot_repair,
            ):
                result = animate_task(output, output, output, {}, None, 4, record)
                self.assertEqual(result["stage"], "grasp_rejected")
                self.assertEqual(len(result["attempts"]), 1)
                foot_repair.assert_not_called()

    def test_native_floor_is_not_the_umr_foot_joint_height(self):
        import mujoco

        from Video2Sim.scene.build import native_ground_height

        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><geom type="plane" size="1 1 .1" pos="0 0 0"/></worldbody></mujoco>'
        )
        height, source = native_ground_height(model, 0.022)
        self.assertEqual(height, 0.0)
        self.assertEqual(source, "explicit_source_ground_plane")

    def test_scene_fix_does_not_invalidate_body_or_human_inference(self):
        from Video2Sim.artifacts import stage_inputs

        before = {
            "code": {"Video2Sim/scene/build.py": "old", "Video2Sim/retargeting/body.py": "same"},
            "robot": "unchanged",
        }
        after = {**before, "code": {**before["code"], "Video2Sim/scene/build.py": "fixed"}}
        self.assertEqual(
            stage_inputs("04_body_retarget", before), stage_inputs("04_body_retarget", after)
        )
        self.assertNotEqual(
            stage_inputs("06_scene_and_contacts", before),
            stage_inputs("06_scene_and_contacts", after),
        )

    def test_filter_preserves_objects_quaternion_and_hand_coupling(self):
        import mujoco

        model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
        <body name="robot"><freejoint/><geom type="sphere" size=".1"/>
          <body><joint name="left_o6_mcp"/><geom type="sphere" size=".02"/>
            <body><joint name="left_o6_dip"/><geom type="sphere" size=".01"/></body>
          </body>
        </body>
        <body name="object_payload"><freejoint/><geom type="sphere" size=".02"/></body>
        </worldbody><equality><joint joint1="left_o6_dip" joint2="left_o6_mcp" polycoef="0 .5 0 0 0"/></equality></mujoco>""")
        q = np.tile(model.qpos0, (40, 1))
        q[:, 7] = np.sin(np.arange(40) / 10)
        q[20, 7] += 0.2
        q[:, 8] = 0.5 * q[:, 7]
        q[:, 9] = np.arange(40) * 0.01
        q[1::2, 3:7] *= -1
        result = smooth_robot(model, q, np.arange(40) / 30, 9)
        np.testing.assert_array_equal(result[:, 9:], q[:, 9:])
        np.testing.assert_allclose(result[:, 8], result[:, 7] * 0.5)
        np.testing.assert_allclose(np.linalg.norm(result[:, 3:7], axis=-1), 1.0)
        self.assertLess(np.abs(np.diff(result[:, 3:7], axis=0)).max(), 1e-10)

    def test_level_carry_turn_is_separate_from_object_tilt(self):
        from scipy.spatial.transform import Rotation

        from Text2Video.interaction.planning import deposit_metrics

        times = np.linspace(0., 2., 61)
        orientation = Rotation.from_euler("z", np.linspace(0, 40, len(times)), degrees=True).as_matrix()
        metrics = deposit_metrics(np.zeros((len(times), 3)), orientation, times, 48, 55, allow_level_yaw=True)
        self.assertAlmostEqual(metrics["max_held_rotation_deg"], 0., delta=1e-5)
        self.assertGreater(metrics["max_held_yaw_change_deg"], 35.)
        self.assertLess(metrics["max_held_angular_speed_deg_s"], 21.)

if __name__ == "__main__":
    unittest.main()
