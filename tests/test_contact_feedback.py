import unittest

import numpy as np

from Video2Sim.retargeting.contact_feedback import adjust_commands, correct_sweep


class ContactFeedbackTests(unittest.TestCase):
    def test_local_limb_correction_preserves_other_commands(self):
        ticks = np.array([0.0, 0.5, 1.0])
        source = {"joints": np.zeros((3, 24, 3)), "orientation": np.tile([1, 0, 0, 0], (3, 1))}
        adjust_commands(
            source, ticks, [{"effector": "right_foot", "time_s": 0.5, "delta_world_m": [0, 0, 0.6]}]
        )
        self.assertEqual(np.flatnonzero(source["joints"][1, :, 2]).tolist(), [5, 8, 11])
        self.assertAlmostEqual(source["joints"][1, 8, 2], 0.16)
        self.assertFalse(source["joints"][[0, 2]].any())

    def test_incomplete_retry_cannot_win(self):
        def measure(i, _):
            row = {
                "object": "obj",
                "event": "contact",
                "effector": "left_foot",
                "kind": "press",
                "status": "no_descending_crossing",
                "time_s": 1.0,
                "peak_above_surface_m": -0.02,
                "target_world_m": [0, 0, 0.1],
                "point_world_m": [0, 0, 0.08],
            }
            return {}, {"events": [row], "infeasible_objects": [] if i else ["obj"]}

        _, report, commands = correct_sweep(
            measure, lambda c, i: (i, None, i == 2), (0, None), True, 0.2
        )
        self.assertEqual(report["selected_trial"], 2)
        self.assertEqual(commands[0]["effector"], "left_foot")


class JointPlacementTests(unittest.TestCase):
    def test_disjoint_footprint_fit_uses_one_translation_and_limb_corrections(self):
        from Video2Sim.scene.replay_placement import joint_contact_shift

        events = [
            {
                "object": "bin",
                "event": name,
                "footprint_axes": np.eye(2).tolist(),
                "footprint_half_m": [0.03, 0.03],
                "point_world_m": [x, 0.0, 0.0],
                "target_world_m": [0.0, 0.0, 0.0],
            }
            for name, x in (("foot", 0.17), ("hand", -0.09))
        ]
        shift, correction = joint_contact_shift(
            {"infeasible_objects": ["bin"], "events": events}, {"bin": [0.15, 0.0]}, 0.22
        )
        self.assertLessEqual(np.linalg.norm(np.array(shift["bin"]) + [0.15, 0.0]), 0.220001)
        for row in events:
            landed = np.array(row["point_world_m"][:2]) + correction[row["event"]]
            self.assertLessEqual(np.max(np.abs(landed - shift["bin"])), 0.030001)
