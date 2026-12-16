import unittest
from pathlib import Path

import numpy as np

from Video2Sim.retargeting import human_prior as prior


class HumanPriorTest(unittest.TestCase):
    def test_timing(self):
        target = np.eye(3)[:, None, :]
        self.assertEqual(prior.metrics(target, target, 30)["velocity_rms"], 0)
        self.assertGreater(prior.metrics(target[::-1], target, 30)["velocity_rms"], 0)
        with self.assertRaises(ValueError):
            prior.directions(np.zeros((3, 22, 3)))

    def test_g1_limits_and_rollback(self):
        import mujoco

        path = (
            Path(__file__).resolve().parents[1] / "checkpoints/video-to-sim/assets/g1_o6/robot.xml"
        )
        if not path.is_file():
            self.skipTest("G1/O6 asset unavailable")
        model = mujoco.MjModel.from_xml_path(str(path))
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        points = np.zeros((5, 22, 3))
        for index, name in prior.LANDMARKS.items():
            points[:, index] = data.xpos[model.body(name).id]
        initial = np.tile(data.qpos, (5, 1))
        unchanged, report = prior.refine(model, initial, points, 30)
        self.assertFalse(report["applied"])
        np.testing.assert_array_equal(unchanged, initial)
        points[:, 18, 1] += 0.05
        result, report = prior.refine(model, initial, points, 30)
        self.assertTrue(report["applied"])
        rejected, decision = prior.refine(model, initial, points, 30, replay=lambda q: initial)
        self.assertFalse(decision["applied"])
        self.assertFalse(decision["trials"][0]["motor"]["passed"])
        np.testing.assert_array_equal(rejected, initial)
        accepted, decision = prior.refine(model, initial, points, 30, replay=lambda q: q)
        self.assertTrue(decision["applied"])
        np.testing.assert_allclose(accepted, result)
        self.assertTrue(prior.compare_replays(model, points, 30, initial, result)["passed"])
        self.assertFalse(prior.compare_replays(model, points, 30, result, initial)["passed"])
        self.assertFalse(prior.compare_replays(model, points, 30, initial, result[:-1])["passed"])
        self.assertLess(report["after"]["mean_deg"], report["before"]["mean_deg"])
        self.assertLessEqual(report["trials"][-1]["anchor_mm"], 2)
        np.testing.assert_array_equal(result[:, :7], initial[:, :7])
        for j in range(model.njnt):
            if "_o6_" in model.joint(j).name:
                np.testing.assert_array_equal(
                    result[:, model.jnt_qposadr[j]], initial[:, model.jnt_qposadr[j]]
                )
