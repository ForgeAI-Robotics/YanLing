"""Guard nominal motion and prevent a recovery signal from moving the hands."""

import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional Torch policy runtime")
import torch

from Policy.native.recovery import check_recovery_horizon, recovery


class RecoveryTests(unittest.TestCase):
    def test_initial_state_precedes_first_command(self):
        check_recovery_horizon("jug", 543, 542)
        for args in (("jug", 542, 542), ("jug", 542, 541), ("chair", 543, 542)):
            with self.assertRaises(ValueError):
                check_recovery_horizon(*args)

    def test_miss_only_after_onset(self):
        goal = torch.zeros(4, 680)
        goal.view(4, 10, 68)[:, :, 60] = -1
        poses = torch.zeros(2, 68)
        poses[:, 60] = -1
        poses[1, 0] = 0.4
        options = torch.tensor([[1.0, 300, 120, 0.5, 0.5]])
        memory = torch.tensor([[450.0, 0], [280.0, 1], [361.0, 1], [450.0, 1]])
        result = recovery(goal, memory, poses, options).view(4, 10, 68)
        torch.testing.assert_close(result[:2].flatten(1), goal[:2], rtol=0, atol=0)
        self.assertAlmostEqual(result[2, 0, 0].item(), 0.1, places=5)
        self.assertAlmostEqual(result[2, 0, 29].item(), 0.125, places=5)
        self.assertAlmostEqual(result[3, 0, 0].item(), 0.2, places=5)
        self.assertEqual(result[3, 0, 29].item(), 0)
        self.assertEqual(result[..., 60].max().item(), -1)
        self.assertTrue(torch.isfinite(result).all())
