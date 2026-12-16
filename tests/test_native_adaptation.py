"""CPU checks for supervision and observation boundaries."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional Torch policy runtime")
import torch

from Policy.native.feedback import objective, observe


class AdaptationTests(unittest.TestCase):
    def test_observation_copy(self):
        torch.manual_seed(7)
        x = torch.zeros(3, 138)
        noisy = observe(x, torch.ones(3, 3))
        self.assertEqual(x.count_nonzero(), 0)
        self.assertTrue((noisy[:, 115:118] > 0.95).all())
        self.assertEqual(noisy[:, 118:].count_nonzero(), 0)
        self.assertEqual(noisy[:, 42:115].count_nonzero(), 0)

    def test_rewards(self):
        for task, axis in [("jug", 117), ("chair", 115), ("pedal", 129)]:
            with self.subTest(task=task):
                b = SimpleNamespace(
                    jug=task == "jug",
                    pedal=task == "pedal",
                    length=500,
                    lo=-torch.ones(41),
                    hi=torch.ones(41),
                    right_arm=torch.arange(7),
                    fingers=torch.arange(71, 83),
                )
                reference = torch.zeros(4, 138)
                reference[0, axis] = reference[1, axis] = 0.4
                measured = torch.zeros_like(reference)
                measured[0, axis] = measured[3, axis] = 0.4
                cmd = torch.zeros(4, 41)
                fault = torch.tensor([False, False, True, True])

                def score(b=b, measured=measured, reference=reference, cmd=cmd, fault=fault):
                    return objective(b, measured, reference, cmd, cmd, torch.full((4,), 250), fault)

                initial = score()
                self.assertGreater(initial[0], initial[1])
                self.assertGreater(initial[2], initial[3])
                measured[:, 7] = 1.1
                self.assertTrue((initial > score()).all())
                measured.requires_grad_()
                score().sum().backward()
                self.assertTrue(torch.isfinite(measured.grad).all())
