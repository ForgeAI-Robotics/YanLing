import unittest

import numpy as np

from Video2Sim.evaluation.visibility import summarize

try:
    import torch
except ImportError:
    torch = None


class CoverageTest(unittest.TestCase):
    def test_distinct_pairs(self):
        scores = np.ones((3, 12))
        scores[1, 5] = 0
        scores[2, 10] = 0
        self.assertEqual(
            summarize(scores), {"frames": 3, "both_wrists": 2, "both_ankles": 2, "all_twelve": 1}
        )


@unittest.skipIf(torch is None, "Needs Torch")
class ControlTest(unittest.TestCase):
    def test_no_advantage_leak_across_reset(self):
        from Policy.native.ppo import advantages

        r = torch.tensor([[1.0], [2.0], [3.0]])
        done = torch.tensor([[False], [True], [False]])
        a = advantages(r, done, torch.zeros_like(r), torch.tensor([4.0]), 1.0, 1.0)
        torch.testing.assert_close(a, torch.tensor([[3.0], [2.0], [7.0]]))

    def test_only_object_stream_is_delayed(self):
        from Policy.native.sensor import ObjectStream

        for mode in ObjectStream.modes:
            s = ObjectStream(mode)
            for i in range(127):
                x = torch.full((1, 138), float(i))
                s.apply(x, i)
                want = (
                    max(0, i - 10)
                    if mode == "delay"
                    else 74
                    if mode == "hold" and 75 <= i < 125
                    else i
                )
                self.assertEqual(float(x[0, 114]), i)
                self.assertEqual(float(x[0, 129]), want)
                self.assertAlmostEqual(
                    float(x[0, 115]), want + (0.03 if mode == "bias" else 0), places=4
                )
