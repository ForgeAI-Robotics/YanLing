import json
import tempfile
import unittest
from pathlib import Path

from Policy.interaction.latency import HingeDelay, summarize

try:
    import torch
except ImportError:
    torch = None


class EvidenceTest(unittest.TestCase):
    def test_catalog_requires_unique_positive_hit(self):
        from Policy.interaction.trace import rank

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for title in ["throw_rubbish", "carry_bucket"]:
                (folder / (title + ".mp4")).touch()
            self.assertIsNone(rank(folder, "close a refrigerator")[1])
            self.assertEqual(rank(folder, "throw rubbish")[1], folder / "throw_rubbish.mp4")
            (folder / "rubbish_throw.mp4").touch()
            self.assertIsNone(rank(folder, "throw rubbish")[1])

    def test_replay_schedule(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "timing.jsonl"
            samples = [
                {
                    "stage": "paper_running",
                    "completed_frames": i + 1,
                    "nx_mono": 10 + i * 0.02,
                    "group_stamps": [10, 10, 9.94, 9.98, 10],
                    "bin_reason": "历史补值",
                }
                for i in range(2)
            ]

            def write():
                log.write_text("\n".join(map(json.dumps, samples)))

            write()
            report = summarize(log)
            self.assertEqual(report["hinge_ticks"], [[3, 1], [4, 2]])
            self.assertEqual(report["history_flags"], 2)
            samples[1]["completed_frames"] = 3
            write()
            with self.assertRaises(ValueError):
                summarize(log)
            samples[1]["completed_frames"] = 2
            samples[0]["group_stamps"][1] = 100
            write()
            with self.assertRaises(ValueError):
                summarize(log)

    def test_invalid_trace(self):
        for ages in [[], [[-1, 0]], [[3]], [[True, 0]], [[1.2, 0]]]:
            with self.assertRaises(ValueError):
                HingeDelay(ages)

    @unittest.skipUnless(torch is not None, "requires torch")
    def test_delay_only_affects_hinges(self):
        sensor = HingeDelay([[3, 1], [0, 1], [1, 0]])
        states = torch.arange(4 * 2 * 90).reshape(4, 2, 90)
        original = states.clone()
        out = torch.stack([sensor.apply(s) for s in states])
        self.assertTrue(torch.equal(states, original))
        expected = original.clone()
        expected[1, :, 79] = original[0, :, 79]
        expected[2, :, 78] = original[1, :, 78]
        self.assertTrue(torch.equal(out, expected))
