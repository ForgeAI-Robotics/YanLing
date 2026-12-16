"""Small, deterministic checks for paired motor demonstrations."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from Policy.demonstrations.reference import withdraw
from Policy.demonstrations.rollout import limited_tracker
from Policy.native.calibration import LAYOUTS
from yanling.video2policy import check_video


class DemonstrationTests(unittest.TestCase):
    def test_withdraw_cannot_leak_into_decision_preview(self):
        motion = np.arange(500 * 66, dtype=float).reshape(500, 66) / 1000
        idx = np.arange(7, 48)
        result = withdraw(motion, idx, 145, (70, 0.25))
        np.testing.assert_array_equal(result[:155], motion[:155])
        np.testing.assert_allclose(result[-1, idx], motion[-1, idx])
        self.assertGreater(abs(result[180, idx] - motion[180, idx]).max(), 0.03)
        with self.assertRaises(ValueError):
            withdraw(motion, idx, 499, (70, 0.25))

    def test_inner_and_outer_limiter_have_distinct_history(self):
        # Saturate the output, then reverse the network prediction.
        ctrl = SimpleNamespace(
            tracker=lambda i, *_: np.array([1.0 if i < 2 else -1.0]),
            policy=SimpleNamespace(kp=np.ones(1), kd=np.zeros(1)),
            q=[0],
            v=[0],
            effort=np.ones(1),
        )
        d = SimpleNamespace(qpos=np.zeros(1), qvel=np.zeros(1))
        step = limited_tracker(ctrl, 0.1, 0.2)
        self.assertAlmostEqual(step(0, d, None)[0], 0.1)
        self.assertAlmostEqual(step(1, d, None)[0], 0.1)
        self.assertAlmostEqual(step(2, d, None)[0], 0.1)

    def test_repaired_footage_takes_precedence(self):
        import hashlib

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            video = folder / "wrong.mp4"
            video.write_bytes(b"truncated")
            meta = folder / "result.json"
            meta.write_text(
                json.dumps(
                    {
                        "source": {
                            "source_sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
                            "pose_video_sha256": "0" * 64,
                        }
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "does not match"):
                check_video(video, meta)

    def test_nearest_seed_fallback_is_bounded_and_deduplicated(self):
        from Policy.demonstrations.pipeline import candidates

        entries = {str(i): {"params": [float(i)] * 8, "retreat": [70, 0.2]} for i in range(13)}
        entries["0"] = entries["1"]
        fits = list(candidates({"layouts": entries}, 1))
        self.assertEqual(fits[0][0], "1")
        self.assertEqual(len(fits), 4)
        self.assertNotIn("0", [k for k, _ in fits])

    def test_profile_is_a_parameter_seed_only(self):
        cfg = json.loads(
            (Path(__file__).resolve().parents[1] / "config/chair-calibration.json").read_text()
        )
        self.assertEqual(set(map(int, cfg["layouts"])), set(range(len(LAYOUTS))))
        for seed in cfg["layouts"].values():
            self.assertEqual(set(seed), {"params", "retreat"})
            self.assertEqual(len(seed["params"]), 8)
            self.assertTrue(np.isfinite(seed["params"]).all())
