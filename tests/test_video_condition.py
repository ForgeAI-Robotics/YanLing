import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from Text2Video.interaction.video_condition import JOINTS, audit_prefix, registered_targets


class PrefixTest(unittest.TestCase):
    def test_upper_body_crop_ignores_hidden_and_border_points(self):
        from Text2Video.interaction.video_condition import registration_anchor, visibility_weights

        image = np.full((3, 17, 3), [100.0, 50.0, 0.95])
        image[:, 11:, 1] = 205
        image[:, 10, 0] = 0
        image[0, 5, 2] = 0.05
        weights = visibility_weights(image, 400, 200)
        self.assertFalse(weights[:, 5:].any())
        self.assertEqual(registration_anchor(weights), (1, [0, 1]))
        with self.assertRaisesRegex(ValueError, "pair"):
            registration_anchor(np.zeros_like(weights))

    def test_registration_visibility_and_completion_boundary(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rest = np.zeros((22, 3))
            rest[16] = [-0.2, 0, 1.5]
            rest[17] = [0.2, 0, 1.5]
            rest[1] = [-0.1, 0, 1]
            rest[2] = [0.1, 0, 1]
            poses = np.tile(rest[list(JOINTS)], (3, 1, 1))
            poses[1:, 4, 1] += 0.1
            rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
            weights = np.ones((3, len(JOINTS)))
            weights[1, 4] = 0
            path = root / "reference.npz"
            np.savez(
                path,
                joints=poses @ rotation.T * 1.2 + [3, 4, 2],
                weights=weights,
                time_s=[0, 0.25, 0.5],
                anchor=0,
            )
            targets, visibility = registered_targets(path, rest, np.arange(7) / 8)
            np.testing.assert_allclose(targets[[0, 2, 4]], poses, atol=1e-6)
            self.assertFalse(visibility[1:4, 4].any())
            self.assertTrue(visibility[4, 4])
            self.assertFalse(visibility[5:].any())
            with self.assertRaisesRegex(ValueError, "duration"):
                registered_targets(path, rest, np.array([0.0, 0.1]))
            final = np.zeros((len(targets), 22, 3))
            final[:, JOINTS] = targets
            final[5:] += 100
            motion = root / "motion.npz"
            np.savez(motion, human_joints=final, fps=8)
            self.assertEqual(audit_prefix(path, motion, rest)["mean_visible_joint_error_m"], 0)

    def test_interaction_route_passes_landmarks_to_animation_worker(self):
        import json
        from types import SimpleNamespace

        from Text2Video.routes.interaction import generate

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            video = root / "prefix.mp4"
            video.touch()
            calls = []

            def worker(command, **kwargs):
                calls.append(command)
                if "Text2Video.interaction.video_condition" in command:
                    evidence = Path(command[-2])
                    evidence.mkdir()
                    (evidence / "landmarks.npz").touch()
                    (evidence / "source.json").write_text('{"frames_at_30hz": 21}')
                else:
                    output = Path(command[command.index("--output") + 1])
                    output.mkdir()
                    (output / "interaction.json").write_text(
                        json.dumps({"stage": "planned", "accepted": False})
                    )
                return SimpleNamespace(returncode=0)

            with patch("Text2Video.routes.interaction.subprocess.run", side_effect=worker):
                _, metadata = generate(root, root / "models.json", True, video, gpu="2")
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0][-3], str(video))
            self.assertEqual(
                calls[1][calls[1].index("--video-condition") + 1],
                str(root / "video_condition/landmarks.npz"),
            )
            self.assertEqual(metadata["video_condition"]["frames_at_30hz"], 21)
