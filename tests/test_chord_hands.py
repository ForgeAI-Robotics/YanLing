import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from Video2Sim.perception.chord_runtime import _short_track_ids, resolve_inputs
from Video2Sim.perception.hands import observe


class ChordHandsTest(unittest.TestCase):
    def make_run(self, folder):
        clip = folder / "demo.mp4"
        clip.write_bytes(b"same original video")
        run = folder / "reconstruction"
        world = run / "logs" / "demo"
        smooth = world / "smooth_fit"
        smooth.mkdir(parents=True)
        (run / clip.name).write_bytes(clip.read_bytes())
        for name in ("pose", "intrinsics"):
            (run / name).mkdir()
            np.savez(run / name / "demo.npz", inds=np.arange(5))

        def track(index, visible):
            return {"index": index, "vis_mask": visible}

        (world / "track_info.json").write_text(
            json.dumps(
                {
                    "meta": {"data_interval": [0, 5], "seq_interval": [1, 4]},
                    "tracks": {
                        "far": track(0, [False, True, True, True, False]),
                        "person": track(1, [False, True, True, True, False]),
                        "left": track(2, [False, True, False, True, False]),
                    },
                }
            )
        )
        hand_pose = np.zeros((3, 3, 15, 3))
        hand_pose[:, :, 0, 1] = np.array([0.9, 0.2, 0.4])[:, None]
        np.savez(
            smooth / "demo_000300_world_results.npz",
            pose_body=hand_pose,
            betas=np.zeros((3, 10)),
            is_right=np.array([[1, 1, 1], [1, 1, 1], [0, 0, 0]]),
            trans=np.broadcast_to(
                np.array([[1.5, 0, 1], [0.1, 0, 1], [0.1, 0, 1]])[:, None], (3, 3, 3)
            ),
            cam_R=np.broadcast_to(np.eye(3), (3, 3, 3, 3)),
            cam_t=np.zeros((3, 3, 3)),
            intrins=np.array([100.0, 100.0, 200.0, 150.0]),
        )
        return clip, run

    def test_chord_uses_matching_person_and_preserves_observation_mask(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            clip, run = self.make_run(folder)
            paths, runtime, fingerprint = resolve_inputs(
                {"result_directory": str(run)}, folder, clip
            )
            self.assertIsNone(runtime)
            self.assertIn("world", fingerprint)
            mano = folder / "MANO_RIGHT.pkl"
            mano.touch()
            keypoints = np.zeros((5, 17, 3))
            keypoints[:, 10] = [210, 150, 1]
            keypoints[:, 9] = [190, 150, 1]
            output = folder / "out"
            with patch("Video2Sim.perception.hands._wrists", return_value=np.zeros((3, 3))):
                pose, visible, _ = observe(paths, keypoints, mano, output)
            np.testing.assert_array_equal(visible[:, 0], [False, True, False, True, False])
            np.testing.assert_array_equal(visible[:, 1], [False, True, True, True, False])
            np.testing.assert_allclose(pose[1:4, 1, 1], 0.2)
            np.testing.assert_allclose(pose[1:4, 0, 1], -0.4)
            report = json.loads((output / "provenance.json").read_text())
            self.assertEqual(report["tracks_left_right"], ["left", "person"])

    def test_precomputed_chord_must_match_video_bytes(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            clip, run = self.make_run(folder)
            clip.write_bytes(b"another video")
            with self.assertRaisesRegex(ValueError, "identical source video"):
                resolve_inputs({"result_directory": str(run)}, folder, clip)

    def test_short_track_selection_requires_temporal_evidence(self):
        with TemporaryDirectory() as name:
            tracking = Path(name)
            for track, count in (("000", 1), ("001", 2)):
                folder = tracking / track
                folder.mkdir()
                for i in range(count):
                    (folder / f"{i:06d}_keypoints.json").touch()
            self.assertEqual(_short_track_ids(tracking), ["001"])

    def test_no_usable_tracks_remain_unobserved(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            _, run = self.make_run(folder)
            tracks = run / "logs/demo/track_info.json"
            tracks.write_text(
                json.dumps(
                    {"meta": {"data_interval": [0, 5], "seq_interval": [0, 0]}, "tracks": {}}
                )
            )
            files = {
                "tracks": tracks,
                "vipe_pose": run / "pose/demo.npz",
                "vipe_intrinsics": run / "intrinsics/demo.npz",
            }
            mano = folder / "MANO_RIGHT.pkl"
            mano.touch()
            _, visible, _ = observe(files, np.zeros((5, 17, 3)), mano, folder / "out")
            self.assertFalse(visible.any())
