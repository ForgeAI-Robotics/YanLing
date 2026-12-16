import json
import shutil
import subprocess
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from Text2Video.__main__ import execute
from Text2Video.artifacts import index_run, pipeline_run, task_id, task_run, task_workspace
from Text2Video.routes.search import candidates_from_response, commons_media, response_from_codex
from Text2Video.routes.veo import generate
from Text2Video.settings import DEFAULT_REGISTRY


class InteractionIntentTests(unittest.TestCase):
    def test_explicit_bottle_intent_survives_grounding(self):
        from Text2Video.interaction.language import OPS, validate_intent, validate_request

        intent = {
            "supported": True,
            "object": "bottle",
            "destination": "bin",
            "hand": "right",
            "foot": "right",
            "pace": "normal",
            "duration_seconds": None,
            "steps": OPS,
        }
        prompt = "Press the pedal and drop the cola bottle in the bin."
        self.assertEqual(validate_request(validate_intent(intent), prompt)["object"], "bottle")
        with self.assertRaisesRegex(ValueError, "explicit bottle"):
            validate_request(validate_intent({**intent, "object": "paper"}), prompt)


class InteractionAnatomyTests(unittest.TestCase):
    def test_elbow_audit_rejects_backwards_and_lateral_bends(self):
        import numpy as np
        from scipy.spatial.transform import Rotation

        from Text2Video.interaction.biomechanics import anatomical_elbow_report

        flexion = Rotation.from_euler("y", [60, -15, 40, 40], degrees=True)
        lateral = Rotation.from_euler("x", [0, 0, 15, 0], degrees=True)
        twist = Rotation.from_euler("z", [25, 25, 25, 110], degrees=True)
        report = anatomical_elbow_report((lateral * flexion * twist).as_rotvec(), np.eye(3))
        self.assertEqual(report["evaluated_frames"], 4)
        self.assertEqual(report["violation_frames"], [1, 2, 3])


class SearchTests(unittest.TestCase):
    def test_codex_results_verify_encoded_commons_urls_and_ignore_preamble(self):
        url = "https://commons.wikimedia.org/wiki/File:Pedal_bin.webm"
        items = [
            {"type": "agent_message", "text": "I will search."},
            {
                "type": "web_search",
                "results": [{"url": url.replace("File:", "File%3A")}],
            },
            {
                "type": "agent_message",
                "text": json.dumps({"candidates": [{"url": url, "unverified": ["paper drop"]}]}),
            },
        ]
        events = "\n".join(json.dumps({"type": "item.completed", "item": item}) for item in items)
        rows, _ = candidates_from_response(response_from_codex(events))
        self.assertEqual(rows, [{"url": url, "unverified": ["paper drop"]}])

    def test_search_filters_uncited_and_duplicate_candidates(self):
        url = "https://www.youtube.com/watch?v=abcdefghijk"
        claimed = json.dumps(
            {
                "candidates": [
                    {"title": "demo", "url": "https://youtu.be/abcdefghijk"},
                    {"title": "duplicate", "url": url},
                    {"title": "invented", "url": "https://videos.example/invented"},
                ]
            }
        )
        data = {
            "output": [
                {
                    "type": "web_search_call",
                    "status": "completed",
                    "action": {"sources": [{"url": url}]},
                },
                {"type": "message", "content": [{"type": "output_text", "text": claimed}]},
            ]
        }
        rows, _ = candidates_from_response(data)
        self.assertEqual(rows, [{"title": "demo", "url": url}])

    def test_commons_requires_open_video_source_with_license(self):
        def response(_url):
            return {
                "query": {
                    "pages": {
                        "1": {
                            "imageinfo": [
                                {
                                    "url": "https://upload.wikimedia.org/test.webm",
                                    "mime": "video/webm",
                                    "size": 42,
                                    "extmetadata": {"LicenseShortName": {"value": "CC BY-SA 4.0"}},
                                }
                            ]
                        }
                    }
                }
            }

        verified = commons_media(
            "https://commons.wikimedia.org/wiki/File:Test.webm", request=response
        )
        self.assertEqual(verified[1]["LicenseShortName"], "CC BY-SA 4.0")
        self.assertIsNone(
            commons_media("https://example.org/wiki/File:Test.webm", request=response)
        )


class VeoTests(unittest.TestCase):
    def test_generation_polls_and_uses_task_conditioned_full_body_prompt(self):
        class Video:
            def save(self, filename):
                Path(filename).write_bytes(b"mock-media")

        video = Video()
        done = SimpleNamespace(
            name="operations/demo",
            done=True,
            error=None,
            response=SimpleNamespace(generated_videos=[SimpleNamespace(video=video)]),
        )
        calls = []

        def submit(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(name=done.name, done=False)

        client = SimpleNamespace(
            models=SimpleNamespace(generate_videos=submit),
            operations=SimpleNamespace(get=lambda _operation: done),
            files=SimpleNamespace(download=lambda *, file: calls.append(file)),
        )
        cfg = {"model": "example-veo", "provider": "gemini-veo", "override_env": "MOCK_VEO_MODEL"}
        with tempfile.TemporaryDirectory() as t:
            path, meta = generate(
                "Press the pedal and drop the paper.",
                cfg,
                Path(t),
                client=client,
                wait=lambda _: None,
            )
            self.assertEqual(path.read_bytes(), b"mock-media")
            self.assertIn("full body", calls[0]["prompt"])
            self.assertIn("individual fingers", calls[0]["prompt"])
            self.assertTrue(calls[0]["prompt"].endswith("Press the pedal and drop the paper."))
            self.assertEqual(meta["operation"], done.name)
            self.assertIs(calls[1], video)


class ArtifactTests(unittest.TestCase):
    def test_safe_readable_task_id(self):
        name = task_id("  Drop paper in the pedal bin  ", "../Pedal Bin/Paper Drop")
        self.assertEqual(name, "pedal-bin-paper-drop")
        self.assertEqual(task_id(" Drop paper. "), "drop-paper")

    def test_timestamp_only_run_names_remain_unique_when_the_clock_matches(self):
        time = datetime(2026, 11, 19, 9, 20, 29, 123456, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as t, patch("Text2Video.artifacts.datetime") as clock:
            clock.now.return_value = time
            task, first = pipeline_run(Path(t), "Drop paper.", "Paper Drop")
            _, second = pipeline_run(Path(t), "Drop paper.", "Paper Drop")
            self.assertEqual(task.name, "paper-drop")
            self.assertEqual(first.name, "20261119T092029.123456Z")
            self.assertEqual(second.name, "20261119T092029.123457Z")
            self.assertEqual(first.parent, second.parent)
            self.assertEqual(json.loads((first / "run.json").read_text())["prompt"], "Drop paper.")

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_complete_run_has_playable_video_and_isolated_artifacts(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            clip = root / "source.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=blue:size=64x48:rate=10:duration=1",
                    "-pix_fmt",
                    "yuv420p",
                    str(clip),
                ],
                check=True,
            )
            report, result = execute(
                "search",
                "Drop paper in the bin.",
                root / "runs",
                DEFAULT_REGISTRY,
                input_video=clip,
            )
            self.assertEqual(result["status"], "media_ready")
            self.assertEqual(result["video"]["codec_name"], "h264")
            public = (report.parent / result["video"]["path"]).resolve()
            self.assertTrue(public.is_file())
            task = root / "results" / "drop-paper-in-the-bin"
            self.assertTrue(public.is_relative_to(task / "runs"))
            self.assertEqual(public.parent.name, "results")
            with patch(
                "Text2Video.routes.video.generate", return_value=(clip, {"provider": "mock"})
            ):
                generated, result = execute(
                    "generate", "Drop paper in the bin.", root / "runs", DEFAULT_REGISTRY
                )
            self.assertEqual(result["status"], "media_ready")
            self.assertNotEqual(report.parent, generated.parent)
            self.assertEqual(report.parents[5], generated.parents[5])
            self.assertEqual(
                {p.parent.name for p in task.glob("runs/*/text-to-video/*/intermediate")},
                {"search", "generate"},
            )
            self.assertEqual(len(list(task.rglob("*.mp4"))), 2)

            with patch(
                "Text2Video.routes.interaction.generate",
                return_value=(clip, {"hand_detail": str(clip)}),
            ):
                report, result = execute(
                    "interaction", "Drop paper in the bin.", root / "runs", DEFAULT_REGISTRY
                )
            self.assertEqual(result["status"], "media_ready")
            hand_video = (report.parent / result["hand_video"]["path"]).resolve()
            self.assertTrue(hand_video.is_relative_to(task / "runs"))
            self.assertTrue(hand_video.is_file())
            self.assertEqual(len(list(task.rglob("*.mp4"))), 4)
            public_report = json.loads(
                next(task.glob("runs/*/text-to-video/interaction/results/result.json")).read_text()
            )
            self.assertEqual(public_report["hand_video"]["path"], hand_video.name)

    def test_missing_credentials_write_actionable_failed_manifest(self):
        with (
            tempfile.TemporaryDirectory() as t,
            patch.dict("os.environ", {"OPENAI_API_KEY": ""}),
            patch("Text2Video.routes.search.subprocess.run", side_effect=FileNotFoundError),
        ):
            results = Path(t) / "results"
            path, result = execute(
                "search",
                "Drop paper in the bin.",
                Path(t) / "work",
                DEFAULT_REGISTRY,
                results=results,
            )
            self.assertTrue(path.is_file())
            self.assertEqual(result["status"], "failed")
            self.assertIn("OPENAI_API_KEY", result["error"])
            self.assertIsNone(result["video"])
            self.assertFalse(any(results.rglob("*.mp4")))
            self.assertEqual(len(list(results.glob("*/runs/*/*/*/results/result.json"))), 1)


class TaskLayoutTests(unittest.TestCase):
    def test_same_prompt_different_names_and_stages_share_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, work, public = task_run(root, "Drop paper.", "text-to-video", "search", "paper")
            second, work2, _ = task_run(
                root, " Drop  paper. ", "video-to-sim", "search", "experiment"
            )
            self.assertEqual(first, second)
            self.assertNotEqual(work, work2)
            self.assertTrue(public.is_relative_to(first))
            self.assertTrue(work2.is_relative_to(first))
            self.assertEqual(task_workspace(root, "An updated task prompt.", "experiment"), first)

    def test_slug_collision_does_not_merge_unrelated_tasks(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = task_workspace(Path(tmp), "Pick object!")
            other = task_workspace(Path(tmp), "Pick object?")
            self.assertNotEqual(first, other)

    def test_failed_same_run_retry_clears_stale_ready_pointer(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, work, public = task_run(Path(tmp), "Demo", "video-to-sim", "search")
            index_run(work, public, "reference_ready")
            route = work.parent
            self.assertTrue((route / "latest_ready.json").is_file())
            _, work2, public2 = task_run(
                Path(tmp), "Demo", "video-to-sim", "search", run_directory=work.parents[2]
            )
            index_run(work2, public2, "failed")
            self.assertFalse((route / "latest_ready.json").exists())
            self.assertEqual(json.loads((route / "latest.json").read_text())["status"], "failed")
            with self.assertRaises(ValueError):
                task_run(Path(tmp), "Demo", "video-to-sim", "search", work=Path(tmp) / "external")


@unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
class VideoIntegrityTests(unittest.TestCase):
    def test_truncated_faststart_input_cannot_replace_published_clip(self):
        from Text2Video.artifacts import publish_video

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            src, output = root / "in.mp4", root / "out.mp4"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                 "testsrc2=size=128x96:rate=20:duration=2", "-c:v", "libx264",
                 "-movflags", "+faststart", str(src)],
                check=True,
            )
            publish_video(src, output)
            previous = output.read_bytes()
            src.write_bytes(src.read_bytes()[:-537])
            with self.assertRaisesRegex(ValueError, "complete video"):
                publish_video(src, output)
            self.assertEqual(output.read_bytes(), previous)
            self.assertFalse((root / ".out.mp4").exists())


if __name__ == "__main__":
    unittest.main()
