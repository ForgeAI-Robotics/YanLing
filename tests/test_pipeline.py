"""Exercise orchestration with real video handoff and a lightweight inference stand-in."""

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Text2Video.artifacts import task_run, write_json
from Video2Sim.adapters import ingest
from yanling.pipeline import execute


@unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg required")
class PipelineTests(unittest.TestCase):
    def test_one_run_handoff_resume_and_failure_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "source.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=blue:size=64x48:rate=10:duration=1",
                    str(video),
                ],
                check=True,
            )
            calls = []

            def simulation(route, source, **kwargs):
                bundle = ingest(route, source)
                calls.append(bundle.video)
                _task, work, public = task_run(
                    kwargs["results"],
                    bundle.prompt,
                    "video-to-sim",
                    route,
                    kwargs["name"],
                    run_directory=kwargs["run_directory"],
                )
                result = {
                    "status": "failed" if len(calls) == 1 else "reference_ready",
                    "work_directory": str(work),
                }
                write_json(public / "result.json", result)
                return result

            with patch("Video2Sim.pipeline.run", side_effect=simulation):
                run, state = execute(
                    "Drop paper.", routes=["search"], results=root / "results", input_video=video
                )
                self.assertEqual(state["status"], "failed")
                self.assertTrue(calls[0].is_relative_to(run))
                self.assertTrue((run / "inputs/source.mp4").is_file())
                with patch(
                    "Text2Video.__main__.execute", side_effect=AssertionError("must reuse video")
                ):
                    resumed, state = execute(resume=run, results=root / "results")
                    self.assertEqual(resumed, run)
                    self.assertEqual(state["status"], "complete")
                    self.assertEqual(len(calls), 2)
                    execute(resume=run, results=root / "results")
                    self.assertEqual(len(calls), 2)
                self.assertEqual(len(list((run.parent).iterdir())), 1)
                reports = list((run / "video-to-sim/search").rglob("results/result.json"))
                self.assertEqual(reports, [run / "video-to-sim/search/results/result.json"])
                self.assertEqual(
                    state["stages"]["video-to-sim/search"]["report"],
                    "video-to-sim/search/results/result.json",
                )
                for stage in state["stages"].values():
                    self.assertTrue((run / stage["report"]).is_file())
                self.assertFalse((root / ".work").exists())
                with self.assertRaises(ValueError):
                    execute("Changed task", resume=run, results=root / "results")
                (run / "text-to-video/search/results/human.mp4").write_bytes(b"corrupt")
                _, rebuilt = execute(resume=run, results=root / "results")
                self.assertEqual(rebuilt["status"], "complete")
                self.assertEqual(len(calls), 3)
                self.assertEqual(rebuilt["completed_through"], "video-to-sim")
                self.assertEqual(
                    rebuilt["stages"]["video-to-sim/search"]["upstream_sha256"],
                    rebuilt["stages"]["text-to-video/search"]["report_sha256"],
                )
                (run / "inputs/source.mp4").write_bytes(b"changed immutable input")
                with self.assertRaisesRegex(ValueError, "input snapshot changed"):
                    execute(resume=run, results=root / "results")

    def test_automatic_mode_stops_at_first_valid_source(self):
        with tempfile.TemporaryDirectory() as tmp:

            def ready_video(route, prompt, runs, config, **kwargs):
                _, work, public = task_run(
                    kwargs["results"],
                    prompt,
                    "text-to-video",
                    route,
                    kwargs["task_name"],
                    run_directory=kwargs["run_directory"],
                )
                result = {"status": "media_ready"}
                write_json(public / "result.json", result)
                return work / "result.json", result

            with patch("Text2Video.__main__.execute", side_effect=ready_video) as video:
                run, state = execute(
                    "Open a pedal bin and drop paper inside.",
                    results=Path(tmp),
                    automatic=True,
                    stop_after="video",
                )
                self.assertEqual(state["selected_route"], "interaction")
                self.assertEqual(state["status"], "complete")
                self.assertEqual(video.call_count, 1)
                execute(resume=run, results=Path(tmp))
                self.assertEqual(video.call_count, 1)

    def test_blocked_source_does_not_start_simulation(self):
        with tempfile.TemporaryDirectory() as tmp:

            def blocked(route, prompt, runs, config, **kwargs):
                _, work, public = task_run(
                    kwargs["results"],
                    prompt,
                    "text-to-video",
                    route,
                    kwargs["task_name"],
                    run_directory=kwargs["run_directory"],
                )
                result = {"status": "blocked_missing_credentials"}
                write_json(public / "result.json", result)
                return work / "result.json", result

            with (
                patch("Text2Video.__main__.execute", side_effect=blocked),
                patch("Video2Sim.pipeline.run") as simulation,
            ):
                run, state = execute("Drop paper.", routes=["generate"], results=Path(tmp))
                simulation.assert_not_called()
                self.assertEqual(state["status"], "blocked")
                self.assertEqual(json.loads((run / "run.json").read_text())["completed_routes"], 0)

    def test_automatic_mode_recovers_from_route_setup_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            def video(route, prompt, runs, config, **kwargs):
                if route == "interaction":
                    raise OSError("render runtime unavailable")
                _, work, public = task_run(
                    kwargs["results"], prompt, "text-to-video", route, kwargs["task_name"],
                    run_directory=kwargs["run_directory"],
                )
                result = {"status": "media_ready"}
                write_json(public / "result.json", result)
                return work / "result.json", result

            with patch("Text2Video.__main__.execute", side_effect=video) as mock:
                run, state = execute(
                    "Open a pedal bin and drop paper inside.",
                    results=Path(tmp), automatic=True, stop_after="video",
                )
            self.assertEqual(state["selected_route"], "search")
            self.assertEqual(mock.call_count, 2)
            entry = state["stages"]["text-to-video/interaction"]
            self.assertEqual(entry["status"], "failed")
            report = json.loads((run / entry["report"]).read_text())
            self.assertIn("render runtime unavailable", (run / report["diagnostic"]).read_text())


if __name__ == "__main__":
    unittest.main()
