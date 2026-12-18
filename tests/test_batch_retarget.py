"""Exercise batch dispatch without GPU inference or a scene provider."""

import json
import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from threading import Barrier
from unittest.mock import patch

from yanling.batch_retarget import launch, main, read_jobs


class BatchRetargetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = self.root / "plan.json"
        self.out = self.root / "batch"
        self.job = {"id": "sample", "video": "clip 1.mp4", "prompt": "Lift the cup."}
        (self.root / "clip 1.mp4").touch()
        (self.root / "scene.json").write_text("{}")

    def jobs(self, *jobs):
        self.plan.write_text(json.dumps(jobs))
        return read_jobs(self.plan)

    def test_reject_invalid_inputs_before_launch(self):
        for invalid in (
            {"id": "../x"},
            {"id": "a/b"},
            {"prompt": " "},
            {"train": True},
            {"scene_config": None},
        ):
            with self.subTest(invalid), self.assertRaises(ValueError):
                self.jobs({**self.job, **invalid})
        with self.assertRaises(ValueError):
            self.jobs(self.job, self.job)
        with self.assertRaises(ValueError):
            launch(self.jobs(self.job), self.out, ["1", "1"])
        self.assertFalse(self.out.exists())

    @staticmethod
    def child(cmd, **kwargs):
        directory = Path(cmd[cmd.index("--results") + 1]) / "demo/runs/first"
        directory.mkdir(parents=True)
        (directory / "run.json").write_text(json.dumps({"status": "complete"}))
        return CompletedProcess(cmd, 0)

    def test_two_workers_same_prompt_separate_runs(self):
        barrier = Barrier(2, timeout=10)

        def invoke(cmd, **kwargs):
            barrier.wait()
            return self.child(cmd, **kwargs)

        jobs = self.jobs(self.job, {**self.job, "id": "alternate", "scene_config": "scene.json"})
        with patch("yanling.batch_retarget.subprocess.run", side_effect=invoke) as run:
            rows = launch(jobs, self.out, ["2", "5"])
        self.assertEqual([r["id"] for r in rows], ["sample", "alternate"])
        self.assertEqual({r["gpu"] for r in rows}, {"2", "5"})
        self.assertNotEqual(rows[0]["run"], rows[1]["run"])
        for call in run.call_args_list:
            cmd = call.args[0]
            env = call.kwargs["env"]
            self.assertEqual(cmd[cmd.index("--input-video") + 1], str(self.root / "clip 1.mp4"))
            self.assertEqual(cmd[cmd.index("--stop-after") + 1], "simulation")
            self.assertEqual(cmd[cmd.index("--route") + 1], "search")
            self.assertNotIn("--train-episodes", cmd)
            if "alternate" in cmd:
                self.assertEqual(
                    cmd[cmd.index("--scene-config") + 1], str(self.root / "scene.json")
                )
            for key in ["CUDA_VISIBLE_DEVICES", "EGL_DEVICE_ID", "MUJOCO_EGL_DEVICE_ID"]:
                self.assertEqual(env[key], cmd[cmd.index("--gpu") + 1])
        with self.assertRaises(FileExistsError):
            launch(jobs, self.out, ["1"])

    def test_missing_clip_does_not_stop_next_job(self):
        self.jobs({**self.job, "id": "missing", "video": "none.mp4"}, self.job)
        with patch("yanling.batch_retarget.subprocess.run", side_effect=self.child) as run:
            code = main([str(self.plan), "--results", str(self.out)])
        self.assertEqual(code, 2)
        self.assertEqual(run.call_count, 1)
        rows = json.loads((self.out / "runs.json").read_text())
        self.assertEqual([r["status"] for r in rows], ["failed", "complete"])
        self.assertTrue((self.out / "missing/job.json").is_file())
