"""Run independent RGB-to-G1 jobs through the standard YanLing simulation route."""

import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import SimpleQueue
from tempfile import TemporaryDirectory

from Text2Video.artifacts import write_json


def read_jobs(plan):
    """Resolve input paths relative to the JSON plan before starting any jobs."""
    items = json.loads(plan.read_text(encoding="utf-8"))
    if not isinstance(items, list) or not items:
        raise ValueError("Expected a nonempty list of RGB jobs")
    seen = set()
    for item in items:
        if not isinstance(item, dict) or item.keys() - {"id", "video", "prompt", "scene_config"}:
            raise ValueError("Unexpected RGB job fields")
        for field in ("id", "video", "prompt", "scene_config"):
            if field == "scene_config" and field not in item:
                continue
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError(f"Missing or empty {field}")
        key = item["id"]
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", key) or key in seen:
            raise ValueError(f"Invalid or duplicate job ID: {key}")
        seen.add(key)
        for field in ("video", "scene_config"):
            if field in item:
                item[field] = str((plan.parent / item[field]).resolve())
    return items


def run_job(job, directory, gpu):
    """Give every video a separate task registry, subprocess and CUDA/EGL environment."""
    log = directory / "pipeline.log"
    for field in ("video", "scene_config"):
        if field in job and not Path(job[field]).is_file():
            raise FileNotFoundError(job[field])
    command = [
        sys.executable,
        "-u",
        "-m",
        "yanling",
        "--route",
        "search",
        "--input-video",
        job["video"],
        "--prompt",
        job["prompt"],
        "--task-name",
        job["id"],
        "--results",
        str(directory / "results"),
        "--gpu",
        gpu,
        "--stop-after",
        "simulation",
    ]
    if "scene_config" in job:
        command.extend(["--scene-config", job["scene_config"]])
    with TemporaryDirectory(dir=directory) as temp, log.open("x") as stream:
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=gpu,
            EGL_DEVICE_ID=gpu,
            MUJOCO_EGL_DEVICE_ID=gpu,
            TMPDIR=temp,
        )
        child = subprocess.run(
            command,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    manifests = list(directory.glob("results/*/runs/*/run.json"))
    if len(manifests) != 1:
        raise RuntimeError(f"Expected one run, found {len(manifests)}. See {log}")
    manifest = manifests[0]
    state = json.loads(manifest.read_text())
    return {"run": str(manifest.parent), "status": state["status"], "exit_code": child.returncode}


def launch(jobs, output, gpus):
    if (
        not gpus
        or len(set(gpus)) != len(gpus)
        or any(not re.fullmatch(r"0|[1-9][0-9]*", g) for g in gpus)
    ):
        raise ValueError("Provide distinct nonnegative GPU indices")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for job in jobs:
        (output / job["id"]).mkdir()
    available = SimpleQueue()
    for gpu in gpus:
        available.put(gpu)
    write_json(output / "jobs.json", jobs)

    def worker(job):
        gpu = available.get()
        directory = output / job["id"]
        try:
            result = run_job(job, directory, gpu)
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            result = {"status": "failed", "error": str(error)}
        finally:
            available.put(gpu)
        row = {"id": job["id"], "gpu": gpu, **result}
        write_json(directory / "job.json", row)
        print(job["id"], row["status"], directory, flush=True)
        return row

    with ThreadPoolExecutor(max_workers=min(len(jobs), len(gpus))) as pool:
        records = list(pool.map(worker, jobs))
    write_json(output / "runs.json", records)
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--results", type=Path, required=True, help="New batch directory")
    parser.add_argument("--gpus", nargs="+", default=["0"], help="Physical GPU indices")
    args = parser.parse_args(argv)
    try:
        records = launch(read_jobs(args.plan), args.results, args.gpus)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return (
        0
        if all(row.get("exit_code") == 0 and row["status"] == "complete" for row in records)
        else 2
    )


if __name__ == "__main__":
    raise SystemExit(main())
