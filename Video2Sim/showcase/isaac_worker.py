"""Run a file-based queue of YanLing replay jobs inside Isaac Sim 4.5."""

import json
import os
import runpy
import sys
import time
import traceback
from pathlib import Path


def main():
    from isaacsim import SimulationApp

    os.chdir("/work")
    queue = Path(os.environ["QUEUE"])
    app = SimulationApp(
        {
            "headless": True,
            "renderer": "RayTracedLighting",
            "width": 1920,
            "height": 1080,
            "anti_aliasing": 3,
            "multi_gpu": False,
            "extra_args": [
                "--/app/asyncRendering=false",
                "--/rtx/post/dlss/execMode=2",
                "--/app/settings/persistent=false",
            ],
        }
    )
    sys.path.insert(0, "/work")
    print("YanLing ready", flush=True)
    try:
        idle = time.monotonic()
        while time.monotonic() - idle < 1200 and not (queue / "stop").exists():
            path = next(iter(sorted(queue.glob("*.job"))), None)
            if path is None:
                time.sleep(1)
                continue
            job = path.rename(path.with_suffix(".active"))
            try:
                runpy.run_path("/work/isaac_scene.py")["render"](app, **json.loads(job.read_text()))
                job.rename(job.with_suffix(".done"))
            except Exception:  # noqa: BLE001 - preserve the exception in the worker log.
                traceback.print_exc()
                job.rename(job.with_suffix(".failed"))
            idle = time.monotonic()
            print("Finished", path.name, flush=True)
    finally:
        app.close()


if __name__ == "__main__":
    main()
