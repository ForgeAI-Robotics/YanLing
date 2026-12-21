"""Fresh third-person inference or explicit reproduction of a registered recording."""

import argparse
import os
import traceback
from pathlib import Path

from Text2Video.artifacts import index_run, task_run
from Video2Sim.contracts import write_json
from Video2Sim.runtime import prepare_graphics


def main(argv):
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-video", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=root / "results")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--prompt")
    parser.add_argument("--scene-spec")
    parser.add_argument(
        "--recorded",
        action="store_true",
        help="Reuse verified recording-specific observations and proposals",
    )
    parser.add_argument("--resources", type=Path)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args(argv)
    video = args.input_video.resolve(strict=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    if not args.recorded:
        if args.resources or args.no_render:
            parser.error("--resources and --no-render require --recorded")
        if not args.prompt:
            parser.error("Fresh video inference requires --prompt")
        from Video2Sim.pipeline import run

        result = run(
            "search",
            video,
            prompt=args.prompt,
            results=args.results.resolve(),
            gpu=args.gpu,
            scene_spec=args.scene_spec,
        )
        print(result["status"], result.get("work_directory", ""), result.get("error", ""))
        return int(result["status"] != "reference_ready")
    if args.prompt or args.scene_spec:
        parser.error("Recorded calibration fixes the task and scene")
    prepare_graphics()
    from Video2Sim.reference.publish import publish
    from Video2Sim.reference.recording import lookup

    name, profile = lookup(video)
    _, work, out = task_run(args.results.resolve(), profile["prompt"], "video-to-sim", "search")
    print(out, flush=True)
    try:
        publish(
            video,
            name,
            profile,
            args.resources or root / "checkpoints/video-to-sim/reference",
            work,
            out,
            not args.no_render,
        )
    except Exception as error:
        (work / "failure.log").write_text(traceback.format_exc())
        write_json(
            out / "result.json",
            {
                "status": "failed",
                "error": str(error),
                "training_approved": False,
                "dynamic_execution_verified": False,
            },
        )
        index_run(work, out, "failed")
        raise
    print("kinematic_review", out / "result.json")
    return 0
