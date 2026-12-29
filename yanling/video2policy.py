"""Build and verify a paired motor bank for a chair recording."""

import argparse
import json
import subprocess
from pathlib import Path

from Text2Video.artifacts import sha256, write_json
from Text2Video.settings import ROOT


def check_video(video, source_path):
    """Use the exact video presented to pose extraction when the original was repaired."""
    info = json.loads(source_path.read_text())["source"]
    expected = info.get("pose_video_sha256") or info.get("source_sha256")
    if not expected or sha256(video) != expected:
        raise ValueError("Video does not match the source of this reconstruction")
    import numpy as np

    from Video2Sim.review import load_reference

    _, _, arrays, _ = load_reference(source_path)
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "json",
            str(video),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    if result.stderr.strip():
        raise ValueError("Incomplete input video")
    times = np.asarray(
        [float(f["best_effort_timestamp_time"]) for f in json.loads(result.stdout)["frames"]]
    )
    if len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Invalid video clock")
    if "source_frame" in arrays:
        frames = arrays["source_frame"]
        if not np.isfinite(frames).all() or frames.min() < 0 or frames.max() >= len(times):
            raise ValueError("Reference extends past the supplied video")
    return {
        "video_sha256": expected,
        "frames": len(times),
        "duration_to_last_frame": float(times[-1] - times[0]),
        "reference_sha256": sha256(source_path),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--reference", type=Path, help="Verified reconstruction cache for exactly this footage"
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--profile", type=Path, default=ROOT / "config/chair-calibration.json")
    parser.add_argument("--seed", type=int, default=194317)
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 32:
        parser.error("Use 1 to 32 CPU workers")
    video = args.video.resolve(strict=True)
    if args.reference:
        from .review import execute

        source = args.reference.resolve(strict=True)
        evidence = check_video(video, source)
        run, status = execute(source, args.results.resolve(), 1, 42, "search")
        if status != "kinematic_review":
            raise ValueError(f"Incomplete review in {run}")
    else:
        from .pipeline import execute

        run, state = execute(
            "Push the chair under the desk",
            routes=["search"],
            input_video=video,
            results=args.results.resolve(),
            gpu=str(args.gpu),
            stop_after="simulation",
        )
        if state["stages"].get("video-to-sim/search", {}).get("status") != "reference_ready":
            raise ValueError(f"Reconstruction failed in {run}")
        evidence = {"video_sha256": sha256(video)}
    print(run, flush=True)
    ref = run / "video-to-sim/search/results"
    from Policy.demonstrations.pipeline import main as build

    bank = build(
        [
            str(ref / "result.json"),
            "--video",
            str(video),
            "--workers",
            str(args.workers),
            "--profile",
            str(args.profile),
        ]
    )
    logs = bank / "logs"
    logs.mkdir()
    evidence.update(
        cached_reconstruction=bool(args.reference),
        hardware_approved=False,
        bank=str(bank.relative_to(run)),
        status="motor_bank_verified",
    )
    summary = run / "video2policy.json"
    write_json(summary, evidence)
    print(summary, flush=True)
    return 0
