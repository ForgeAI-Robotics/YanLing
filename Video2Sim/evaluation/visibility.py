"""Measure body track availability on RGB, with one detector for all source types."""

import argparse
import os
from pathlib import Path

import numpy as np

from Text2Video.artifacts import pipeline_run, sha256, write_json
from Text2Video.interaction.video_condition import prepare_clip, visibility_weights
from Text2Video.settings import ROOT


def summarize(weights):
    if (
        weights.ndim != 2
        or weights.shape[1] != 12
        or not len(weights)
        or not np.isfinite(weights).all()
    ):
        raise ValueError("Expected finite weights for twelve body landmarks")
    seen = weights > 0
    return {
        "frames": len(weights),
        "both_wrists": int(seen[:, 4:6].all(1).sum()),
        "both_ankles": int(seen[:, 10:12].all(1).sum()),
        "all_twelve": int(seen.all(1).sum()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    a = p.parse_args()
    os.environ.setdefault("WHOLEBODY_CHECKPOINTS", str(ROOT / "checkpoints/video-to-sim/runtime"))
    _, run = pipeline_run(a.results, "Body visibility audit")
    manifest = run / "run.json"
    report = {
        "schema": "yanling.visibility.v1",
        "source": sha256(a.video),
        "detector": "ViTPose",
    }
    print(run, flush=True)
    try:
        import cv2

        from Video2Sim.perception.body import image_tracks

        folder = run / "video-to-sim/visibility/intermediate"
        clip = prepare_clip(a.video, folder)
        _, tracks = image_tracks(clip, folder / "body")
        reader = cv2.VideoCapture(str(clip))
        width = int(reader.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT))
        reader.release()
        if min(width, height) <= 0:
            raise ValueError("Missing image dimensions")
        report.update(
            summarize(visibility_weights(tracks.cpu().numpy(), width, height)), status="measured"
        )
    except Exception as err:
        report.update(status="failed", error=type(err).__name__)
        raise
    finally:
        import json

        write_json(manifest, {**json.loads(manifest.read_text()), **report})


if __name__ == "__main__":
    main()
