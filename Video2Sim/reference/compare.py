"""Audit a fresh external-video run without changing its acceptance status."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from ..artifacts import sha256
from ..contracts import write_json


def compare(manifest):
    from ..runtime import prepare_graphics

    prepare_graphics()
    import mujoco as mj

    from ..retargeting.registration import surface_audit

    result = json.loads(manifest.read_text())
    if not result.get("preview_available"):
        raise ValueError("No completed replay in this attempt")

    def artifact(key):
        record = result["files"][key]
        path = manifest.parent / record["path"]
        if sha256(path) != record["sha256"]:
            raise ValueError(f"Artifact changed since publication: {key}")
        return path

    source = Path(result["source"]["video"])
    if sha256(source) != result["source"]["source_sha256"]:
        raise ValueError("Source video digest mismatch")
    model = mj.MjModel.from_xml_path(str(artifact("scene")))
    assessment = json.loads(artifact("kinematic-assessment").read_text())
    contacts = assessment["contacts"]
    report = {
        "manifest_sha256": sha256(manifest),
        "status": result["status"],
        "dynamic_execution_verified": result["dynamic_execution_verified"],
        "mode": result["mode"],
        "visible_hand_fractions": contacts["contact_hand_observed_fractions"],
        "registration": contacts.get("mobile_registration", {}),
        "source_frames": assessment["frames"],
        "hand_window_count": sum(
            e["effector"].endswith("_hand") and e["target_body"] > 0
            for e in json.loads(artifact("contacts").read_text())
        ),
    }
    times = None
    for key in ("kinematic-reference", "physical-trajectory"):
        with np.load(artifact(key), allow_pickle=False) as data:
            q = data["qpos"]
            if times is None:
                times = data["time_s"]
            if q.shape != (len(times), model.nq) or not np.allclose(times, data["time_s"]):
                raise ValueError("Cannot compare different scene clocks or joint layouts")
            report[key] = surface_audit(model, q, contacts["contact_calibration"])
    out = manifest.parent
    paths = [source, artifact("kinematic-preview"), artifact("physical-replay")]
    labels = ["Source RGB", "G1 + O6   /   Kinematic", "MuJoCo   /   " + result["status"]]
    fps = 1 / np.median(np.diff(times))
    filters = []
    for i, label in enumerate(labels):
        filters.append(
            f"[{i}:v]setpts=PTS-STARTPTS,fps={fps},scale=640:480:force_original_aspect_ratio=decrease,"
            f"pad=640:520:(ow-iw)/2:40+(480-ih)/2:color=0x172030,setsar=1,"
            f"drawtext=text='{label}':x=16:y=9:fontsize=21:fontcolor=white[v{i}]"
        )
    filters.append("[v0][v1][v2]hstack=inputs=3:shortest=1")
    video = out / "comparison.mp4"
    temp = out / "comparison.pending.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-y",
            *(x for path in paths for x in ("-i", str(path))),
            "-filter_complex",
            ";".join(filters),
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-pix_fmt",
            "yuv420p",
            str(temp),
        ],
        check=True,
    )
    from .publish import decoded_frames

    report["comparison_frames"] = decoded_frames(temp)
    if abs(report["comparison_frames"] - len(times)) > 1:
        raise ValueError("Comparison duration differs from reference")
    temp.replace(video)
    report["comparison_sha256"] = sha256(video)
    write_json(out / "comparison.json", report)
    return video


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    print(compare(parser.parse_args().manifest.resolve()))
