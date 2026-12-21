"""Produce source-synchronized kinematic reviews, independently of the motor gate."""

import json
import subprocess

import numpy as np

from Text2Video.artifacts import index_run, sha256

from ..contracts import write_json
from ..retargeting.stabilize import fit_supported
from ..review import SCHEMA, artifacts, scene_assets, validate_motion, velocities
from .audit import geometry
from .recording import reconstruct


def decoded_frames(path):
    return int(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "csv=p=0",
                str(path),
            ]
        )
    )


def movies(model, q, times, footage, out, rate, view):
    from ..replay import render

    preview = out / "reference.mp4"
    compare = out / "comparison.mp4"
    # Only mutate the rendering copy. Keep the collision scene and its checks intact.
    import copy

    import mujoco as mj

    display = copy.copy(model)
    display.vis.global_.fovy = 37
    display.vis.headlight.active = 1
    display.vis.headlight.ambient[:] = 0.58
    display.vis.headlight.diffuse[:] = 0.55
    display.vis.rgba.haze[:] = [0.65, 0.71, 0.78, 1]
    for i in range(display.ngeom):
        if display.geom_type[i] == mj.mjtGeom.mjGEOM_PLANE:
            display.geom_rgba[i] = [0.66, 0.72, 0.76, 1]
            display.geom_matid[i] = -1
    render(display, q, times, preview, view=view)
    filters = ";".join(
        f"[{i}:v]settb=1/{rate},setpts=N,fps={rate}:round=up,scale=960:720:force_original_aspect_ratio=decrease,pad=960:720:(ow-iw)/2:(oh-ih)/2,setsar=1[v{i}]"
        for i in range(2)
    )
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(footage),
            "-i",
            str(preview),
            "-filter_complex",
            filters + ";[v0][v1]hstack=shortest=1",
            "-an",
            "-threads",
            "4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(compare),
        ],
        check=True,
    )
    if any(decoded_frames(p) != len(q) for p in (preview, compare)):
        raise ValueError("Rendered frame count does not match the observation clock")
    return [preview, compare]


def publish(video, name, profile, resources, work, out, render):
    model, q, h, frames, events, footage = reconstruct(video, name, profile, resources, work, out)
    if decoded_frames(footage) != len(q):
        raise ValueError("Decoded frame count differs from the observation clock")
    times = np.arange(len(q)) / profile["rate"]
    np.savez_compressed(work / "candidate.npz", qpos=q, time_s=times)
    fitted, support = fit_supported(model, q, times, events, iterations=profile["iterations"])
    write_json(work / "support.json", support)
    arrays = {
        "qpos": fitted,
        "qvel": velocities(model, fitted, times),
        "time_s": times,
        "source_frame": np.arange(len(q)),
        "proposal_frame": frames,
        "fps": profile["rate"],
        "joint_names": np.array([model.joint(i).name for i in range(model.njnt)]),
    }
    validate_motion(model, arrays, events)
    checks, measurements = geometry(model, fitted, q, h, profile)
    checks["balance"] = support["passed"]
    write_json(work / "geometry.json", {"checks": checks, "measurements": measurements})
    if not all(checks.values()):
        np.savez_compressed(work / "rejected.npz", **arrays)
        raise ValueError(
            "Failed reference checks: " + ", ".join(k for k, v in checks.items() if not v)
        )
    paths = [out / "scene.xml", out / "contacts.json", out / "reference.npz", *scene_assets(out)]
    if render:
        paths.extend(movies(model, fitted, times, footage, out, profile["rate"], profile["camera"]))
    write_json(out / "contacts.json", events)
    np.savez_compressed(out / "reference.npz", **arrays)
    source = json.loads((work / "alignment.json").read_text())
    source.update(
        pose_video_sha256=sha256(footage),
        frames=len(q),
        profile=name,
        recovered_prefix=footage != video,
    )
    result = {
        "schema": SCHEMA,
        "status": "kinematic_review",
        "prompt": profile["prompt"],
        "source": source,
        "geometry_checks": checks,
        "geometry": measurements,
        "support_fit": support,
        "assets_indexed": True,
        "files": artifacts(out, paths),
        "training_approved": False,
        "dynamic_execution_verified": False,
        "object_motion": "prescribed",
        "frame_range_convention": "start inclusive, end exclusive",
    }
    write_json(out / "result.json", result)
    index_run(work, out, result["status"])
