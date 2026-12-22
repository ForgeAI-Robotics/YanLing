"""Fit visible body landmarks from a third-person recording with partial body visibility."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np

from ..artifacts import sha256, write_json
from ..settings import ROOT

# ViTPose COCO shoulders, elbows, wrists, hips, knees, ankles in that order.
JOINTS = (16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8)


def visibility_weights(image, width, height):
    """Ignore low-confidence, outside-image and crop-edge detections."""
    xy = image[:, 5:17, :2]
    score = image[:, 5:17, 2]
    margin = max(2, round(min(width, height) * 0.015))
    inside = ((xy >= margin) & (xy < np.array([width, height]) - margin)).all(axis=-1)
    return np.where(inside & np.isfinite(score) & (score >= 0.45), np.clip(score, 0, 1), 0)


def registration_anchor(weights):
    for pair in ((0, 1, 6, 7), (0, 1), (6, 7)):
        frames = np.flatnonzero((weights[:, pair] > 0).all(axis=1))
        if len(frames):
            return int(frames[0]), list(pair)
    raise ValueError("No visible shoulder or hip pair to register the partial view")


def prepare_clip(video, output):
    video = Path(video).resolve(strict=True)
    output.mkdir(parents=True, exist_ok=False)
    # GVHMR expects 30 Hz. Rebase PTS and resample before inference (also for VFR).
    clip = output / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(video),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            "setpts=PTS-STARTPTS,fps=30",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(clip),
        ],
        check=True,
    )
    os.environ["YOLO_CONFIG_DIR"] = str(output / "detector")
    return clip


def observe_prefix(video, output, perception_config):
    """Run in the installed perception environment, before the animation worker."""
    from Video2Sim.perception.body import observe
    from Video2Sim.perception.human import joints_z_up

    config = json.loads(Path(perception_config).read_text())
    clip = prepare_clip(video, output)
    pose, image, _ = observe(
        clip,
        ROOT / config["models"]["body"],
        output / "body",
        config["perception"]["static_camera"],
    )
    n = len(image)
    zeros = np.zeros((n, 2, 45), dtype=np.float32)
    motion = {
        "time_s": np.arange(n) / 30,
        "gender": "neutral",
        "up_axis": "y",
        "betas": pose["betas"].reshape(n, -1)[0],
        "translation": pose["transl"],
        "root_axis_angle": pose["global_orient"],
        "body_axis_angle": pose["body_pose"],
        "hand_axis_angle": zeros,
    }
    joints = joints_z_up(motion, ROOT / config["models"]["smplx"])[:, JOINTS]
    import cv2

    reader = cv2.VideoCapture(str(clip))
    width = int(reader.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT))
    reader.release()
    if min(width, height) <= 0:
        raise ValueError("Missing input image dimensions")
    confidence = visibility_weights(image, width, height)
    if n < 2 or not np.isfinite(joints).all() or not np.isfinite(confidence).all():
        raise ValueError("Invalid body observations in reference video")
    supported = confidence > 0
    anchor, pair = registration_anchor(confidence)
    path = output / "landmarks.npz"
    np.savez_compressed(
        path,
        time_s=motion["time_s"],
        joints=joints,
        weights=confidence * supported,
        anchor=anchor,
        anchor_indices=pair,
    )
    write_json(
        output / "source.json",
        {
            "source_sha256": sha256(video),
            "frames_at_30hz": n,
            "observed_until_s": (n - 1) / 30,
            "source": "GVHMR body and ViTPose visibility",
            "registration_joint_ids": [JOINTS[i] for i in pair],
            "visible_frames_by_joint": {
                str(j): int(supported[:, i].sum()) for i, j in enumerate(JOINTS)
            },
            "image_size": [width, height],
            "visible_fraction": float(supported.mean()),
            "finger_and_object_state": "task-generated",
            "timeline": "recording starts at task time zero",
        },
    )
    return path


def registered_targets(path, rest, times):
    """Gravity-preserving similarity fit; no extrapolated or occluded supervision."""
    with np.load(path, allow_pickle=False) as data:
        source, weights, timeline = data["joints"], data["weights"], data["time_s"]
        anchor = int(data["anchor"])
        pair = list(data["anchor_indices"]) if "anchor_indices" in data else [0, 1, 6, 7]
    if timeline[-1] > times[-1] + 1e-5:
        raise ValueError("Reference prefix exceeds the requested task duration")
    observed = source[anchor]
    target = np.asarray(rest)[list(JOINTS)]

    def torso(points):
        return points[:2].mean(0) - points[6:8].mean(0)

    def heading(points):
        right = points[pair[1], :2] - points[pair[0], :2]
        if np.linalg.norm(right) < 0.05:
            raise ValueError("Degenerate reference shoulder orientation")
        return np.arctan2(right[1], right[0])

    def length(points):
        if len(pair) == 4:
            return np.linalg.norm(torso(points))
        return np.linalg.norm(points[pair[1]] - points[pair[0]])

    scale = length(target) / max(length(observed), 1e-8)
    if not 0.6 < scale < 1.6:
        raise ValueError("Incompatible source and animation body scales")
    yaw = heading(target) - heading(observed)
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    origin = pair[-2:]
    world = scale * (source - observed[origin].mean(0)) @ rotation.T + target[origin].mean(0)
    hi = np.searchsorted(timeline, times).clip(1, len(timeline) - 1)
    lo = hi - 1
    alpha = ((times - timeline[lo]) / (timeline[hi] - timeline[lo])).clip(0, 1)
    positions = world[lo] + alpha[:, None, None] * (world[hi] - world[lo])
    visible = np.minimum(weights[lo], weights[hi])
    visible[alpha < 1e-6] = weights[lo[alpha < 1e-6]]
    visible[alpha > 1 - 1e-6] = weights[hi[alpha > 1 - 1e-6]]
    visible[(times < 0) | (times > timeline[-1])] = 0
    return positions.astype(np.float32), visible.astype(np.float32)


def audit_prefix(path, motion_path, rest):
    with np.load(motion_path, allow_pickle=False) as data:
        joints = data["human_joints"][:, JOINTS]
        times = np.arange(len(joints)) / float(data["fps"])
    targets, weights = registered_targets(path, rest, times)
    valid = weights > 0
    if not valid.any():
        raise ValueError("No observable joints on the generated timeline")
    error = np.linalg.norm(joints - targets, axis=-1)
    return {
        "compared_frames": int(valid.any(axis=1).sum()),
        "duration_s": float(times[-1]),
        "mean_visible_joint_error_m": float(np.average(error[valid], weights=weights[valid])),
        "p95_visible_joint_error_m": float(np.percentile(error[valid], 95)),
        "per_joint_error_m": {
            str(j): float(np.average(error[m, i], weights=weights[m, i]))
            for i, j in enumerate(JOINTS)
            if (m := valid[:, i]).any()
        },
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Estimate visible body targets for native HOI completion"
    )
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    observe_prefix(args.video, args.output, args.config)
