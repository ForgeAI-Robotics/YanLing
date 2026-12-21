"""Retry sparse global hand tracks once on cropped RGB, with separate evidence masks."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from ..artifacts import sha256
from ..contracts import write_json


def recover(video, runtime, directory, hand, valid, betas):
    if not runtime or np.all(valid.mean(axis=0) >= 0.5):
        return False
    root = Path(runtime["dynhamr_source"]).parent
    modules = [str(root / "third-party/hamer"), *runtime.get("dynhamr_pythonpath", [])]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(modules),
        "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
    }
    local = directory / "local.npz"
    camera = directory.parent / "body/camera_pose.npz"
    with (directory / "local.log").open("w") as log:
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("local_hands.py")),
                str(video),
                str(camera),
                str(root),
                str(local),
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=600,
        )
    with np.load(local) as extra, np.load(directory / "hands.npz") as native:
        observed = extra["boxes"][..., 4] > 0
        if observed.shape != valid.shape or not np.isfinite(extra["pose"]).all():
            raise ValueError("Invalid local hand clock or pose")
        original = valid.copy()
        wrist = native["image_wrist"].copy()
        with np.load(camera) as body:
            key = body["image_joints"]
        scale = np.maximum(
            np.linalg.norm(key[:, 5, :2] - key[:, 6, :2], axis=1),
            np.linalg.norm(key[:, 5:7, :2].mean(1) - key[:, 11:13, :2].mean(1), axis=1),
        )
        dist = np.linalg.norm(wrist - key[:, 9:11, :2], axis=2)
        other = np.linalg.norm(wrist - key[:, [10, 9], :2], axis=2)
        radius = np.maximum(0.4 * scale[:, None], 12)
        matches = (
            (key[:, 9:11, 2] >= 0.25)
            & (dist <= radius)
            & ~((key[:, [10, 9], 2] >= 0.25) & (other + 0.15 * radius < dist))
        )
        valid &= matches
        recovered = observed & ~valid
        hand[recovered] = extra["pose"][recovered]
        for side in (0, 1):
            if not valid[:, side].any() and recovered[:, side].any():
                betas[:, side] = np.median(extra["shape"][recovered[:, side], side], axis=0)
        wrist[recovered] = key[:, 9:11, :2][recovered]
        valid |= recovered
    (directory / "hands.npz").replace(directory / "global_hands.npz")
    np.savez_compressed(
        directory / "hands.npz",
        hand_axis_angle=hand,
        observed=valid,
        hand_betas=betas,
        image_wrist=wrist,
        local_rgb=recovered,
        global_verified=original & matches,
    )
    report = json.loads((directory / "provenance.json").read_text())
    report.update(
        global_frames=original.sum(0).tolist(),
        global_rejected=(original & ~matches).sum(0).tolist(),
        local_added=recovered.sum(0).tolist(),
        local_sha256=sha256(local),
        visible_frames_left_right=valid.sum(0).tolist(),
        local_method="Wrist crop detector and HaMeR. Local wrist pixels come from ViTPose.",
    )
    write_json(directory / "provenance.json", report)
    return bool(recovered.any())
