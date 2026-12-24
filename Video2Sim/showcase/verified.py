"""Shortlist audited takes, with disjoint, explicitly identified fridge simulations."""

import csv
import json
import os
from pathlib import Path

import numpy as np

PLAN = [
    ("pedal00", 0, 186, 0.12, 0.6, 7.0, 4.78),
    ("tablesmall_lift", 16, 108, 0.6, 1.6, 2.66, 2.18),
    ("jug00", 24, 183, 0.18, 0.8, 4.4, 4.7),
    ("gtdumbbellv1", 76, 105, 2.35, 1.55, 5.1, 4.45),
    ("chair00", 114, 122, 0.27, -0.42, 4.55, 4.1),
    ("gtpanv2", 192, 105, 2.16, 1.42, 4.65, 4.32),
    ("boxlarge_hand", 12, 190, 0.45, 0, 3.05, 153.6),
]
ORDER = [0, 1, 3, 2, 4, 5, "fridge", 6]


def prepare():
    work = Path(os.environ["W"])
    source = Path(os.environ["C"]).resolve()
    audit = json.loads((source / "fast/audit.json").read_text())
    review = {}
    for name, start, length, *_ in PLAN:
        if name in ("tablesmall_lift", "boxlarge_hand"):
            item = next(x for x in audit if x["name"] == name)
            if (
                item["loaded_fraction"] < 0.995
                or item["replay_max_error"] > 1e-6
                or item["visible_vertex_depth_mm"] > 1
            ):
                raise ValueError(name)
            continue
        pose = np.load(source / (name + ".npy"))[start : start + length]
        wrists = pose[:, [33, 57]][..., :3, 3]
        peak = np.linalg.norm(np.diff(wrists, n=2, axis=0), axis=-1).max()
        if len(pose) != length or peak > 0.015:
            raise ValueError((name, peak))
        review[name] = [start, length]
    for file in [
        "archive.json",
        "windows.json",
        "interact.json",
        "support.json",
        "fast",
        *[name + ".npy" for name in review],
        *[p.name for p in source.glob("*.npz") if not p.name.endswith("_pose.npz")],
        *[p.name for p in source.glob("Date01*.npy") if p.is_symlink()],
    ]:
        if not (work / file).exists():
            (work / file).symlink_to(source / file)
    (work / "reviewed.json").write_text(json.dumps(review))
    a = Path(os.environ["A"])
    b = Path(os.environ["R"]) / "deploy"
    with (a / "run/cases.csv").open() as stream:
        entry = next(csv.DictReader(stream))
    if entry["case"] != "0" or entry["physical_result_final"] != "True":
        raise ValueError("Door verification failed")
    with np.load(b / "video_u345/rec/episodes.npz") as data:
        if not all(
            data[k][0]
            for k in (
                "success",
                "final_hold_ok",
                "object_0_final_hold_ok",
                "object_1_final_hold_ok",
            )
        ):
            raise ValueError("Can hold verification failed")
    (work / "verified.json").write_text(
        json.dumps(
            {
                "plan": PLAN,
                "order": ORDER,
                "door": str(a / "run/prepared/episode_000000/poses.npz"),
                "cans": str(b / "rtx_dual/prepared/poses_world0.npz"),
                "door_log": str(a / "run/cases.csv"),
                "can_log": str(b / "video_u345/rec/episodes.npz"),
                "scope": "Independent door and two-can simulations. Kinematic group views. Motor-audited carries and logged refrigerator contacts in close-ups.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    prepare()
