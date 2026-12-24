"""Publish only reviewed motion intervals; never fall back to other parts of a take."""

import json
import os
from pathlib import Path

import numpy as np

ORDER = [23, 0, 24, 28, 2, 25, 27, 4, 6]


def stage():
    src = Path(os.environ["W"])
    work = Path(os.environ["C"]).resolve()
    out = Path(os.environ["O"])
    shots = json.loads((out / "HOI_sources.json").read_text())["shots"]
    cuts = dict(zip(map(int, (src / "order").read_text().split()), shots, strict=True))
    intervals = {}
    review = []
    for k in ORDER:
        if k == 6:
            audit = json.loads((src / "fast/audit.json").read_text())
            last = next(r for r in audit if r["name"] == "boxlarge_hand")
            if last["loaded_fraction"] < 0.995 or last["visible_vertex_depth_mm"] > 1:
                raise ValueError("Invalid final shot")
            review.append({"name": "boxlarge_hand", "first": 12, "frames": 190, "replay": last})
            continue
        row = cuts[k]
        name = row["name"]
        start = row["source_frame"]
        n = row["frames"]
        q = np.load(work / (name + "_pose.npz"))["qpos"]
        reports = json.loads((work / (name + ".json")).read_text())
        stem = name if name.endswith("00") or name.startswith("gt") else "Date01_Sub01_" + name
        x = np.load(work / (stem + ".npy"))[start : start + n]
        original = np.load(src / (stem + ".npy"))[start : start + n]
        if not np.array_equal(original[:, 74:], x[:, 74:]):
            raise ValueError(name)
        arm = q[:, np.r_[22:29, 40:47]]
        step = np.linalg.norm(np.diff(x[:, [7, 14]][..., :2, 3], axis=0), axis=2).min(1)
        acc = float(np.percentile(abs(np.diff(arm, n=2, axis=0)).max(1), 95))
        ankle = float(np.percentile(step, 95) * 1000)
        if (
            not reports
            or acc > 0.09
            or ankle > 7
            or any(after["depth"] > 5 or after["near"] < 0.95 for _, after in reports.values())
        ):
            raise ValueError((name, acc, ankle, reports))
        intervals[name] = [start, n]
        review.append(
            {
                "name": name,
                "frames": n,
                "first": start,
                "contacts": reports,
                "arm_second_difference_p95_rad": acc,
                "smaller_ankle_xy_step_p95_mm": ankle,
            }
        )
    for pattern in [
        "*.npz",
        "archive.json",
        "windows.json",
        "interact.json",
        "support.json",
        "fast",
    ]:
        for path in src.glob(pattern):
            if not (work / path.name).exists():
                (work / path.name).symlink_to(path)
    for name in ["boxlarge", "boxmedium", "tablesmall", "toolbox", "trashbin", "plasticcontainer"]:
        for pattern in [name + ".npz", "Date01_Sub01_" + name + "*.npy"]:
            for path in (src.parent / "ensemble").glob(pattern):
                file = work / path.name
                if file.is_symlink():
                    file.unlink()
                file.symlink_to(path)
    (work / "reviewed.json").write_text(json.dumps(intervals))
    (work / "cuts.txt").write_text("".join(f"file 'shot{k}.mp4'\n" for k in ORDER))
    (out / "contact_audit.json").write_text(
        json.dumps(
            {
                "shots": review,
                "units": "near: fraction with a sampled hand vertex within 4 mm, multi: two regions within 5 mm, depth: estimated penetration p95 in mm during selected hand activity. Open surfaces have uncertain signs. No motor validation.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    stage()
