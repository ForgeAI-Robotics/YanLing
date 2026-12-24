"""Measure ankle excursion in each reference relative to its own starting stance."""

import argparse
from pathlib import Path

import numpy as np

from Text2Video.artifacts import write_json


def measure(clip):
    with np.load(clip, allow_pickle=False) as data:
        index = list(data["body_names"]).index("left_ankle_roll_link")
        xy = data["body_pos_w"][:, index, :2]
        lid = data["hinges"][:, 1]
        if len(lid) != len(xy) or not np.isfinite(xy).all() or not np.isfinite(lid).all():
            raise ValueError(f"Invalid poses in {clip}")
        delta = np.linalg.norm(xy - xy[:1], axis=-1)
        opened = np.flatnonzero(lid >= 0.65)
        return {
            "clip": clip.name,
            "peak_m": float(delta.max()),
            "through_opening_m": float(delta[: opened[0] + 1].max()) if len(opened) else None,
        }


def summarize(data):
    records = [measure(p) for p in sorted(data.glob("reference_*.npz"))]
    if not records:
        raise FileNotFoundError(data)
    stats = {}
    for metric in ("peak_m", "through_opening_m"):
        x = np.array([r[metric] for r in records if r[metric] is not None])
        stats[metric] = {
            "count": len(x),
            "over_6cm": int((x > 0.06).sum()),
            "median_m": float(np.median(x)) if len(x) else None,
        }
    return {"source": str(data.resolve()), "summary": stats, "rows": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = summarize(args.data)
    write_json(args.output, report)
    print(report["summary"])
