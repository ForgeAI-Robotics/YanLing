"""Recount paired solver outcomes and audit frozen video acquisition panels offline."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def paired(rows):
    names = [r["case"] for r in rows]
    if len(set(names)) != len(rows) or not rows:
        raise ValueError("Expected one record per unique source")
    results = {}
    for suffix in ("_1", "_3", "_9", "_13", ""):
        for method in ("yanling", "grail", "gmr"):
            key = method + suffix
            scores = [r[key] for r in rows]
            if set(scores) - {"0", "1"}:
                raise ValueError(f"Missing or invalid outcome in {key}")
            win = [v == "1" for v in scores]
            baseline = [r["yanling" + suffix] == "1" for r in rows]
            results[key] = {
                "total": len(rows),
                "passed": sum(win),
                "only_method": sum(a and not b for a, b in zip(win, baseline)),
                "only_yanling": sum(b and not a for a, b in zip(win, baseline)),
            }
    return results


def media(root, prompt):
    reports = []
    for path in sorted(root.glob("runs/*/text-to-video/*/results/result.json")):
        report = json.loads(path.read_text())
        if report["prompt"].strip() != prompt.strip():
            raise ValueError("Request mismatch")
        if report["status"] == "media_ready":
            v = report["video"]
            file = path.parent / v["path"]
            if hashlib.sha256(file.read_bytes()).hexdigest() != v["sha256"]:
                raise ValueError("Changed video")
        reports.append(report["status"])
    if not reports:
        raise ValueError("Missing run")
    return reports


def acquisition(root):
    results = []
    for i, prompt in enumerate((root / "prompts").read_text().splitlines(), 1):
        item = f"request-{i}"
        catalog = root / "catalog" / str(i) / "catalog_candidates.json"
        record = {
            "request": i,
            "candidates": len(json.loads(catalog.read_text())["candidates"]),
            "interaction": media(root / "results" / item, prompt),
            "generation": media(root / "wan-results" / item, prompt),
        }
        runs = root / "wan-results" / item / "runs"
        manifests = list(runs.glob("*/video-to-sim/generate/results/result.json"))
        if len(manifests) != 1:
            raise ValueError("Expected one generation handoff per request")
        record["handoff"] = json.loads(manifests[0].read_text())["status"]
        tracks = sorted(
            runs.glob(
                "*/video-to-sim/generate/intermediate/attempts/*/intermediate/02_human/human_motion.npz"
            )
        )
        with np.load(tracks[-1]) as data:
            valid = data["hand_observed"] & ~data["hand_held"]
            record.update(frames=len(valid), both=int(valid.all(1).sum()))
        results.append(record)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--matched", type=Path, required=True)
    p.add_argument("--videos", type=Path, required=True)
    args = p.parse_args()
    with args.matched.open() as f:
        comparison = paired(list(csv.DictReader(f)))
    print(json.dumps({"body": comparison, "videos": acquisition(args.videos)}, indent=2))
