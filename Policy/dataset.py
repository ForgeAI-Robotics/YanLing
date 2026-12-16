"""Verify the complete upstream chain before opening a training scene."""

import json
from pathlib import Path

from Text2Video.artifacts import containing_run, sha256


def verified_samples(path):
    path = Path(path).resolve(strict=True)
    run = containing_run(path)
    route = path.parent.parent.name
    if not run or path != run / "data-augment" / route / "results/result.json":
        raise ValueError("Expected an in-run augmentation manifest")
    state = json.loads((run / "run.json").read_text())
    report = json.loads(path.read_text())
    upstream = run / "video-to-sim" / route / "results/result.json"
    if (
        report.get("schema") != "yanling.augmented-references.v1"
        or report.get("status") != "dataset_ready"
        or report["source"] != str(upstream.relative_to(run))
        or report["source_sha256"] != sha256(upstream)
        or json.loads(upstream.read_text())["status"] != "reference_ready"
    ):
        raise ValueError("Incomplete or stale augmentation dataset")
    for stage, file, status in (
        ("video-to-sim", upstream, "reference_ready"),
        ("data-augment", path, "dataset_ready"),
    ):
        entry = state["stages"][stage + "/" + route]
        if (
            entry["status"] != status
            or entry["report"] != str(file.relative_to(run))
            or entry.get("report_sha256") != sha256(file)
        ):
            raise ValueError("Dataset is not the current pipeline publication")
    names = [c["output"] for c in report["candidates"] if c["accepted"]]
    if not names or not len(set(names)) == len(names) == report["accepted"] == report["requested"]:
        raise ValueError("Inconsistent sample counts")
    samples = []
    for name in names:
        folder = (path.parent / name).resolve(strict=True)
        if folder.parent != path.parent or folder.name != name:
            raise ValueError("Invalid sample location")
        files = {p for p in folder.rglob("*") if p.is_file()}
        for key in ("scene.xml", "reference.npz", "contacts.json", "replay.npz"):
            if folder / key not in files:
                raise ValueError(f"Missing {key}. Regenerate the augmentation dataset.")
        if {str(file.relative_to(path.parent)) for file in files} != {
            key for key in report["files"] if key.startswith(name + "/")
        }:
            raise ValueError("Unexpected or missing sample artifacts")
        for file in files:
            key = str(file.relative_to(path.parent))
            item = report["files"].get(key, {})
            if (
                not file.resolve().is_relative_to(folder)
                or item.get("path") != key
                or item.get("sha256") != sha256(file)
            ):
                raise ValueError(f"Unverified training file: {key}")
        samples.append(folder)
    return run, route, samples
