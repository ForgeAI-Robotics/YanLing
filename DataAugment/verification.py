"""Reopen published kinematic samples and verify the interaction handoff."""

import json
from pathlib import Path

import numpy as np

from Text2Video.artifacts import sha256


def check_events(original, shifted, prefix):
    if len(shifted) < len(original):
        raise ValueError("Missing source contacts")
    for event, actual in zip(original, shifted):
        expected = dict(event)
        for key in ("start_frame", "end_frame", "opening_frame"):
            if key in expected:
                expected[key] += prefix
        if (
            event["start_frame"] == 0
            and event["effector"].endswith("_hand")
            and event.get("kind", "grasp") in ("grasp", "carry")
            and actual["start_frame"] == 0
        ):
            expected["start_frame"] = 0
        if expected != actual:
            raise ValueError("Interaction contact or timing changed")
    for event in shifted[len(original) :]:
        if (
            event.get("source") != "stance_approach_foot_ik"
            or event["kind"] != "support"
            or not 0 <= event["start_frame"] < event["end_frame"] <= prefix
        ):
            raise ValueError("Unexpected contact outside the approach")


def verify_review(run, report, data):
    run = Path(run).resolve()
    source = (run / data["source"]).resolve()
    if (
        not source.is_relative_to(run)
        or sha256(source) != data["source_sha256"]
        or data["training_approved"] is not False
        or data["dynamic_execution_verified"] is not False
        or not data["interaction_balance"]["passed"]
    ):
        raise ValueError("Invalid review source or approval flags")
    ref = json.loads(source.read_text())
    if ref["status"] != "kinematic_review" or ref["training_approved"] is not False:
        raise ValueError("Review source status mismatch")
    folder = report.parent
    events = json.loads((source.parent / "contacts.json").read_text())
    counts = dict.fromkeys(("near", "medium", "far"), 0)
    with np.load(source.parent / "reference.npz", allow_pickle=False) as z:
        q, t, names = z["qpos"], z["time_s"], z["joint_names"]
    for sample in data["samples"]:
        if not sample["accepted"]:
            continue
        band = sample["band"]
        counts[band] += 1
        name = f"{band}_{counts[band]:02d}"
        if (
            sample["name"] != name
            or not sample["full_balance"]["passed"]
            or not sample["checks"]["balance"]["passed"]
            or not sample["relative_start"]["head_rgb_hits"]
        ):
            raise ValueError(f"Invalid evidence for {name}")
        for leaf in ("reference.npz", "contacts.json"):
            key = f"{name}/{leaf}"
            path = (folder / key).resolve(strict=True)
            if (
                not path.is_relative_to(folder)
                or data["files"][key]["path"] != key
                or data["files"][key]["sha256"] != sha256(path)
            ):
                raise ValueError(f"Invalid sample artifact {key}")
        with np.load(folder / name / "reference.npz", allow_pickle=False) as z:
            n = sample["prefix_frames"]
            if (
                not np.array_equal(names, z["joint_names"])
                or n != int(z["prefix_frames"])
                or not np.array_equal(z["source_frame"], np.r_[np.full(n, -1), np.arange(len(q))])
                or not np.isfinite(z["qpos"]).all()
                or not np.isfinite(z["qvel"]).all()
                or not np.isfinite(z["time_s"]).all()
                or np.any(np.diff(z["time_s"]) <= 0)
            ):
                raise ValueError(f"Invalid sample arrays for {name}")
            # A bounded entry velocity is allowed. Check the full suffix exactly.
            if not np.array_equal(q, z["qpos"][n:]) or not np.allclose(
                t - t[0], z["time_s"][n:] - z["time_s"][n], rtol=0, atol=1e-9
            ):
                raise ValueError(f"Interaction changed in {name}")
        check_events(events, json.loads((folder / name / "contacts.json").read_text()), n)
    if counts != data["counts"] or (
        data["status"] == "kinematic_review"
        and any(v != data["requested_per_band"] for v in counts.values())
    ):
        raise ValueError("Review count mismatch")
    return counts
