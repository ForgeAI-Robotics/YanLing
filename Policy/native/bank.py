"""Verify the paired replay contract before creating a training view."""

import hashlib
import json
from pathlib import Path

import numpy as np

from Video2Sim.simulation.boneseed import WEIGHTS_SHA256

WIDTH = {"chair": 130, "jug": 128, "pedal": 138}


def closing(command, measured):
    return (
        (command[..., -4:].mean(-1) >= 0.48)
        & (measured[..., -4:].mean(-1) >= 0.35)
        & (command[..., -5] >= 0.15)
        & (measured[..., -5] >= 0.15)
    )


def opening(command):
    return (command[..., -4:].mean(-1) < 0.26) | (command[..., -5] < 0.09)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_export(cfg, meta, digest, scene):
    """Check the receiving run and the exported policy contract before loading."""
    if (
        cfg["task"] not in WIDTH
        or cfg["task"] != meta["task"]
        or digest != cfg["digest"]
        or meta["digest"] != digest
        or scene != cfg["xml_sha256"]
        or meta.get("motor_profile", "boneseed") != cfg["motor_profile"]
        or type(meta["memsize"]) is not int
        or not 1 <= meta["memsize"] <= 4096
    ):
        raise ValueError("Incompatible exported policy, scene or demonstration bank")


def verify(folder, task):
    index = folder / "staging/index.json"
    bank = json.loads(index.read_text())
    if task != bank["task"] or bank["weights"] != WEIGHTS_SHA256:
        raise ValueError("Model or task mismatch")
    cases = sorted(bank["cases"], key=lambda a: a["case"])
    if [a["case"] for a in cases] != list(range(13)) or len(
        {tuple(a["offset"]) for a in cases}
    ) != 13:
        raise ValueError("Need 13 distinct matched layouts")
    if task not in {"pedal", "chair", "jug"} or bank["grasp_rule"] != (task != "chair"):
        raise ValueError("Grasp provenance audit required")
    groups = [[], []]
    records = []
    meta = None
    for case in cases:
        if case["changed_motor_frames"] < 5 or len(case["records"]) != 2:
            raise ValueError("No paired reaction")
        for i, r in enumerate(case["records"]):
            path = index.parent / r["file"]
            motor = index.parent / r["motor_path"]
            a = r["audit"]
            if (
                r["role"] != ("recovery_only" if i else "normal")
                or sha(path) != r["sha256"]
                or sha(motor) != r["motor_sha256"]
            ):
                raise ValueError("Changed artifact")
            if not (
                a["passed"] is True
                and a["steps"] == a["expected"]
                and a["steps"] > 100
                and a["stable"]
                and a["goal"]
                and 0 <= a["error"] < 1e-7
                and not a["veto"]
                and a["fault"] is bool(i)
                and a["case"] == case["case"]
            ):
                raise ValueError("Failed independent replay")
            if task == "jug":
                with np.load(motor, allow_pickle=False) as tr:
                    held = tr["held"]
                    u = tr["targets"][:, -6:]
                    measured = tr["qpos"][:-1, tr["addresses"][-6:]]
                    if bool(held.any()) == bool(i) or bool(held[-1]) == bool(i):
                        raise ValueError("Unexpected grasp state")
                    if not i:
                        capture = int(np.argmax(held))
                        ready = closing(u, measured)
                        if (
                            capture < 1
                            or not ready[capture - 1 : capture + 1].all()
                            or opening(u[capture:]).any()
                        ):
                            raise ValueError("Invalid jug closure")
                    elif (
                        u[185:192, -4:].mean() <= 0.5
                        or np.linalg.norm(tr["tips"][186:192].mean((0, 1))) <= 0.105
                    ):
                        raise ValueError("No post-close miss")
            if task == "pedal":
                with np.load(motor, allow_pickle=False) as tr:
                    held = tr["held"]
                    flex = tr["qpos"][:-1, tr["addresses"][-4:]].mean(1)
                    opened = (tr["targets"][:, -4:].mean(1) < 0.40) & (flex < 0.50)

                    expected = ~np.maximum.accumulate(opened & np.r_[False, opened[:-1]])
                    np.testing.assert_array_equal(held, expected)
                    if bool(held[-1]) != bool(i) or not held[0]:
                        raise ValueError("Wrong release or retention")
                    if i and tr["qpos"][:, 58].max() > 0.08:
                        raise ValueError("Not a locked lid")
            with np.load(path, allow_pickle=False) as z:
                if bool(z["fault"]) != bool(i) or not np.isclose(z["step_s"], 0.02):
                    raise ValueError("Bad phase or time")
                keys = [
                    "joint_addresses",
                    "finger_addresses",
                    "limits",
                    "action_offset",
                    "action_scale",
                    "desk",
                ]
                if meta is None:
                    meta = {k: z[k] for k in keys}
                for k in keys:
                    np.testing.assert_array_equal(z[k], meta[k])
                x, u = z["physical"], z["native_action"]
                if (
                    x.shape != (len(u) + 1, WIDTH[task])
                    or u.shape != (a["steps"], 41)
                    or not np.isfinite(x).all()
                    or not np.isfinite(u).all()
                    or np.any(meta["action_scale"] <= 0)
                    or len(set(meta["joint_addresses"])) != 41
                ):
                    raise ValueError("Invalid transition shape, order or values")
                with np.load(motor, allow_pickle=False) as trace:
                    addresses = trace["addresses"].tolist()
                    if len(addresses) != 41 or set(addresses) != set(meta["joint_addresses"]):
                        raise ValueError("Motor address mismatch")
                    order = [addresses.index(j) for j in meta["joint_addresses"]]
                    np.testing.assert_allclose(
                        trace["targets"][:, order],
                        u * meta["action_scale"] + meta["action_offset"],
                        atol=1e-5,
                    )
                    targets = trace["targets"][:, order]
                if not i:
                    normal = targets
                elif (
                    normal.shape != targets.shape
                    or response_frames(task, normal, targets) != case["changed_motor_frames"]
                ):
                    raise ValueError("Missing measured motor reaction")
                records.append({"physical": z["physical"], "native_action": z["native_action"]})
            if not i:
                groups[int(case["case"] in (3, 8, 12))].append(path)
    return meta, records, groups, sha(index)


def response_frames(task, normal, recovery):
    window, axes = {
        "pedal": (slice(155, 250), [22, 23, 25, 36, 37, 38, 39, 40]),
        "chair": (slice(150, 510), [15, 16, 18, 22, 23, 25]),
        "jug": (slice(204, 410), [22, 23, 25, 36, 37, 38, 39, 40]),
    }[task]
    delta = np.abs(normal[window][:, axes] - recovery[window][:, axes])
    return int((delta.max(1) > 0.03).sum())
