"""Task events on complete 50 Hz interaction policy rollouts."""

import numpy as np


def grasp_start(event, steps):
    """Map the 30 Hz annotated grasp to the 50 Hz motor clock, as in StanceReplay."""
    first = round(event["start_frame"] * 5 / 3)
    if event["kind"] != "grasp" or not 0 <= first < steps:
        raise ValueError("Invalid grasp interval")
    return first


def score(task, state, contacts, target, first, complete):
    """Contacts are right digit count, right index tip, other robot links and left hand."""
    tail = state[-15:]
    standing = bool(
        complete
        and np.all(
            (tail[:, 2] >= 0.60)
            & (1 - 2 * np.sum(tail[:, 4:6] ** 2, axis=1) >= 0.94)
            & (np.linalg.norm(tail[:, 36:39], axis=1) < 0.25)
            & (np.linalg.norm(tail[:, 39:42], axis=1) < 0.55)
        )
    )
    veto = []
    if not complete:
        veto.append("truncated")
    if not standing:
        veto.append("terminal_stand")
    right, index, other, left = contacts.T
    obj = state[:, -13:]
    if task == "panel":
        travel = state[:, 78]
        down = np.flatnonzero(travel > 0.0035)
        goal = bool(
            len(down)
            and 80 <= down[0] <= 114
            and down[-1] < 150
            and np.all(np.diff(down) == 1)
            and np.abs(travel[165:]).max() < 0.0004
        )
        if not index.any() or other.any():
            veto.append("index")
        if travel.max() > 0.00745:
            veto.append("travel")
        metrics = {"peak_m": float(travel.max()), "press_frames": len(down)}
    elif task == "bag":
        h = obj[:, 2] - target[0, 2]
        goal = bool(
            np.max(np.abs(h[:105])) < 0.012 and h[145:].min() > 0.015 and h[-100:].min() > 0.15
        )
        loaded = float((right[first:] > 0).mean())
        multi = float((right[first:] >= 2).mean())
        # Independent O6 hand drives are stored before the follower joints.
        flexion = float(state[120:, 90:94].min())
        if loaded < 0.98 or multi < 0.8 or flexion <= 1.16:
            veto.append("grip")
        metrics = {
            "lift_m": float(h[-1]),
            "contact": loaded,
            "multi": multi,
            "min_flexion_rad": flexion,
            "grasp_start": first,
        }
    elif task == "jug":
        tilt = np.degrees(
            np.arccos(np.clip(1 - 2 * np.sum(obj[-15:, 4:6] ** 2, axis=1), -1, 1))
        ).min()
        error = np.linalg.norm(obj[-1, :3] - target[-1, :3])
        goal = bool(tilt >= 60 and error <= 0.05)
        dual = (left > 0) & (right > 0)
        if not dual[-15:].all():
            veto.append("cradle")
        metrics = {
            "delivery_error_m": float(error),
            "min_tilt_deg": float(tilt),
            "dual_frames": int(dual.sum()),
        }
    else:
        raise ValueError(task)
    if task == "panel":
        contact_ok = bool(index.any() and not other.any())
        progress_ok = bool(len(down))
    elif task == "bag":
        contact_ok = bool(loaded >= 0.98 and multi >= 0.8)
        progress_ok = bool(h[145:].min() > 0.015)
    else:
        contact_ok = bool(dual[-15:].all())
        progress_ok = bool(contact_ok and tilt >= 60)
    return dict(
        goal=goal,
        veto=veto,
        passed=goal and not veto,
        contact_ok=contact_ok,
        progress_ok=progress_ok,
        **metrics,
    )
