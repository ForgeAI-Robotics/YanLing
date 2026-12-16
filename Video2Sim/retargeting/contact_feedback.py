"""Adapt human command landmarks from discrepancies in an integrated motor replay."""

import numpy as np

from ..simulation.g1 import rotation


def proposals(report, limit):
    adjustments = []
    for obj in report["infeasible_objects"]:
        rows = [e for e in report["events"] if e["object"] == obj]
        if any("point_world_m" not in e for e in rows):
            continue
        offsets = np.array([np.subtract(e["point_world_m"], e["target_world_m"]) for e in rows])
        # Preserve the landing if possible and bring the other landmarks into reach
        # of the same rigid object translation.
        index = next((i for i, e in enumerate(rows) if e["kind"] == "press"), 0)
        xy = offsets[index, :2].copy()
        xy *= min(1, limit / max(np.linalg.norm(xy), 1e-9))
        for e, offset in zip(rows, offsets, strict=True):
            delta = np.r_[xy - offset[:2], 0.0]
            if e["status"] == "no_descending_crossing":
                if e["peak_above_surface_m"] > 0:
                    continue
                delta[2] = 0.04 - e["peak_above_surface_m"]
            elif e["status"] == "opening_below_rim":
                delta[2] = 0.03 - offset[2]
            if np.linalg.norm(delta) > 0.001:
                adjustments.append(
                    {
                        "event": e["event"],
                        "effector": e["effector"],
                        "time_s": e["time_s"],
                        "height_deficit_m": max(0, -e.get("peak_above_surface_m", 0)),
                        "delta_world_m": delta.tolist(),
                    }
                )
    return adjustments


def adjust_commands(source, ticks, adjustments):
    offsets = {}
    for a in adjustments:
        effector = a["effector"]
        left = effector.startswith("left_")
        if effector.endswith("_foot"):
            joints, gains = ((4, 7, 10) if left else (5, 8, 11)), (0.3, 1, 1)
        else:
            joints, gains = ((18, 20, 22) if left else (19, 21, 23)), (0.45, 1, 1)
        width = a.get("width_s", 0.32)
        phase = np.clip(1 - np.abs(ticks - a["time_s"]) / width, 0, 1)
        delta = phase[:, None] ** 2 * (3 - 2 * phase[:, None]) * np.asarray(a["delta_world_m"])
        if a.get("knee_forward_m"):
            # SONIC receives the knee-forward configuration of a flexed swing leg.
            # Raising all three landmarks vertically would shorten the thigh.
            forward = rotation(source["orientation"]).apply(
                np.tile([1.0, 0.0, 0.0], (len(ticks), 1))
            )
            offsets[joints[0]] = offsets.get(joints[0], 0) + (
                forward * phase[:, None] ** 2 * (3 - 2 * phase[:, None]) * a["knee_forward_m"]
            )
        for joint, gain in zip(joints, gains, strict=True):
            offsets[joint] = offsets.get(joint, 0) + gain * delta
    for joint, world in offsets.items():
        cap = (
            0.30
            if any(a.get("knee_forward_m") for a in adjustments) and joint in (4, 5, 7, 8, 10, 11)
            else 0.16
        )
        world *= np.minimum(1, cap / np.maximum(np.linalg.norm(world, axis=1), 1e-9))[:, None]
        source["joints"][:, joint] += rotation(source["orientation"]).inv().apply(world)


def correct_sweep(measure, replay, baseline, complete, limit):
    shifts, report = measure(*baseline)
    trials = [{"complete": complete, "measurement": report, "adjustments": []}]
    selected = 0
    hints = proposals(report, limit) if complete else []
    if hints:
        profiles = [
            (1, 1, 0.32),
            (1, 2, 0.32),
            (0.35, 3, 0.32),
            (0, 3.5, 0.32),
            (1.5, 3, 0.32),
            (0.55, 0.55, 0.32),
        ]
        if any(h.get("height_deficit_m", 0) > 0.035 for h in hints):
            profiles = [
                (0.35, 2.0, 0.50),
                (0, 2.6, 0.58),
                (0.65, 2.8, 0.40),
                (0.8, 2.4, 0.66),
                (0, 3.2, 0.42),
            ] + profiles
        for planar, vertical, width in profiles:
            gain = np.array([planar, planar, vertical])
            changes = [
                {**h, "delta_world_m": (gain * np.array(h["delta_world_m"])).tolist()}
                for h in hints
            ]
            for change in changes:
                if width != 0.32 and change["effector"].endswith("_foot"):
                    change.update(
                        width_s=width, knee_forward_m=min(0.22, change["height_deficit_m"] * 2)
                    )
            states, ticks, finished = replay(changes, len(trials))
            candidate, measured = measure(states, ticks)
            trials.append({"complete": finished, "measurement": measured, "adjustments": changes})
            if finished and set(measured["infeasible_objects"]) < set(report["infeasible_objects"]):
                shifts, report, selected = candidate, measured, len(trials) - 1
                if not report["infeasible_objects"]:
                    break
    return (
        shifts,
        {**report, "complete": complete, "selected_trial": selected, "trials": trials},
        trials[selected]["adjustments"],
    )


def align_swing_to_contact(changes, events, times):
    """Delay an early swing peak after independent replay misses an elevated tread."""
    starts = {
        e.get("event_id"): float(times[min(e["start_frame"], len(times) - 1)])
        for e in events
        if e.get("kind") == "press"
    }
    updated = []
    for change in changes:
        row = change.copy()
        if row.get("height_deficit_m", 0) > 0.035 and row["event"] in starts:
            row["time_s"] = max(row["time_s"], starts[row["event"]] - 0.29)
            row["width_s"] = max(row.get("width_s", 0.32), 0.62)
        updated.append(row)
    return updated


def measured_press_adjustments(report, failed_events, translations=None, limb_xy=None):
    """Track the tread horizontally before descent and lift through the measured approach."""
    changes = []
    for row in report["events"]:
        if row["kind"] == "release":
            planar = (limb_xy or {}).get(row["event"])
            if planar is not None and np.linalg.norm(planar) >= 0.005:
                changes.append(
                    {
                        "event": row["event"],
                        "effector": row["effector"],
                        "time_s": row["time_s"],
                        "delta_world_m": [*planar, 0.0],
                        "width_s": 0.35,
                    }
                )
            continue
        if row["event"] not in failed_events:
            continue
        height = row.get("approach_peak_above_surface_m")
        point = row.get("point_world_m")
        if height is None or point is None:
            continue
        shift = (translations or {}).get(row["object"], (0.0, 0.0))
        planar = np.asarray(
            (limb_xy or {}).get(
                row["event"], np.asarray(row["target_world_m"][:2]) + shift - point[:2]
            )
        )
        if row["event"] not in (limb_xy or {}):
            planar *= min(1.0, 0.12 / max(np.linalg.norm(planar), 1e-9))
        clearance = max(0.0, 0.025 - height)
        if np.linalg.norm(planar) < 0.005 and clearance < 0.005:
            continue
        changes.append(
            {
                "event": row["event"],
                "effector": row["effector"],
                "time_s": row["approach_peak_time_s"],
                "delta_world_m": [*planar.tolist(), min(0.23, clearance * 2.2)],
                "knee_forward_m": min(clearance * 1.5, 0.18),
                "width_s": 0.42,
            }
        )
    return changes
