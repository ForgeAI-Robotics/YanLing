"""Floating G1 diagnostics for intentional low poses, grasp alignment and stopping."""

import numpy as np
from scipy.spatial.transform import Rotation


def _angles(root):
    rotation = Rotation.from_quat(root[:, [4, 5, 6, 3]]).as_matrix()
    tilt = np.degrees(np.arccos(np.clip(rotation[:, 2, 2], -1, 1)))
    heading = np.degrees(np.unwrap(np.arctan2(rotation[:, 1, 0], rotation[:, 0, 0])))
    return tilt, heading


def _first_sustained(mask, times, duration):
    start = None
    for i, active in enumerate(mask):
        if not active:
            start = None
        elif start is None:
            start = i
        if start is not None and times[i] - times[start] >= duration - 1e-9:
            return start
    return None


def _stop_check(times, ref, actual, ref_yaw, yaw, tilt):
    # Apply the stop requirement only when the source ends in a quiet, high stance.
    start = max(0, np.searchsorted(times, times[-1] - 0.6, side="right") - 1)
    span = times[-1] - times[start]
    if (
        span < 0.5
        or ref[start:, 2].min() < 0.65
        or np.linalg.norm(np.ptp(ref[start:, :3], axis=0)) > 0.04
        or np.ptp(ref_yaw[start:]) > 6
    ):
        return {"required": False}
    xy = actual[start:, :2]
    path = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
    speed = float(path / span)
    excursion = float(np.linalg.norm(xy - xy[0], axis=1).max())
    turn = float(np.ptp(yaw[start:]))
    height_error = float(np.abs(actual[start:, 2] - ref[start:, 2]).max())
    max_tilt = float(tilt[start:].max())
    return {
        "required": True,
        "duration_s": float(span),
        "mean_xy_speed_m_s": speed,
        "max_xy_excursion_m": excursion,
        "heading_range_deg": turn,
        "max_height_error_m": height_error,
        "peak_pelvis_tilt_deg": max_tilt,
        "passed": speed <= 0.12
        and excursion <= 0.06
        and turn <= 10
        and height_error <= 0.08
        and max_tilt <= 20,
    }


def assess_balance(reference, actual, times, events, impact=None):
    """Inputs are aligned floating-root poses (xyz, wxyz) at the replay clock."""
    times = np.asarray(times)
    ref_tilt, ref_yaw = _angles(reference)
    tilt, yaw = _angles(actual)
    # Require both an absolute drop and a departure from the intended low posture.
    low = actual[:, 2] < np.minimum(0.52, reference[:, 2] - 0.14)
    tilted = tilt > np.maximum(41.41, ref_tilt + 15)
    failures = {
        "height_loss": _first_sustained(low, times, 0.10),
        "excess_tilt": _first_sustained(tilted, times, 0.10),
        "collapse": _first_sustained((actual[:, 2] < 0.22) | (tilt > 70), times, 0),
    }
    if impact is not None:
        failures["body_floor_contact"] = impact["frame"]
    first = min((i for i in failures.values() if i is not None), default=None)
    err = np.linalg.norm(actual[:, :2] - reference[:, :2], axis=1)
    angle = (yaw - ref_yaw + 180) % 360 - 180
    alignment = []
    for event in events:
        if event.get("kind", "grasp") in ("grasp", "carry") and event["effector"].endswith("hand"):
            i = int(event["start_frame"])
            alignment.append(
                {
                    "frame": i,
                    "effector": event["effector"],
                    "pelvis_xy_error_m": float(err[i]),
                    "heading_error_deg": float(angle[i]),
                }
            )
    return {
        "fall_frame": first,
        "fall_reasons": [k for k, v in failures.items() if v is not None and v == first],
        "body_floor_contact": impact,
        "min_pelvis_height_m": float(actual[:, 2].min()),
        "max_pelvis_tilt_deg": float(tilt.max()),
        "grasp_alignment": alignment,
        "end_xy_error_m": float(err[-1]),
        "terminal_stance": _stop_check(times, reference, actual, ref_yaw, yaw, tilt),
    }


def floor_impact_pairs(model, pelvis):
    """Exclude intentional foot and knee support. Inspect active floor contacts only."""
    import mujoco

    floor = [
        i
        for i in range(model.ngeom)
        if model.geom_bodyid[i] == 0
        and (
            model.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE
            or model.geom(i).name in {"ground", "floor", "portable_floor"}
        )
    ]
    pairs = {}
    for i, body in enumerate(model.geom_bodyid):
        name = model.body(body).name
        if model.body_rootid[body] != pelvis or not name.startswith(
            ("pelvis", "torso", "head", "waist", "left_hip", "right_hip")
        ):
            continue
        for j in floor:
            pairs[i, j] = pairs[j, i] = name
    return pairs
