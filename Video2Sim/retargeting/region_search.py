"""Additional geometry proposals and replay feedback for tabletop grasps."""

from copy import deepcopy

import numpy as np

from . import mesh_grasp, wrench
from .release_clearance import withdraw


def profiles():
    """Cover both thumb directions before trying additional surface patches."""
    modes = (
        # pitch, preload, balanced, number of fingers, reverse
        (0.255, 0.00245, True, 2, False),
        (0.30, 0.00255, True, 2, True),
        (0.31, 0.0029, False, 3, False),
        (0.18, 0.0028, True, 1, True),
        (0.22, 0.0023, False, 2, True),
        (0.12, 0.0023, True, 3, False),
    )
    schedule = [(0, i) for i in range(4)] + [(1, 0), (1, 1), (0, 4), (0, 5)]
    schedule += [(i, j) for i in range(2, 6) for j in (0, 1)]
    schedule += [(i, j) for i in (1, 2) for j in (2, 3, 4, 5)]
    for region, mode in schedule:
        pitch, preload, balanced, count, reverse = modes[mode]
        yield {
            "approach": "overhand",
            "yaw_rad": 0.0,
            "shift_x_m": 0.0,
            "pitch_rad": pitch,
            "preload": preload,
            "deep": True,
            "balanced": balanced,
            "region": region,
            "finger_count": count,
            "reverse": reverse,
        }
    for i, mode in enumerate([0, 1, 2, 3, 0, 1, 0, 1]):
        pitch, preload, balanced, count, reverse = modes[mode]
        profile = {
            "approach": "overhand",
            "yaw_rad": 0.0,
            "shift_x_m": 0.0,
            "pitch_rad": pitch,
            "preload": preload,
            "deep": True,
            "balanced": balanced,
            "reverse": reverse,
            "alternative": "side",
        }
        if i < 4:
            profile.update(region=0, finger_count=count)
        else:
            profile.update(balanced=i < 6)
        yield profile


def load_deficit(model, pose, times, lift, address):
    """Estimate peak load support only for ranking. Dynamic replay decides."""
    import mujoco as mj

    body = lift["target_body"]
    side = lift["effector"].split("_")[0]
    poses = pose[:, address : address + 7]
    loads, length = wrench.object_load(model, body, poses, times)
    peak = int(poses[:, 2].argmax())
    data = mj.MjData(model)
    data.qpos[:] = pose[peak]
    mj.mj_forward(model, data)
    pts, normals, coeff, _, _ = wrench.grasp_manifold(model, data, body, side)
    if len(pts) < 2:
        return 1.0
    return float(wrench.load_support(pts, normals, coeff, loads[[peak]], length)[0][0])


def proposals(model, q, times, events, lifts, address, budget, attempts):
    """Fit and rank in pairs to avoid solving the entire search before replay."""
    pending = []
    for index, profile in enumerate(list(profiles())[:budget], 13):
        trial_events, grip = deepcopy((events, lifts))
        final = grip[-1]
        final["overhand_pinch"] = True
        if "tabletop_support" not in final:
            final["tabletop_support"] = final["tabletop_release"]["destination"]
        entry = {"index": index, "profile": profile}
        attempts.append(entry)
        try:
            pose, report = mesh_grasp.calibrate(model, q, times, trial_events, grip, profile)
            entry["load_deficit"] = load_deficit(model, pose, times, grip[0], address)
            pending.append((entry, pose, report, trial_events, grip))
        except ValueError as exc:
            entry["infeasible"] = str(exc)
        if len(pending) == 2:
            yield from sorted(pending, key=lambda item: item[0]["load_deficit"])
            pending.clear()
    yield from pending


def refinements(model, times, address, feedback, attempts, budget):
    """Correct release clearance and small registration errors on promising replays."""
    seeds = sorted(feedback, key=lambda x: x[0], reverse=True)
    index = 45
    for variant, dx, dy in [
        (0, 0, 0),
        (1, 0, 0),
        (2, 0, 0),
        (3, 0, 0),
        (None, 1, 0),
        (None, -1, 0),
        (None, 0, 1),
        (None, 0, -1),
        (None, 2, 0),
        (None, -2, 0),
        (None, 0, 2),
        (None, 0, -2),
    ]:
        for _, candidate in seeds[:2]:
            if index >= 45 + budget:
                return
            previous, detail, trial_events, grip, physics, source = candidate
            if min(x["rise_m"] for x in physics["tabletop_return"]["lifts"]) < 0.015:
                continue
            shift = np.array([dx, dy]) * 0.0012
            desc = {"parent": source, "withdraw": variant, "adjustment_m": shift.tolist()}
            entry = dict(index=index, **desc)
            index += 1
            attempts.append(entry)
            try:
                pose = (
                    previous.copy()
                    if variant is None
                    else withdraw(model, previous, times, grip, physics, variant)
                )
                pose[:, address : address + 2] += shift
                fit = dict(detail["mesh_grasp"], feedback=desc)
                fit["seed_fit"] = {
                    k: fit.pop(k)
                    for k in ("object_in_palm_m", "pad_residuals_m", "motor_targets_rad")
                    if k in fit
                }
                fit["initial_center_m"] = pose[0, address : address + 3].tolist()
                fit["shift_x_m"] += float(shift[0])
                fit["shift_y_m"] += float(shift[1])
                pose, report = mesh_grasp.diagnose(
                    model,
                    pose,
                    times,
                    trial_events,
                    grip,
                    fit,
                    dict(detail["idle_arm_clearance"], stage="before_feedback"),
                )
            except ValueError as exc:
                entry["infeasible"] = str(exc)
                continue
            yield entry, pose, report, trial_events, grip


def relax_targets(model, pose, measured, side, amount):
    """Move O6 drives toward achieved angles. Never copy object or base states."""
    from scipy.ndimage import gaussian_filter1d

    if not 0 < amount <= 0.6:
        raise ValueError("Invalid finger feedback weight")
    motors = mesh_grasp._motors(model, side)
    cols = model.jnt_qposadr[motors]
    error = gaussian_filter1d(measured[:, cols] - pose[:, cols], 0.85, axis=0)
    corrected = pose.copy()
    values = pose[:, cols] + amount * error
    mesh_grasp._couple(model, corrected, motors, np.clip(values, *model.jnt_range[motors].T))
    return corrected


def tracking_feedback(model, times, traces, attempts, budget, output):
    """Retry high-contact grasps using their own physical tracking error."""
    index = 69
    ranked = sorted(traces, key=lambda x: x[0], reverse=True)[:3]
    for weight in (0.17, 0.35, 0.06, 0.58):
        for _, candidate in ranked:
            if index >= 69 + budget:
                return
            previous, detail, events, grip, _, source = candidate
            with np.load(output / str(source) / "trajectory.npz", allow_pickle=False) as trace:
                side = grip[0]["effector"].split("_")[0]
                pose = relax_targets(model, previous, trace["qpos"], side, weight)
            entry = {"index": index, "parent": source, "tracking_weight": weight}
            index += 1
            attempts.append(entry)
            fit = dict(detail["mesh_grasp"], tracking_feedback=entry.copy())
            if "seed_fit" not in fit:
                fit["seed_fit"] = {
                    k: fit.pop(k)
                    for k in ("object_in_palm_m", "pad_residuals_m", "motor_targets_rad")
                    if k in fit
                }
            pose, report = mesh_grasp.diagnose(
                model,
                pose,
                times,
                events,
                grip,
                fit,
                dict(detail["idle_arm_clearance"], stage="before_feedback"),
            )
            yield entry, pose, report, events, grip
