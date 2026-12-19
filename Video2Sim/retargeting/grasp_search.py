"""Bounded physical selection for an evidence-backed tabletop grasp."""

from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from ..contracts import write_json
from ..simulation import constraints
from . import mesh_grasp, region_search
from .grip_feedback import correction


def _profiles(settings):
    yield settings
    # Keep both the registered and wrist-derived placement in the search.
    base = dict(settings, approach="overhand", yaw_rad=0.0, shift_x_m=0.0)
    yield dict(base, pitch_rad=0.26, preload=0.0021)
    yield dict(base, approach="lateral", pitch_rad=0.1, preload=0.0027)
    deep = dict(base, deep=True, preload=0.0028)
    wrist = deep.copy()
    del wrist["shift_x_m"]
    yield dict(wrist, pitch_rad=0.255)
    yield dict(deep, pitch_rad=0.15)
    for reverse in (False, True):
        for alternative in (False, True):
            yield dict(
                deep,
                preload=0.0025,
                balanced=True,
                reverse=reverse,
                alternative=alternative,
                pitch_rad=0.34 if reverse else 0.24,
            )


def _screen(scene, output, q, times, events, address, cache=None):
    # The nominal object path is a visualization aid only.
    target = q.copy()
    target[:, address : address + 7] = q[0, address : address + 7]
    report, states = constraints.rollout(
        scene, target, times, deepcopy(events), output, _tracking_cache=cache
    )
    if (
        report["active_object_state_writes"]
        or report["object_welds_added"]
        or not report["free_mechanisms"]
    ):
        raise ValueError("Tabletop search requires a free object")
    rise = states[:, address + 2] - states[0, address + 2]
    labels, count = label(rise > 0.025)
    peaks = [int(np.argmax(np.where(labels == i, rise, -np.inf))) for i in range(1, count + 1)]
    expected = sorted(item["peak_frame"] for item in report["tabletop_return"]["lifts"])
    return report, bool(report["passed"] and peaks == expected), peaks


def _rank(physics):
    table = physics["tabletop_return"]
    opposition = min(item["opposed_fraction"] for item in table["lifts"])
    rise = max(item["rise_m"] for item in table["lifts"])
    penetration_mm = physics["max_robot_penetration_m"] * 1000
    return (
        opposition
        + 0.3 * min(1, rise / 0.03)
        - min(0.35, table["final_tilt_deg"] / 160)
        - 0.04 * max(0, penetration_mm - 9)
    )


def select_grasp(model, q, times, events, lifts, settings, scene, output):
    """Stop at the first verified lift sequence. Never rewrite source annotations."""
    budget = settings.get("search_attempts", 13)
    if type(budget) is not int or not 1 <= budget <= 13:
        raise ValueError("search_attempts must be an integer in [1, 13]")
    extended = "search_attempts" not in settings
    regions = settings.get("region_attempts", 32 if extended else 0)
    retries = settings.get("refinement_attempts", 24 if extended else 0)
    tracking = settings.get("tracking_attempts", 12 if extended else 0)
    for name, count, maximum in (
        ("tracking_attempts", tracking, 12),
        ("region_attempts", regions, 32),
        ("refinement_attempts", retries, 24),
    ):
        if type(count) is not int or not 0 <= count <= maximum:
            raise ValueError(f"{name} must be an integer in [0, {maximum}]")
    if (
        budget == 1
        or "shift_x_m" in settings
        or "approach" in settings
        or settings.get("pitch_rad") is not None
        or settings.get("yaw_rad") != -0.06
    ):
        return mesh_grasp.calibrate(model, q, times, events, lifts, settings)

    root = model.body_weldid[lifts[0]["target_body"]]
    address = model.jnt_qposadr[model.body_jntadr[root]]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cache = {}
    attempts = []
    first = selected = None
    feedback = []
    traces = []

    def remember(candidate):
        if not tracking:
            return
        physical = candidate[-2]
        table = physical["tabletop_return"]
        if all(x["opposed_fraction"] >= 0.6 and x["rise_m"] > 0.02 for x in table["lifts"]):
            score = (
                _rank(physical)
                + float(table["passed"])
                + 0.15 * (table["detachment_frame"] is not None)
            )
            traces.append((score, candidate))

    profiles = list(_profiles(settings))
    for index in range(budget):
        if index < len(profiles):
            profile = profiles[index]
            trial_events, grip = deepcopy((events, lifts))
            if profile.get("approach") == "overhand":
                final = grip[-1]
                final["overhand_pinch"] = True
                if "tabletop_support" not in final:
                    final["tabletop_support"] = final["tabletop_release"]["destination"]
            elif profile.get("approach") == "lateral":
                grip[-1].pop("overhand_pinch", None)
            description = {"profile": profile}
            try:
                pose, report = mesh_grasp.calibrate(model, q, times, trial_events, grip, profile)
            except ValueError as exc:
                attempts.append(dict(description, index=index, infeasible=str(exc)))
                continue
        else:
            rank, variant = [(0, 0), (0, 1), (1, 0), (0, 2)][index - len(profiles)]
            if rank >= len(feedback):
                continue
            parent = sorted(feedback, key=lambda item: item[0], reverse=True)[rank][1]
            previous, detail, trial_events, grip, physics, source = parent
            description = {"parent": source, "variant": variant}
            pose = correction(model, previous, times, grip, physics, variant=variant)
            fit = dict(detail["mesh_grasp"], feedback=description)
            # These values describe the seed solve, before feedback on the wrist and fingers.
            fit["seed_fit"] = {
                key: fit.pop(key)
                for key in ("object_in_palm_m", "pad_residuals_m", "motor_targets_rad")
                if key in fit
            }
            pose, report = mesh_grasp.diagnose(
                model,
                pose,
                times,
                trial_events,
                grip,
                fit,
                dict(detail["idle_arm_clearance"], stage="before_feedback"),
            )
        folder = output / str(index)
        try:
            physics, ok, peaks = _screen(scene, folder, pose, times, trial_events, address, cache)
        except FloatingPointError as exc:
            attempts.append(dict(description, index=index, simulation_error=str(exc)))
            continue
        attempts.append(dict(description, index=index, passed=ok, peak_frames=peaks))
        candidate = pose, report, trial_events, grip, physics, index
        if first is None:
            first = candidate
        if ok:
            selected = candidate
            break
        remember(candidate)
        if index < len(profiles) and profile.get("approach") == "overhand":
            feedback.append((_rank(physics), candidate))
    if selected is None and first is not None:
        for candidates in (
            region_search.proposals(model, q, times, events, lifts, address, regions, attempts),
            region_search.refinements(model, times, address, feedback, attempts, retries),
            region_search.tracking_feedback(model, times, traces, attempts, tracking, output),
        ):
            for entry, pose, report, trial_events, grip in candidates:
                index = entry["index"]
                try:
                    physics, ok, peaks = _screen(
                        scene, output / str(index), pose, times, trial_events, address, cache
                    )
                except FloatingPointError as exc:
                    entry["simulation_error"] = str(exc)
                    continue
                entry.update(passed=ok, peak_frames=peaks)
                candidate = pose, report, trial_events, grip, physics, index
                if ok:
                    selected = candidate
                    break
                if "tracking_weight" not in entry:
                    remember(candidate)
                if "profile" in entry:
                    feedback.append((_rank(physics), candidate))
            if selected is not None:
                break
    summary = {"attempts": attempts, "accepted": selected[-1] if selected else None}
    write_json(output / "selection.json", summary)
    if first is None:
        raise ValueError("No feasible tabletop grasp. See grasp_search/selection.json")
    # Preserve the first feasible proposal for downstream diagnostics on failure.
    pose, report, _, grip, _, _ = selected or first
    final = lifts[-1]
    final.pop("overhand_pinch", None)
    for key in ("overhand_pinch", "tabletop_support"):
        if key in grip[-1]:
            final[key] = grip[-1][key]
    report["mesh_grasp"]["search"] = summary
    return pose, report
