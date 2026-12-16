"""Fit body commands to the independent controller's measured tracking error."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..contracts import write_json
from ..simulation.constraints import rollout
from ..simulation.g1 import JOINT_NAMES


def contact_window(times, events):
    """Blend corrections in and out around the source contact intervals."""
    weight = np.zeros(len(times))
    for event in events:
        if event.get("point_local_m") is None:
            continue
        start = times[min(event["start_frame"], len(times) - 1)]
        end = times[min(event["end_frame"], len(times) - 1)]
        ramp = np.clip(np.minimum((times - start + 0.50) / 0.20, (end + 0.35 - times) / 0.20), 0, 1)
        weight = np.maximum(weight, ramp)
    weight[0] = 0.0
    return weight


def replay_score(report):
    checks = report["contact_point_checks"]
    return (
        report["fall_frame"] is None,
        report["passed"],
        sum(c["passed"] for c in checks if c["kind"] == "press"),
        report["mechanism_passed"],
        report["acceptance_checks"].get("foot_cleared_unloaded_surface", True),
        sum(c["passed"] for c in checks),
        sum(c["loaded_contact_fraction"] for c in checks),
        -report["motor_tracking"]["body_joint_rmse_rad"],
    )


def press_joint_correction(model, poses, times, events, checks):
    """Compute bounded motor-reference changes from missed physical tread contacts."""
    import mujoco

    from .contacts import EFFECTORS

    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    result = np.zeros((len(poses), len(JOINT_NAMES)))
    failed = {c["event_id"] for c in checks if c["kind"] == "press" and not c["passed"]}
    jac = np.empty((3, model.nv))
    for event in events:
        if event.get("event_id") not in failed or not event["effector"].endswith("_foot"):
            continue
        body = model.body(EFFECTORS[event["effector"]][0]).id
        part = event["target_body"]
        tread = np.flatnonzero(
            (model.geom_bodyid == part)
            & (model.geom_contype != 0)
            & (model.geom_type == mujoco.mjtGeom.mjGEOM_BOX)
        )
        sole = np.flatnonzero(
            (model.geom_bodyid == body)
            & (model.geom_contype != 0)
            & (model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
        )
        if len(tread) != 1 or not len(sole):
            continue
        sole = sole[model.geom_pos[sole, 0] >= model.geom_pos[sole, 0].max() - 0.025]
        data.qpos[:] = model.qpos0
        mujoco.mj_kinematics(model, data)
        geom = tread[0]
        closed = data.geom_xpos[geom] + data.geom_xmat[geom, [2, 5, 8]] * model.geom_size[geom, 2]
        side = event["effector"].split("_")[0]
        columns = [
            i
            for i, name in enumerate(JOINT_NAMES)
            if name.startswith(side + "_")
            and any(term in name for term in ("hip", "knee", "ankle"))
        ]
        dofs = [model.joint(JOINT_NAMES[i]).dofadr[0] for i in columns]
        start = times[min(event["start_frame"], len(times) - 1)]
        stop = times[min(event["end_frame"], len(times) - 1)]
        last = min(len(poses), len(times))
        for i in np.flatnonzero((times[:last] >= start - 0.66) & (times[:last] <= stop + 0.14)):
            data.qpos[:] = poses[i]
            mujoco.mj_kinematics(model, data)
            toe = data.geom_xpos[sole].mean(0)
            toe[2] -= model.geom_size[sole, 0].mean()
            target = closed.copy()
            # Raise through the approach. Lower only after the projected toe
            # arrives at the tread instead of driving it into the front edge.
            offset = closed[:2] - toe[:2]
            raised = np.clip(
                max((start - times[i]) / 0.23, (np.linalg.norm(offset) - 0.035) / 0.065), 0.0, 1.0
            )
            target[2] += -0.038 + 0.087 * raised
            delta = target - toe
            delta *= min(1.0, 0.14 / max(np.linalg.norm(delta), 1e-9))
            mujoco.mj_comPos(model, data)
            mujoco.mj_jac(model, data, jac, None, toe, body)
            leg = jac[:, dofs]
            update = leg.T @ np.linalg.solve(leg @ leg.T + 0.025 * np.eye(3), delta)
            gain = np.clip(
                min((times[i] - start + 0.66) / 0.22, (stop + 0.14 - times[i]) / 0.18), 0.0, 1.0
            )
            result[i, columns] += gain * np.clip(update, -0.54, 0.54)
    return gaussian_filter1d(result, sigma=1.0, axis=0)


def fit(scene, model, reference, times, events, policy, profile, output):
    weight = contact_window(times, events)
    if not weight.any():
        return reference
    joints = model.jnt_qposadr[[model.joint(name).id for name in JOINT_NAMES]]
    limits = np.array([model.joint(name).range for name in JOINT_NAMES])
    desired = reference[:, joints]
    command = reference.copy()
    attempts = []
    best = None
    baseline_error = None
    best_states = None
    for gain in (0.0, 0.8, 1.2, 1.5, 1.8, 2.0, 2.1):
        if gain > 1.8:
            failures = attempts[best[2]]["contact_checks"]
            correction = press_joint_correction(model, best_states, times, events, failures)
            if not correction.any():
                break
            command = best[1].copy()
            command[:, joints] = np.clip(command[:, joints] + (0.8 if gain == 2.0 else 1.15) * correction, *limits.T)
        elif gain:
            command[:, joints] = np.clip(
                desired + np.clip(gain * weight[:, None] * baseline_error, -0.52, 0.52), *limits.T
            )
        report, states = rollout(
            scene,
            command,
            times,
            events,
            output / f"attempt_{len(attempts):02d}",
            motor_policy=policy,
            motor_control=profile,
        )
        checks = report["contact_point_checks"]
        score = replay_score(report)
        attempts.append(
            {
                "gain": gain,
                "contact_checks": checks,
                "fall_frame": report["fall_frame"],
                "mechanisms": report["mechanism_results"],
                "score": list(score),
            }
        )
        if best is None or score > best[0]:
            best = score, command.copy(), len(attempts) - 1
            best_states = states
        if (
            report["fall_frame"] is None
            and all(c["passed"] for c in checks)
            and report["acceptance_checks"].get("foot_cleared_unloaded_surface", True)
            and report["mechanism_passed"]
        ):
            break
        if not gain:
            baseline_error = gaussian_filter1d(desired - states[:, joints], sigma=1, axis=0)
    write_json(output / "selection.json", {"attempts": attempts, "selected": best[2]})
    return best[1]
