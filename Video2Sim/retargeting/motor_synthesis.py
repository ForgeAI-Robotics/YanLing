"""Synthesize a free-base motor trajectory from human observations and contact measurements."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ..contracts import write_json
from ..simulation.contact_audit import ContactAudit
from ..simulation.g1 import CONTROL_HZ, JOINT_NAMES, MotorReplay, rotation
from ..simulation.leg_quality import oscillation_deg
from ..simulation.o6 import PositionControl
from .contacts import EFFECTORS
from .human_motor import human_commands, quat
from .human_prior import tracking_cost, tracking_metrics


def wrist_feedback(model, reference, times, ticks, events, trajectory):
    """Measure reference-to-executed palm error during source hand interactions."""
    data = mujoco.MjData(model)
    result = {}
    for side in ("left", "right"):
        active = np.zeros(len(ticks))
        for event in events:
            if event["effector"] != side + "_hand":
                continue
            begin = times[min(event["start_frame"], len(times) - 1)]
            end = times[min(event["end_frame"], len(times) - 1)]
            phase = np.clip(
                np.minimum((ticks - begin + 0.25) / 0.25, (end + 0.35 - ticks) / 0.35), 0, 1
            )
            active = np.maximum(active, phase**2 * (3 - 2 * phase))
        if not active.any():
            continue
        link = model.body(EFFECTORS[side + "_hand"][0]).id

        def palm_path(poses, link=link):
            positions = []
            for pose in poses:
                data.qpos[:] = pose
                mujoco.mj_kinematics(model, data)
                positions.append(data.xpos[link].copy())
            return np.array(positions)

        observed = palm_path(reference)
        executed = palm_path(trajectory)
        stop = len(executed)
        desired = np.column_stack([np.interp(ticks[:stop], times, axis) for axis in observed.T])
        delta = np.zeros((len(ticks), 3))
        delta[:stop] = np.clip(desired - executed, -0.17, 0.17) * active[:stop, None]
        result[side] = delta
    return result


def register_initial_grasps(model, initial, events):
    """Register a source-observed free-object contact once, before integration."""
    data = mujoco.MjData(model)
    data.qpos[:] = initial
    mujoco.mj_kinematics(model, data)
    corrections = {}
    for e in events:
        if (
            e.get("kind") != "grasp"
            or e["start_frame"] != 0
            or e.get("point_local_m") is None
            or e["effector"] not in ("left_hand", "right_hand")
        ):
            continue
        part = e["target_body"]
        root = model.body_rootid[part]
        joint = model.body_jntadr[root]
        if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        link, offset = EFFECTORS[e["effector"]]
        palm = model.body(link).id
        target = data.xpos[part] + data.xmat[part].reshape(3, 3) @ e["point_local_m"]
        actual = data.xpos[palm] + data.xmat[palm].reshape(3, 3) @ offset
        corrections.setdefault(joint, []).append(actual - target)
    shifts = {}
    for joint, observations in corrections.items():
        delta = np.mean(observations, axis=0)
        delta *= min(1, 0.10 / max(np.linalg.norm(delta), 1e-12))
        address = model.jnt_qposadr[joint]
        initial[address : address + 3] += delta
        shifts[model.joint(joint).name] = delta.tolist()
    return shifts


def registered_stance(model, reference, ankle_xy, yaw, defaults):
    """Place the nominal motor stance on both observed ankle supports."""
    root = model.jnt_qposadr[model.body("pelvis").jntadr[0]]
    initial = reference.copy()
    initial[[model.joint(n).qposadr[0] for n in JOINT_NAMES]] = defaults
    initial[root + 3 : root + 7] = quat(Rotation.from_euler("z", yaw))
    data = mujoco.MjData(model)
    data.qpos[:] = initial
    mujoco.mj_kinematics(model, data)
    feet = [model.body(s + "_ankle_roll_link").id for s in ("left", "right")]
    pads = (
        np.isin(model.geom_bodyid, feet)
        & (model.geom_contype > 0)
        & (model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
    )
    if not pads.any():
        raise ValueError("Missing G1 sole collision spheres")
    initial[root : root + 2] += ankle_xy - data.xpos[feet, :2].mean(axis=0)
    initial[root + 2] += 0.002 - np.min(data.geom_xpos[pads, 2] - model.geom_size[pads, 0])
    return initial


def synthesize(
    model,
    reference,
    times,
    motion,
    template,
    events,
    policy,
    profile,
    output,
    *,
    stance=None,
    adjustments=(),
    press_assist_n=0.0,
):
    ticks = times[0] + np.arange(int(np.ceil((times[-1] - times[0]) * CONTROL_HZ)) + 1) / CONTROL_HZ
    source = human_commands(motion, template, np.minimum(ticks, times[-1]))
    from .contact_feedback import adjust_commands

    human = source["joints"].copy()
    adjust_commands(source, ticks, adjustments)
    servo = PositionControl(model, profile)
    root = model.jnt_qposadr[model.body("pelvis").jntadr[0]]
    body = np.array([model.joint(name).qposadr[0] for name in JOINT_NAMES])
    feet = [model.body(s + "_ankle_roll_link").id for s in ("left", "right")]
    pads = (
        np.isin(model.geom_bodyid, feet)
        & (model.geom_contype > 0)
        & (model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
    )
    data = mujoco.MjData(model)
    if stance is None:
        data.qpos[:] = reference[0]
        mujoco.mj_kinematics(model, data)
        ankle_xy = data.xpos[feet, :2].mean(axis=0)
        yaw = rotation(reference[0, root + 3 : root + 7]).as_euler("xyz")[2]
        stance = registered_stance(model, reference[0], ankle_xy, yaw, policy.default)
    initial = stance.copy()
    for event in events:
        if event.get("kind") == "grasp" and event["start_frame"] == 0:
            side = event["effector"].split("_")[0]
            for name in JOINT_NAMES:
                if name.startswith(side + "_") and any(
                    j in name for j in ("shoulder", "elbow", "wrist")
                ):
                    address = model.joint(name).qposadr[0]
                    initial[address] = reference[0, address]
    initial_shifts = register_initial_grasps(model, initial, events)
    finger_ref = np.column_stack(
        [np.interp(ticks, times, reference[:, j]) for j in servo.addresses]
    )
    speed = np.array(
        [
            1.36 if n.endswith("cmc_yaw") else 0.66 if n.endswith("cmc_pitch") else 1.30
            for n in servo.names
        ]
    )
    clock = np.arange(len(ticks))
    presses = [
        e
        for e in events
        if e.get("kind") == "press"
        and e["effector"] in ("left_foot", "right_foot")
        and "point_local_m" in e
    ]
    from .press_assistance import PressAssistance

    original_step = model.opt.timestep
    model.opt.timestep = 1 / (CONTROL_HZ * 10)
    attempts, shifts, best = [], {}, None
    contact_trials = {}
    best_assisted = None
    wrists = {}
    landings = {}
    has_hand = any(e["effector"] in ("left_hand", "right_hand") for e in events)
    try:
        regular_attempts = 3 if presses else 2 if has_hand else 1
        assistance_trials = (
            (press_assist_n, press_assist_n * 1.4) if presses and press_assist_n else ()
        )
        for attempt in range(regular_attempts + len(assistance_trials)):
            aid = (
                PressAssistance(
                    model, times, presses, assistance_trials[attempt - regular_attempts]
                )
                if attempt >= regular_attempts
                else None
            )
            joints = source["joints"].copy()
            for side, shift in wrists.items():
                local = rotation(source["orientation"]).inv().apply(shift)
                for joint, gain in zip(
                    (18, 20, 22) if side == "left" else (19, 21, 23), (0.45, 1, 1), strict=True
                ):
                    joints[:, joint] += gain * local
            for i, event in enumerate(presses):
                start = np.searchsorted(ticks, times[event["start_frame"]])
                end = np.searchsorted(ticks, times[min(len(times) - 1, event["end_frame"])])
                if not attempt:
                    continue
                start = landings[i]
                phase = np.clip(
                    np.minimum((clock - start + 17) / 17, (end + 20 - clock) / 20), 0, 1
                )
                phase = phase**2 * (3 - 2 * phase)
                delta = np.tile(shifts[i], (len(clock), 1))
                delta[:, 2] += (0.10 if attempt == 1 else 0.16) * np.exp(
                    -(((clock - start + 5) / 8) ** 2)
                )
                local = rotation(source["orientation"]).inv().apply(delta) * phase[:, None]
                side = event["effector"].split("_")[0]
                for joint, gain in zip(
                    (4, 7, 10) if side == "left" else (5, 8, 11), (0.3, 1, 1), strict=True
                ):
                    joints[:, joint] += local * gain
            controller = MotorReplay(
                model,
                policy,
                reference,
                times,
                servo,
                human={**source, "joints": joints},
            )
            mujoco.mj_resetData(model, data)
            data.qpos[:] = initial
            mujoco.mj_forward(model, data)
            audit = ContactAudit(model, events, len(times))
            finger = finger_ref[0].copy()
            trace = [initial.copy()]
            fall = None
            for k in range(len(ticks) - 1):
                finger += np.clip(finger_ref[k] - finger, -speed / CONTROL_HZ, speed / CONTROL_HZ)
                hand = initial.copy()
                hand[servo.addresses] = finger
                for _ in range(10):
                    controller.apply(data)
                    servo.apply(data, hand)
                    if aid is not None:
                        aid.apply(data, ticks[0] + data.time)
                    mujoco.mj_step(model, data)
                    if aid is not None:
                        aid.observe(data)
                    frame = min(len(times) - 1, np.searchsorted(times, times[0] + data.time))
                    audit.sample(data, frame)
                trace.append(data.qpos.copy())
                if not np.isfinite(data.qpos).all():
                    raise FloatingPointError("Nonfinite human motor synthesis")
                if data.qpos[root + 2] < 0.52 or data.xmat[model.body("pelvis").id, 8] < 0.75:
                    fall = k + 1
                    break
            checks = audit.report()
            if fall is None:
                for event, check in zip((entry[0] for entry in audit.entries), checks, strict=True):
                    key = event.get("event_id")
                    coverage = check["loaded_contact_fraction"]
                    if (
                        key
                        and event["kind"] == "press"
                        and coverage > contact_trials.get(key, (0,))[0]
                    ):
                        contact_trials[key] = coverage, np.array(trace), event, check

            coordination = tracking_metrics(model, trace, human[:len(trace)], CONTROL_HZ)
            attempts.append(
                {
                    "attempt": attempt,
                    "fall_tick": fall,
                    "coordination": coordination,
                    "contacts": checks,
                    "assistance": aid.report() if aid is not None else None,
                }
            )
            jitter = oscillation_deg(model, np.asarray(trace), ticks[:len(trace)])
            attempts[-1]["leg_highpass_rms_deg"] = jitter
            score = (
                fall is None,
                all(c["passed"] for c in checks),
                -(jitter or 0.0),
                sum(c["passed"] for c in checks),
                round(sum(c["loaded_contact_fraction"] for c in checks), 2),
                -tracking_cost(coordination),
                sum(c["loaded_contact_fraction"] for c in checks),
                len(trace),
            )
            if aid is not None:
                press_coverage = sum(
                    c["loaded_contact_fraction"] for c in checks if c["kind"] == "press"
                )
                measured_pedal_load = sum(
                    row["loaded_substeps"] for row in aid.contact_stats.values()
                )
                assisted_score = (press_coverage, measured_pedal_load, fall is None, len(trace))
                if best_assisted is None or assisted_score > best_assisted[0]:
                    best_assisted = assisted_score, np.array(trace), attempt
            if best is None or score > best[0]:
                best = score, np.array(trace), attempt
            if fall is None and all(c["passed"] for c in checks) and attempt + 1 >= regular_attempts:
                break
            if attempt == 0:
                wrists = wrist_feedback(model, reference, times, ticks, events, trace)
                for i, e in enumerate(presses):
                    tick = min(len(trace) - 1, np.searchsorted(ticks, times[e["start_frame"]]))
                    link = model.body(EFFECTORS[e["effector"]][0]).id
                    sole = np.flatnonzero(pads & (model.geom_bodyid == link))
                    toe_pads = sole[
                        model.geom_pos[sole, 0] >= model.geom_pos[sole, 0].max() - 0.025
                    ]
                    stop = min(
                        len(trace),
                        np.searchsorted(ticks, times[min(len(times) - 1, e["end_frame"])]),
                    )
                    positions = []
                    for pose in trace[: max(stop, tick + 1)]:
                        data.qpos[:] = pose
                        mujoco.mj_kinematics(model, data)
                        positions.append(data.geom_xpos[toe_pads].mean(axis=0))
                    positions = np.asarray(positions)
                    toe = np.median(positions[tick : max(stop, tick + 1)], axis=0)
                    speed_before = (
                        np.linalg.norm(np.diff(positions[: tick + 1], axis=0), axis=1) * CONTROL_HZ
                    )
                    moving = np.flatnonzero(
                        (speed_before > 0.14) & (np.arange(tick) >= tick - 0.75 * CONTROL_HZ)
                    )
                    landings[i] = min(tick, int(moving[-1]) + 2) if len(moving) else tick
                    data.qpos[:] = trace[tick]
                    mujoco.mj_kinematics(model, data)
                    target = (
                        data.xpos[e["target_body"]]
                        + data.xmat[e["target_body"]].reshape(3, 3) @ e["point_local_m"]
                    )
                    shifts[i] = np.clip(target - toe, [-0.22, -0.22, -0.035], [0.22, 0.22, 0.035])
    finally:
        model.opt.timestep = original_step
    _, trace, selected = best
    report = {
        "selected": selected,
        "selected_assistance": attempts[selected]["assistance"],
        "attempts": attempts,
        "initial_grasp_translations_m": initial_shifts,
        "complete": attempts[selected]["fall_tick"] is None and len(trace) == len(ticks),
    }
    from ..scene.contact_placement import propose

    landing_evidence = []
    for _, loaded_states, event, check in contact_trials.values():
        rows = np.minimum(np.searchsorted(ticks, times), len(loaded_states) - 1)
        _, evidence = propose(model, loaded_states[rows], [event], [check], {}, times=times)
        landing_evidence.extend(evidence)
    report["reachable_press_points"] = landing_evidence
    if best_assisted is not None:
        _, guided, assisted_trial = best_assisted
        report["assisted_diagnostic_trial"] = assisted_trial
        np.savez_compressed(
            output / "assisted_diagnostic.npz", qpos=guided, time_s=ticks[: len(guided)]
        )
    write_json(output / "motor_synthesis.json", report)
    np.savez_compressed(output / "motor_synthesis.npz", qpos=trace, time_s=ticks[: len(trace)])
    if not report["complete"]:
        return reference.copy(), report
    result = reference.copy()
    for name, delta in initial_shifts.items():
        address = model.joint(name).qposadr[0]
        result[0, address : address + 3] += delta
    # Preserve the observed O6 commands and independent mechanism targets for the second run.
    for j in [*body, *range(root, root + 3)]:
        result[:, j] = np.interp(times, ticks, trace[:, j])
    result[:, root + 3 : root + 7] = quat(
        Slerp(ticks, rotation(trace[:, root + 3 : root + 7]))(times)
    )
    return result, report
