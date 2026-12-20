"""Generate BONES targets in a free-base scene and replay them without a tracker."""

import mujoco as mj
import numpy as np

from Policy.native import metrics
from Video2Sim.simulation.g1 import MotorReplay
from Video2Sim.simulation.o6 import PositionControl


class UnstableTrial(ValueError):
    """A failed physical rollout, distinct from an invalid profile or model."""


def limited_tracker(ctrl, fraction, slew):
    raw = ctrl.tracker
    previous = inner = None

    def step(i, d, twist):
        nonlocal previous, inner
        target = raw(i, d, twist)
        if inner is not None:
            target = np.clip(target, inner - slew, inner + slew)
        inner = target.copy()
        if fraction:
            center = d.qpos[ctrl.q] + ctrl.policy.kd / ctrl.policy.kp * d.qvel[ctrl.v]
            radius = fraction * ctrl.effort / ctrl.policy.kp
            target = np.clip(target, center - radius, center + radius)
            if previous is not None:
                target = np.clip(target, previous - slew, previous + slew)
        previous = target.copy()
        return target

    return step


def simulate(m, policy, servo_cfg, initial, command, slew, profile, reference, fault, retreat=None):
    return _run(
        m,
        policy,
        servo_cfg,
        initial,
        command,
        slew,
        profile,
        reference,
        fault,
        retreat,
        verify=True,
    )


def screen_event(m, policy, servo_cfg, command, slew, profile, reference):
    """Return search evidence only. No target stream can leave this preliminary pass."""
    if profile["task"] not in ("carry", "chair", "pivot") or not profile.get("events"):
        raise ValueError("Expected a contact-annotated free object")
    return _run(
        m,
        policy,
        servo_cfg,
        reference[0],
        command,
        slew,
        profile,
        reference,
        False,
        None,
        verify=False,
    )


def _run(
    m, policy, servo_cfg, initial, command, slew, profile, reference, fault, retreat, *, verify
):
    task = profile["task"]
    if m.nu != 41 or not np.isclose(m.opt.timestep, 0.002, rtol=0, atol=1e-12):
        raise ValueError("Expected a 41-actuator G1 with a 2 ms physics step")
    carry = None
    if task == "carry":
        from .carry import CarryAudit

        carry = CarryAudit(m, profile["events"], reference)
    anchors = None
    if task in ("chair", "pivot") and "events" in profile:
        from Video2Sim.simulation.contact_audit import ContactAudit

        events = profile["events"]
        anchors = ContactAudit(m, events, len(reference))
        if not events or len(anchors.entries) != len(events):
            raise ValueError("Expected object-local contact points for each chair event")
        max_depth = 0.0
    full = np.vstack([command, np.repeat(command[-1:], 100, axis=0)])
    hand = PositionControl(m, servo_cfg)
    retention = task if task in ("jug", "pedal") else None
    ctrl = MotorReplay(m, policy, full, np.arange(len(full)) / 50.0, hand, retention=retention)
    ctrl.tracker = limited_tracker(ctrl, profile.get("torque_fraction"), slew)
    idx = np.r_[ctrl.q, hand.addresses]
    alternate = None
    if retreat is not None:
        if task != "chair":
            raise ValueError("Chair retreat requires the chair observation model")
        decision = profile["decision"]
        if not np.array_equal(command[: decision + 10], retreat[: decision + 10]):
            raise ValueError("Recovery changes the pre-decision preview")
        recovery = np.vstack([retreat, np.repeat(retreat[-1:], 100, axis=0)])
        alternate = MotorReplay(m, policy, recovery, np.arange(len(full)) / 50.0, hand)
        alternate.tracker = limited_tracker(alternate, profile.get("torque_fraction"), slew)
    ids = metrics.names(m, task)
    pairs = metrics.topology(m, task)
    forbidden = metrics.forbidden(m)
    allowed = ids[5:7] + ([ids[4]] if task == "jug" else [])
    bad = (m.body_rootid[m.geom_bodyid] == ids[0]) & ~np.isin(m.geom_bodyid, allowed)
    floor = (m.geom_type == mj.mjtGeom.mjGEOM_PLANE)[:, None] & bad[None, :]
    floor = floor | floor.T
    middle = m.body("right_o6_middle_proximal").id
    targets = []
    unsafe = braced = False
    error = 0.0
    original = speeds = None
    for replay in (False, True) if verify else (False,):
        d = mj.MjData(m)
        d.qpos[:] = initial
        poses = []
        vel = []
        bodies = []
        tilt = []
        contacts = []
        palms = []
        held = []
        tips = []
        if task == "jug":
            from Policy.native.grasp import JugGrasp

            jug = JugGrasp(m, d, {"q": idx})
            fingers_ids = [
                m.body(f"right_o6_{digit}_distal").id
                for digit in ("thumb", "index", "middle", "ring", "pinky")
            ]
        if task == "pedal":
            paper = m.equality("right_o6_pregrasped_paper").id
            d.eq_active[paper] = True
            count = 0
        mj.mj_forward(m, d)
        for i, frame in enumerate(full):
            poses.append(d.qpos.copy())
            vel.append(d.qvel.copy())
            if replay or not verify:
                bodies.append(d.xpos[ids].copy())
                tilt.append(d.xmat[ids, 8].copy())
                palms.append(0.5 * (d.xpos[ids[10]] + d.xpos[middle]))
                if replay:
                    error = max(
                        error, abs(original[i] - d.qpos).max(), abs(speeds[i] - d.qvel).max()
                    )
            if i == len(full) - 1:
                break
            if not replay and alternate is not None:
                # Prime the alternate controller with exactly the same observed history.
                # Only measured motion selects an intent. Fault is reserved for scoring.
                if i < decision:
                    alternate.apply(d)
                else:
                    if np.linalg.norm(d.qpos[58:60] - initial[58:60]) < profile["min_travel"]:
                        ctrl = alternate
                        command = retreat
                        full[:] = recovery
                    alternate = None
            if replay:
                frame = frame.copy()
                frame[idx] = targets[i]
            fingers = frame[hand.addresses] if not replay else targets[i][29:]
            if task == "jug":
                jug.step(fingers)
                held.append(jug.active)
                tips.append(d.xpos[fingers_ids] - d.geom("task_jug_neck").xpos)
            if task == "pedal":
                count = (
                    count + 1 if fingers[-4:].mean() < 0.4 and d.qpos[idx[-4:]].mean() < 0.5 else 0
                )
                if count >= 2:
                    d.eq_active[paper] = 0
                held.append(bool(d.eq_active[paper]))
            flags = np.zeros(5)
            for _ in range(10):
                if replay:
                    tau = (
                        policy.kp * (targets[i][:29] - d.qpos[ctrl.q]) - policy.kd * d.qvel[ctrl.v]
                    )
                    d.ctrl[ctrl.actuators] = np.clip(tau, -ctrl.effort, ctrl.effort)
                else:
                    ctrl.apply(d)
                hand.apply(d, frame)
                mj.mj_step(m, d)
                if replay or not verify:
                    if anchors is not None:
                        anchors.sample(d, i)
                        max_depth = max(max_depth, -float(d.contact.dist.min(initial=0)))
                    if carry is not None:
                        carry.sample(d, i)
                    contacts_now = d.contact
                    live = (contacts_now.dist <= 0) & (contacts_now.efc_address >= 0)
                    a, b = contacts_now.geom[live].T
                    unsafe |= bool(floor[a, b].any())
                    braced |= bool(forbidden[a, b].any())
                    active = pairs[a, b]
                    flags[active[active >= 0]] = 1
            contacts.append(flags)
            if (
                d.warning.number.any()
                or d.qpos[2] < 0.25
                or not np.isfinite(d.qpos).all()
                or not np.isfinite(d.qvel).all()
            ):
                raise UnstableTrial(f"Unstable at tick {i}")
            if not replay:
                targets.append(np.r_[ctrl.reference, fingers])
        if not replay:
            original, speeds = np.array(poses), np.array(vel)
    order = np.r_[np.argsort(idx[:29]), np.arange(29, 41)]
    bank = {
        "q": idx[order],
        "v": idx[order] - 1,
        "kp": policy.kp[order[:29]],
        "kd": policy.kd[order[:29]],
        "limit": ctrl.effort[order[:29]],
        "limits": m.jnt_range[m.dof_jntid[idx[order] - 1]],
    }
    ref = np.vstack([reference, np.repeat(reference[-1:], len(full) - len(reference), axis=0)])
    audit = metrics.measure(
        task,
        original,
        speeds,
        np.asarray(targets)[:, order],
        np.array(bodies),
        np.array(tilt),
        np.array(contacts),
        bank,
        ref,
        fault,
        np.array(palms),
        unsafe,
        metrics.desk_error(d) if task == "chair" else None,
        carry=carry.report(original) if carry is not None else None,
    )
    if fault:
        veto = metrics.fault_veto(
            task,
            np.asarray(targets),
            held,
            audit["contact_milestone"],
            np.linalg.norm(original[-1, 58:60] - original[0, 58:60]),
        )
        if veto:
            audit["veto"].append(veto)
    if task == "pedal":
        detached = np.flatnonzero(~np.asarray(held))
        audit["retention_release_tick"] = int(detached[0]) if detached.size else None
        if not held[0] or held[-1] != fault:
            audit["veto"].append("paper_retention")
    if task == "jug":
        captured = np.flatnonzero(held)
        audit["capture_tick"] = int(captured[0]) if captured.size else None
        if (
            fault
            and captured.size
            or not fault
            and (not captured.size or not all(held[captured[0] :]))
        ):
            audit["veto"].append("jug_retention")
    if anchors is not None:
        audit["contact_points"] = anchors.report()
        audit["penetration_m"] = max_depth
        if max_depth > 0.01:
            audit["veto"].append("penetration")
        if not all(e["passed"] for e in audit["contact_points"]):
            audit["veto"].append("loaded_contact_points")
    if task == "carry" or anchors is not None:
        from Video2Sim.simulation.leg_quality import leg_quality

        legs = leg_quality(m, ref, original, np.arange(len(ref)) / 50.0, profile["events"])
        audit["legs"] = legs
        if not legs.get("stance_preserved", False):
            audit["veto"].append("stance")
    if braced:
        audit["veto"].append("asset_support")
    if not verify:
        clean = bool(audit.pop("passed") and not audit["veto"])
        return dict(audit, screen=clean, verified=False), original
    if not np.isfinite(error) or error >= 1e-7:
        audit["veto"].append("physical_replay")
    audit.update(error=float(error), passed=bool(audit["passed"] and not audit["veto"]))
    trace = {
        "command": command,
        "qpos": original,
        "qvel": speeds,
        "targets": np.asarray(targets),
        "addresses": idx,
        "contacts": np.array(contacts),
        "held": np.asarray(held),
        "tips": np.asarray(tips),
    }
    return audit, trace
