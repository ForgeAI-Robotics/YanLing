"""Generate BONES targets in a free-base scene and replay them without a tracker."""

import mujoco as mj
import numpy as np

from Policy.native import metrics
from Video2Sim.simulation.g1 import MotorReplay
from Video2Sim.simulation.o6 import PositionControl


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
    task = profile["task"]
    full = np.vstack([command, np.repeat(command[-1:], 100, axis=0)])
    hand = PositionControl(m, servo_cfg)
    ctrl = MotorReplay(m, policy, full, np.arange(len(full)) / 50.0, hand)
    ctrl.tracker = limited_tracker(ctrl, profile.get("torque_fraction"), slew)
    idx = np.r_[ctrl.q, hand.addresses]
    alternate = None
    if retreat is not None:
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
    for replay in (False, True):
        d = mj.MjData(m)
        d.qpos[:] = initial
        mj.mj_forward(m, d)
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
        if task == "pedal":
            paper = m.equality(profile["paper_constraint"]).id
            count = 0
        for i, frame in enumerate(full):
            poses.append(d.qpos.copy())
            vel.append(d.qvel.copy())
            if replay:
                bodies.append(d.xpos[ids].copy())
                tilt.append(d.xmat[ids, 8].copy())
                palms.append(0.5 * (d.xpos[ids[10]] + d.xpos[middle]))
                error = max(error, abs(original[i] - d.qpos).max(), abs(speeds[i] - d.qvel).max())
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
                tips.append(d.xpos[profile["finger_bodies"]] - d.geom("task_jug_neck").xpos)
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
                if replay:
                    for c in d.contact:
                        if c.dist <= 0 and c.efc_address >= 0:
                            a, b = c.geom
                            unsafe |= bool(floor[a, b])
                            braced |= bool(forbidden[a, b])
                            if pairs[a, b] >= 0:
                                flags[pairs[a, b]] = 1
            contacts.append(flags)
            if d.warning.number.any() or d.qpos[2] < 0.25 or not np.isfinite(d.qpos).all():
                raise ValueError(f"Unstable at tick {i}")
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
    if braced:
        audit["veto"].append("asset_support")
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
