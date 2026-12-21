"""Continuous reference-tracked robot simulation with free task objects.

Restores the WholeBody constraint-replay method without importing its application.
Robot root/scalar targets are soft constraints; objects are never welded to hands
or overwritten during integration. This does not validate autonomous balance.
"""

import xml.etree.ElementTree as ET
from copy import copy
from pathlib import Path

import numpy as np

from ..contracts import write_json

ACCEPTANCE_POLICY = "safe_task_completion_v1"


def task_acceptance(report):
    """Require physical completion and retain imitation errors as diagnostics."""
    checks = {
        "tracking_passed": report["tracking_passed"],
        "reference_motion_quality_passed": report["reference_motion_quality_passed"],
        "holding_continuity_passed": report["holding_continuity_passed"],
        "measured_release_passed": all(
            item["measured_detachment_frame"] is not None
            and all(
                joint["passed"]
                for joint in item["measured"].get("mechanism_at_detachment", {}).values()
            )
            for item in report["release_alignment"]
        ),
        "goal_passed": report["goal_passed"],
        "mechanism_passed": report["mechanism_passed"],
    }
    return checks


def hold_continuity(samples, times):
    """Allow short contact gaps without accepting a sustained loss of grip."""
    missing_time = longest_gap = 0.0
    for sample in samples:
        frame = sample["frame"]
        missing_time = (
            0.0 if sample["contact"] else missing_time + float(times[frame] - times[frame - 1])
        )
        longest_gap = max(longest_gap, missing_time)
    coverage = float(np.mean([sample["contact"] for sample in samples])) if samples else 0.0
    return {
        "contact_fraction": coverage,
        "longest_contact_gap_s": longest_gap,
        "passed": coverage >= 0.9 and longest_gap <= 0.1 + 1e-9,
    }


def tracking_model(scene, output, time_constant=0.004, *, motor_control=None):
    import mujoco

    scene, output = Path(scene).resolve(), Path(output)
    tree = ET.parse(scene)
    root = tree.getroot()
    # Resolve assets before moving the diagnostic scene to its own stage folder.
    compiler = root.find("compiler")
    for kind, attr in [("mesh", "meshdir"), ("texture", "texturedir")]:
        base = scene.parent / (compiler.get(attr, "") if compiler is not None else "")
        for node in root.findall(f"asset/{kind}[@file]"):
            node.set("file", str((base / node.get("file")).resolve()))
        if compiler is not None:
            compiler.attrib.pop(attr, None)
    source = mujoco.MjModel.from_xml_path(str(scene))
    from .o6 import motor_names

    servo_names = set(motor_names(motor_control))
    pelvis = source.body("pelvis").id
    eq = root.find("equality")
    if eq is None:
        eq = ET.SubElement(root, "equality")
    dependent = {node.get("joint1") for node in eq.findall("joint")}
    ET.SubElement(root.find("worldbody"), "body", name="reference_tracking_root", mocap="true")
    ET.SubElement(
        eq,
        "weld",
        name="reference_root_constraint",
        body1="pelvis",
        body2="reference_tracking_root",
        relpose="0 0 0 1 0 0 0",
        solref=f"{time_constant} 1",
    )
    targets = []
    for j in range(source.njnt):
        name = source.joint(j).name
        if (
            source.body_rootid[source.jnt_bodyid[j]] != pelvis
            or name in dependent
            or name in servo_names
        ):
            continue
        if source.jnt_type[j] not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            continue
        eqname = "reference_target_" + name
        ET.SubElement(
            eq,
            "joint",
            name=eqname,
            joint1=name,
            polycoef="0 0 0 0 0",
            solref=f"{time_constant} 1",
        )
        targets.append((name, eqname))
    output.parent.mkdir(parents=True, exist_ok=True)
    tree.write(output, encoding="utf-8", xml_declaration=True)
    model = mujoco.MjModel.from_xml_path(str(output))
    if model.nq != source.nq:
        raise ValueError("Diagnostic changed motion layout")
    return model, targets


def rollout(
    scene,
    qpos,
    times,
    events,
    output,
    substeps=40,
    material=None,
    *,
    motor_control=None,
    motor_policy=None,
    mechanism_reference=None,
    motor_probe_frames=None,
    _tracking_cache=None,
):
    """A prefix probe keeps full policy lookahead and can never certify a rollout."""
    import mujoco

    if motor_probe_frames is not None and (
        motor_policy is None or not 2 <= motor_probe_frames <= len(times)
    ):
        raise ValueError("Invalid motor probe length")

    from ..retargeting.wrench import object_load
    from .o6 import PositionControl

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    qpos = np.asarray(qpos)
    times = np.asarray(times)
    if substeps < 1 or int(substeps) != substeps:
        raise ValueError("Substeps must be a positive integer")
    if len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Invalid simulation clock")
    if _tracking_cache is not None and (motor_policy is not None or motor_control is not None):
        raise ValueError("A grasp search cache is for reference tracking only")
    if motor_policy is None:
        constant = max(0.004, 2 * np.max(np.diff(times)) / substeps)
        if _tracking_cache is None:
            model, targets = tracking_model(
                scene, output / "tracking_scene.xml", constant, motor_control=motor_control
            )
        else:
            # Private to a single candidate search on one immutable scene.
            # Always clone before editing contact settings and equality targets.
            key = (Path(scene).resolve(), constant)
            if key not in _tracking_cache:
                _tracking_cache[key] = tracking_model(scene, output.parent / "tracking_scene.xml", constant)
            pristine, targets = _tracking_cache[key]
            model = copy(pristine)
    else:
        model = mujoco.MjModel.from_xml_path(str(scene))
        targets = []
    if qpos.shape != (len(times), model.nq) or not np.isfinite(qpos).all():
        raise ValueError("Invalid physical reference states")
    for j in range(model.njnt):
        kind = model.jnt_type[j]
        address = model.jnt_qposadr[j]
        if kind == mujoco.mjtJoint.mjJNT_FREE:
            address += 3
        elif kind != mujoco.mjtJoint.mjJNT_BALL:
            continue
        if not np.allclose(np.linalg.norm(qpos[:, address : address + 4], axis=1), 1.0, atol=1e-4):
            raise ValueError("Reference rotations must be unit quaternions")
    if material:
        for g in range(model.ngeom):
            name = model.body(model.geom_bodyid[g]).name
            if model.geom_contype[g] and ("_o6_" in name or name.startswith("object_")):
                model.geom_friction[g] = [material["sliding_friction"], 0.005, 0.0001]
                model.geom_condim[g] = int(material.get("contact_dimension", 4))
    # Keep the free mesh from sinking through thin tabletop supports under
    # default soft contacts. Preserve object/hand compliance and friction.
    for event in events:
        if event.get("overhand_pinch"):
            from .tabletop import configure_support

            configure_support(model, event["tabletop_support"])
    model.opt.iterations = max(model.opt.iterations, 100)
    data = mujoco.MjData(model)
    data.qpos[:] = qpos[0]
    data.qvel[:] = 0
    mocap = model.body("reference_tracking_root").mocapid[0] if motor_policy is None else None
    root = model.jnt_qposadr[model.body("pelvis").jntadr[0]]
    addresses = np.array([model.joint(j).qposadr[0] for j, _ in targets], int)
    eqids = np.array([model.equality(e).id for _, e in targets], int)
    if motor_policy is not None:
        from .g1 import MotorReplay

        motor_control = motor_control or {
            "sides": ["left", "right"],
            "kp": 4.0,
            "kd": 0.08,
            "effort_limit_nm": 0.6,
        }
        servo = PositionControl(model, motor_control)
        body_controller = MotorReplay(model, motor_policy, qpos, times, servo)
        servo.apply(data, qpos[0])
        hand_target = qpos[0].copy()
        speed = np.asarray(
            [
                1.36 if name.endswith("cmc_yaw") else 0.66 if name.endswith("cmc_pitch") else 1.30
                for name in servo.names
            ]
        )
        addresses = np.r_[body_controller.q, servo.addresses]
    else:
        body_controller = None
        servo = PositionControl(model, motor_control) if motor_control is not None else None
    from .contact_audit import ContactAudit

    contact_audit = ContactAudit(model, events, len(times))

    def target(q, feedforward=0.0, releasing=(), target_velocity=None):
        if body_controller is None:
            data.mocap_pos[mocap] = q[root : root + 3]
            quat = q[root + 3 : root + 7]
            data.mocap_quat[mocap] = quat / np.linalg.norm(quat)
            model.eq_data[eqids, 0] = q[addresses]
        else:
            body_controller.apply(data)
            delta = q[servo.addresses] - hand_target[servo.addresses]
            limit = speed * model.opt.timestep
            hand_target[servo.addresses] += np.clip(delta, -limit, limit)
            q = hand_target
        if servo is not None:
            servo.apply(data, q, feedforward, releasing, target_velocity)

    target(qpos[0])
    mujoco.mj_forward(model, data)
    tracked_root = model.body("pelvis").id
    warning_types = (
        mujoco.mjtWarning.mjWARN_BADQPOS,
        mujoco.mjtWarning.mjWARN_BADQVEL,
        mujoco.mjtWarning.mjWARN_BADQACC,
        mujoco.mjtWarning.mjWARN_BADCTRL,
        mujoco.mjtWarning.mjWARN_CONTACTFULL,
        mujoco.mjtWarning.mjWARN_CNSTRFULL,
    )

    def check_state():
        warnings = [kind.name for kind in warning_types if data.warning[kind].number]
        if warnings or not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise FloatingPointError(
                f"Invalid physical replay state at {data.time:.6f}s: {warnings}"
            )

    check_state()
    held = [
        e
        for e in events
        if e["effector"].endswith("hand")
        and e.get("kind", "grasp") in ("grasp", "carry")
        and e["target_body"] > 0
        and model.body_rootid[e["target_body"]] != tracked_root
        and model.body_jntadr[model.body_weldid[e["target_body"]]] >= 0
        and model.jnt_type[model.body_jntadr[model.body_weldid[e["target_body"]]]]
        == mujoco.mjtJoint.mjJNT_FREE
    ]
    expected_loads, load_lengths = {}, {}
    for event in held:
        obj = event["target_body"]
        if obj not in expected_loads:
            address = model.jnt_qposadr[model.body_jntadr[model.body_weldid[obj]]]
            poses = qpos[:, address : address + 7]
            if model.body_weldid[obj] != obj:
                # Scene proposals can bind a grasp to a fixed child of a free object.
                reference_data = mujoco.MjData(model)
                poses = np.empty((len(times), 7))
                for frame, pose in enumerate(qpos):
                    reference_data.qpos[:] = pose
                    mujoco.mj_kinematics(model, reference_data)
                    poses[frame] = np.r_[reference_data.xpos[obj], reference_data.xquat[obj]]
            expected_loads[obj], load_lengths[obj] = object_load(model, obj, poses, times)
    records = []
    hold_samples = [[] for _ in held]
    palm_ids = {
        event["effector"]: mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            event["effector"].split("_")[0] + "_o6_hand_base_link",
        )
        for event in held
    }
    reference_data = mujoco.MjData(model) if any(palm >= 0 for palm in palm_ids.values()) else None
    held_baseline = {}
    object_collisions = {}
    hand_object_friction = {}
    contact_force = np.zeros(6)
    hand_joints = [j for j in range(model.njnt) if "_o6_" in model.joint(j).name]
    hand_addresses = model.jnt_qposadr[hand_joints]
    states = [data.qpos.copy()]
    deposit_events = [e for e in held if e.get("goal_region") and "opening_frame" in e]
    deposit_contacts = [[] for _ in deposit_events]
    deposit_velocities = [[] for _ in deposit_events]

    def record_deposit_contacts():
        for event, history, speed in zip(
            deposit_events, deposit_contacts, deposit_velocities, strict=True
        ):
            side = event["effector"].split("_")[0] + "_o6_"
            obj = event["target_body"]
            dof = model.jnt_dofadr[model.body_jntadr[model.body_weldid[obj]]]
            speed.append(data.qvel[dof : dof + 3].copy())
            history.append(
                any(
                    c.efc_address >= 0
                    and obj in model.geom_bodyid[c.geom]
                    and any(
                        model.body(b).name.startswith(side)
                        for b in model.geom_bodyid[c.geom]
                        if b != obj
                    )
                    for c in data.contact[: data.ncon]
                )
            )

    record_deposit_contacts()
    release_phases = {}
    if servo is not None and servo.release_pd:
        for event in held:
            if "opening_frame" in event:
                side = event["effector"].split("_")[0]
                release_phases.setdefault(side, []).append(
                    (event["start_frame"], event["opening_frame"])
                )
        for phases in release_phases.values():
            phases.sort()
    worst = 0.0
    worst_contact = {}
    for contact in data.contact[: data.ncon]:
        bodies = model.geom_bodyid[contact.geom]
        if tracked_root in model.body_rootid[bodies] and -float(contact.dist) > worst:
            worst = -float(contact.dist)
            worst_contact = {
                "bodies": [model.body(b).name or "world" for b in bodies],
                "time_s": float(times[0]),
                "depth_m": worst,
            }
    joint_error = 0.0
    controls = [data.ctrl.copy()]
    impact = None
    if body_controller:
        from .motor_balance import assess_balance, floor_impact_pairs

        impact_pairs = floor_impact_pairs(model, tracked_root)
    segment_velocity = np.empty(model.nv)
    q = np.empty(model.nq)
    for frame in range(1, len(qpos)):
        releasing = tuple(
            side
            for side, phases in release_phases.items()
            if next((opening for start, opening in reversed(phases) if start < frame), len(qpos))
            < frame
        )
        feedforward = 0.0
        if servo is not None and servo.wrench_gain:
            active = [
                e
                for e in held
                if e["start_frame"] <= frame - 1 and frame < e.get("opening_frame", e["end_frame"])
            ]
            for event in active:
                side = event["effector"].split("_")[0]
                obj = event["target_body"]
                # A single hand's allocation may support the entire load.
                if (
                    side not in motor_control["sides"]
                    or sum(e["target_body"] == obj for e in active) != 1
                ):
                    continue
                feedforward = feedforward + servo.support_effort(
                    data,
                    obj,
                    side,
                    expected_loads[obj][frame - 1],
                    load_lengths[obj],
                )
        model.opt.timestep = (times[frame] - times[frame - 1]) / substeps
        velocity = (
            (qpos[frame] - qpos[frame - 1]) / (times[frame] - times[frame - 1])
            if releasing
            else None
        )
        mujoco.mj_differentiatePos(model, segment_velocity, 1.0, qpos[frame - 1], qpos[frame])
        for step in range(substeps):
            alpha = (step + 1) / substeps
            q[:] = qpos[frame - 1]
            mujoco.mj_integratePos(model, q, segment_velocity, alpha)
            target(q, feedforward, releasing, velocity)
            previous_time = data.time
            mujoco.mj_step(model, data)
            check_state()
            contact_audit.sample(data, frame)
            if not np.isclose(data.time - previous_time, model.opt.timestep, rtol=1e-7, atol=1e-10):
                raise FloatingPointError("Physical simulator clock unexpectedly reset")
            for contact_id, c in enumerate(data.contact[: data.ncon]):
                if body_controller and impact is None and c.efc_address >= 0:
                    hit = impact_pairs.get((c.geom1, c.geom2))
                    if hit:
                        impact = {"frame": frame, "body": hit, "time_s": float(data.time)}
                bodies = model.geom_bodyid[c.geom]
                names = [model.body(b).name or "world" for b in bodies]
                if any(name.startswith("object_") for name in names):
                    key = " / ".join(sorted(names))
                    if key not in object_collisions:
                        object_collisions[key] = {
                            "substeps": 0,
                            "first_time_s": float(data.time),
                            "max_depth_m": 0.0,
                        }
                    object_collisions[key]["substeps"] += 1
                    object_collisions[key]["max_depth_m"] = max(
                        object_collisions[key]["max_depth_m"], -float(c.dist)
                    )
                    if any("_o6_" in name for name in names) and c.efc_address >= 0:
                        contact = hand_object_friction.setdefault(
                            key,
                            {
                                "active_contacts": 0,
                                "frictional_contacts": 0,
                                "max_sliding_coefficient": 0.0,
                                "max_tangential_force_n": 0.0,
                            },
                        )
                        contact["active_contacts"] += 1
                        if c.dim >= 3 and c.friction[0] > 0:
                            mujoco.mj_contactForce(model, data, contact_id, contact_force)
                            contact["frictional_contacts"] += 1
                            contact["max_sliding_coefficient"] = max(
                                contact["max_sliding_coefficient"], float(c.friction[0])
                            )
                            contact["max_tangential_force_n"] = max(
                                contact["max_tangential_force_n"],
                                float(np.linalg.norm(contact_force[1:3])),
                            )
                if (
                    any(model.body_rootid[b] == tracked_root for b in bodies)
                    and -float(c.dist) > worst
                ):
                    worst = -float(c.dist)
                    worst_contact = {
                        "bodies": names,
                        "time_s": float(data.time),
                        "depth_m": worst,
                    }
        joint_error = max(
            joint_error,
            float(np.max(np.abs(data.qpos[addresses] - qpos[frame, addresses]), initial=0.0)),
        )
        states.append(data.qpos.copy())
        controls.append(data.ctrl.copy())
        if motor_probe_frames is not None and len(states) >= motor_probe_frames:
            return {"mode": "motor_prefix_only", "passed": False}, np.asarray(states)
        record_deposit_contacts()
        if reference_data is not None:
            reference_data.qpos[:] = qpos[frame]
            mujoco.mj_kinematics(model, reference_data)
            mujoco.mj_kinematics(model, data)
        for e, samples in zip(held, hold_samples, strict=True):
            if e["start_frame"] <= frame < e.get("opening_frame", e["end_frame"]):
                obj = e["target_body"]
                j = model.body_jntadr[model.body_weldid[obj]]
                adr = model.jnt_qposadr[j]
                error = float(np.linalg.norm(data.qpos[adr : adr + 3] - qpos[frame, adr : adr + 3]))
                side_prefix = e["effector"].split("_")[0] + "_o6_"
                regions = {}
                force_world, moment_world = np.zeros(3), np.zeros(3)
                for index, contact in enumerate(data.contact[: data.ncon]):
                    bodies = model.geom_bodyid[contact.geom]
                    if obj not in bodies or contact.efc_address < 0:
                        continue
                    for b in bodies:
                        name = model.body(b).name
                        if name.startswith(side_prefix):
                            name = name.removeprefix(side_prefix).split("_")[0]
                            name = "palm" if name == "hand" else name
                            mujoco.mj_contactForce(model, data, index, contact_force)
                            regions[name] = regions.get(name, 0.0) + max(
                                0.0, float(contact_force[0])
                            )
                            sign = 1.0 if obj == bodies[1] else -1.0
                            basis = contact.frame.reshape(3, 3)
                            applied = sign * (contact_force[:3] @ basis)
                            force_world += applied
                            moment_world += np.cross(contact.pos - data.xipos[obj], applied)
                            moment_world += sign * (contact_force[3:] @ basis)
                rotation = data.xmat[obj].reshape(3, 3)
                row = {
                    "frame": frame,
                    "effector": e["effector"],
                    "object": model.body(obj).name,
                    "object_reference_error_m": error,
                    "contact": bool(regions),
                    "normal_force_by_region_n": regions,
                    "applied_force_in_object_n": (force_world @ rotation).tolist(),
                    "applied_moment_in_object_nm": (moment_world @ rotation).tolist(),
                    "required_force_in_object_n": expected_loads[obj][frame, :3].tolist(),
                    "required_moment_in_object_nm": expected_loads[obj][frame, 3:].tolist(),
                }
                palm = palm_ids[e["effector"]]
                if palm >= 0:
                    actual = data.xmat[palm].reshape(3, 3).T @ (data.xpos[obj] - data.xpos[palm])
                    expected = reference_data.xmat[palm].reshape(3, 3).T @ (
                        reference_data.xpos[obj] - reference_data.xpos[palm]
                    )
                    key = (e["effector"], obj, e["start_frame"], e["end_frame"])
                    baseline = held_baseline.setdefault(key, actual.copy())
                    row["palm_frame_object_reference_error_m"] = float(
                        np.linalg.norm(actual - expected)
                    )
                    row["palm_frame_displacement_from_hold_start_m"] = float(
                        np.linalg.norm(actual - baseline)
                    )
                records.append(row)
                samples.append(row)
    held_error = max((r["object_reference_error_m"] for r in records), default=0.0)
    contact_fraction = float(np.mean([r["contact"] for r in records])) if records else None
    free_objects = [
        j
        for j in range(model.njnt)
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
        and model.body_rootid[model.jnt_bodyid[j]] != tracked_root
    ]
    final_errors = {
        model.body(model.jnt_bodyid[j]).name: float(
            np.linalg.norm(
                data.qpos[model.jnt_qposadr[j] : model.jnt_qposadr[j] + 3]
                - qpos[-1, model.jnt_qposadr[j] : model.jnt_qposadr[j] + 3]
            )
        )
        for j in free_objects
    }
    from .goals import containment, release_alignment

    goal_results = {
        model.body(model.body_weldid[e["target_body"]]).name: containment(
            model, data, e["target_body"], e["goal_region"]
        )
        for e in held
        if e.get("goal_region")
    }
    goal_passed = all(
        goal_results[name]["passed"] if name in goal_results else error <= 0.05
        for name, error in final_errors.items()
    )
    from ..retargeting.temporal import motion_metrics

    quality = motion_metrics(model, qpos, times)
    quality_passed = (
        quality.get("body_max_acceleration_rad_s2", 0) <= 35
        and quality.get("hand_max_acceleration_rad_s2", 0) <= 60
    )
    actual = np.asarray(states)
    alignment_reports = []
    for event, history, speeds in zip(
        deposit_events, deposit_contacts, deposit_velocities, strict=True
    ):
        start, end = event["opening_frame"], event["end_frame"]
        last = min(end + int(np.ceil(0.15 / np.median(np.diff(times)))), len(times) - 2)
        begin = max(1, start - int(np.ceil(0.05 / np.median(np.diff(times)))))
        detached = next(
            (
                frame
                for frame in range(begin, last + 1)
                if history[frame - 1] and not any(history[frame : frame + 2])
            ),
            None,
        )
        reference = mujoco.MjData(model)
        reference.qpos[:] = qpos[min(end, len(qpos) - 1)]
        mujoco.mj_kinematics(model, reference)
        expected = release_alignment(model, reference, event["target_body"], event["goal_region"])
        measured = {"passed": False, "reason": "no_observed_detachment"}
        if detached is not None:
            reference.qpos[:] = actual[detached]
            mujoco.mj_kinematics(model, reference)
            measured = release_alignment(
                model,
                reference,
                event["target_body"],
                event["goal_region"],
                velocity=speeds[detached],
            )
            # Require simultaneous mechanism travel at the measured release,
            # not merely a peak opening somewhere else in the phase.
            destination = event["goal_region"]["destination_body"]
            opening = {}
            for joint in range(model.njnt):
                if model.body_rootid[model.jnt_bodyid[joint]] != model.body_rootid[destination]:
                    continue
                kind = model.jnt_type[joint]
                if kind not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                    continue
                address = model.jnt_qposadr[joint]
                expected_delta = qpos[min(end, len(qpos) - 1), address] - qpos[0, address]
                if abs(expected_delta) < (0.05 if kind == mujoco.mjtJoint.mjJNT_HINGE else 0.005):
                    continue
                measured_delta = actual[detached, address] - actual[0, address]
                opening[model.joint(joint).name] = {
                    "expected_excursion": float(expected_delta),
                    "measured_excursion": float(measured_delta),
                    "passed": bool(measured_delta / expected_delta >= 0.7),
                }
            measured["mechanism_at_detachment"] = opening
            measured["passed"] &= all(state["passed"] for state in opening.values())
        alignment_reports.append(
            {
                "object": model.body(event["target_body"]).name,
                "reference_detachment_frame": end,
                "measured_detachment_frame": detached,
                "reference": expected,
                "measured": measured,
            }
        )
    palms = []
    for event in deposit_events:
        until = event.get("medial_until_s")
        if until is None:
            continue
        from ..retargeting.grasp import palm_anatomy

        side = event["effector"].split("_")[0]
        palm = palm_ids[event["effector"]]
        pose_data = mujoco.MjData(model)
        local_axis, shoulders = palm_anatomy(model, pose_data, palm, side)
        cosines = []
        for frame in range(
            event["start_frame"], min(len(times), np.searchsorted(times, until, side="right"))
        ):
            pose_data.qpos[:] = actual[frame]
            mujoco.mj_kinematics(model, pose_data)
            medial = pose_data.xpos[shoulders[1], :2] - pose_data.xpos[shoulders[0], :2]
            normal = (pose_data.xmat[palm].reshape(3, 3) @ local_axis)[:2]
            cosines.append(float(normal @ (medial / np.linalg.norm(medial))))
        minimum = min(cosines, default=0.0)
        palms.append(
            {
                "effector": event["effector"],
                "frames_checked": len(cosines),
                "min_medial_cosine": minimum,
                "passed": bool(minimum >= np.sqrt(0.5)),
            }
        )
    linkages = {}
    for eq in range(model.neq):
        if not model.eq_active0[eq] or model.eq_type[eq] != mujoco.mjtEq.mjEQ_JOINT:
            continue
        dependent, driver = model.eq_obj1id[eq], model.eq_obj2id[eq]
        if driver < 0 or not model.joint(dependent).name.startswith("object_"):
            continue
        addresses = model.jnt_qposadr[[dependent, driver]]
        actual_pair = actual[:, addresses] - model.qpos0[addresses]
        expected = np.polynomial.polynomial.polyval(actual_pair[:, 1], model.eq_data[eq, :5])
        error = abs(expected - actual_pair[:, 0])
        linkages[model.equality(eq).name] = {
            "driving_joint": model.joint(driver).name,
            "driven_joint": model.joint(dependent).name,
            "p95_error": float(np.percentile(error, 95)),
            "maximum_error": float(error.max()),
        }
    release_windows = {}
    for event in held:
        region = event.get("goal_region")
        if not region:
            continue
        root = model.body_rootid[region["destination_body"]]
        start = event.get("opening_frame", event["end_frame"])
        padding = int(np.ceil(0.15 / np.median(np.diff(times))))
        stop = min(len(times), event["end_frame"] + padding + 1)
        release_windows.setdefault(root, []).append((start, stop))
    mechanisms = {}
    mechanism_reference = qpos if mechanism_reference is None else mechanism_reference
    if np.shape(mechanism_reference) != qpos.shape:
        raise ValueError("Mechanism reference must share the replay timeline")
    for j in range(model.njnt):
        if model.body_rootid[model.jnt_bodyid[j]] == tracked_root or model.jnt_type[j] not in (
            mujoco.mjtJoint.mjJNT_HINGE,
            mujoco.mjtJoint.mjJNT_SLIDE,
        ):
            continue
        adr = model.jnt_qposadr[j]
        expected = mechanism_reference[:, adr] - mechanism_reference[0, adr]
        peak = expected[np.argmax(np.abs(expected))]
        minimum = 0.05 if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE else 0.005
        if abs(peak) < minimum:
            continue
        direction = np.sign(peak)
        pressing = expected * direction >= 0.5 * abs(peak)
        achieved = (actual[:, adr] - actual[0, adr]) * direction
        peak_achieved = float(max(0, np.max(achieved[pressing])))
        release_phases = []
        root = model.body_rootid[model.jnt_bodyid[j]]
        for begin, end in release_windows.get(root, []):
            if end <= begin:
                continue
            expected_open = float(np.max(expected[begin:end] * direction))
            if expected_open < minimum:
                continue
            actual_open = float(np.max(achieved[begin:end]))
            release_phases.append(
                {
                    "frames": [begin, end],
                    "reference_peak_excursion": expected_open,
                    "achieved_peak_excursion": actual_open,
                    "passed": actual_open >= 0.7 * expected_open,
                }
            )
        mechanisms[model.joint(j).name or f"joint_{j}"] = {
            "reference_peak_excursion": float(abs(peak)),
            "achieved_peak_in_reference_phase": peak_achieved,
            "required_fraction": 0.7,
            "release_phases": release_phases,
            "passed": bool(peak_achieved >= 0.7 * abs(peak))
            and all(phase["passed"] for phase in release_phases),
        }
    hand_error = np.abs(np.asarray(states)[:, hand_addresses] - qpos[:, hand_addresses])
    hand_peak_error = float(hand_error.max(initial=0))
    release_tracking = []
    for event in held:
        opening, end = event.get("opening_frame"), event["end_frame"]
        if opening is None or not 0 <= opening < end < len(times):
            continue
        side = event["effector"].split("_")[0]
        target_joints = [
            model.joint(j).name
            for j in hand_joints
            if model.joint(j).name.startswith(side + "_o6_")
        ]
        addresses_at_release = [model.joint(name).qposadr[0] for name in target_joints]
        if not addresses_at_release:
            continue
        command = qpos[end, addresses_at_release]
        measured = states[end][addresses_at_release]
        peak = float(np.max(np.abs(command - measured)))
        release_tracking.append(
            {
                "effector": event["effector"],
                "opening_frame": opening,
                "detachment_frame": end,
                "max_detachment_error_rad": peak,
                "detachment_tracking_passed": peak <= 0.1,
                "joints": {
                    name: {"target_rad": float(target), "actual_rad": float(actual)}
                    for name, target, actual in zip(target_joints, command, measured, strict=True)
                },
            }
        )
    hand_tracking_passed = hand_peak_error <= 0.1
    tracking_passed = worst <= 0.01 and joint_error <= 0.1 and hand_tracking_passed
    motor_tracking = None
    if body_controller:
        delta = np.asarray(states) - qpos
        motor_tracking = {
            "body_joint_rmse_rad": float(np.sqrt(np.mean(delta[:, body_controller.q] ** 2))),
            "hand_joint_rmse_rad": float(np.sqrt(np.mean(delta[:, servo.addresses] ** 2))),
        }
        tracking_passed = (
            worst <= 0.01
            and motor_tracking["body_joint_rmse_rad"] <= 0.20
            and motor_tracking["hand_joint_rmse_rad"] <= 0.16
        )
    holding_passed = not held or bool(records and held_error <= 0.03 and contact_fraction >= 0.9)
    hold_checks = [
        {
            "effector": event["effector"],
            "object": model.body(event["target_body"]).name,
            **hold_continuity(samples, times),
        }
        for event, samples in zip(held, hold_samples, strict=True)
    ]
    report = {
        "acceptance_policy": ACCEPTANCE_POLICY,
        "hold_continuity": hold_checks,
        "holding_continuity_passed": all(item["passed"] for item in hold_checks),
        "max_allowed_robot_penetration_m": 0.01,
        "reference_motion_quality": quality,
        "integrated_motion_quality": motion_metrics(model, np.asarray(states), times),
        "reference_motion_quality_passed": quality_passed,
        "goal_check_methods": {
            name: "explicit_containment"
            if name in goal_results
            else "final_reference_distance_proxy"
            for name in final_errors
        },
        "goal_results": goal_results,
        "goal_passed": goal_passed,
        "object_collision_history": object_collisions,
        "hand_object_friction": hand_object_friction,
        "hand_joint_tracking": {
            "max_error_rad": hand_peak_error,
            "max_allowed_error_rad": 0.1,
            "max_error_by_joint_rad": {
                model.joint(j).name: float(error.max())
                for j, error in zip(hand_joints, hand_error.T, strict=True)
            },
        },
        "hand_tracking_passed": hand_tracking_passed,
        "release_tracking": release_tracking,
        "final_object_reference_errors_m": final_errors,
        "mode": "o6_motor_probe_and_body_constraints"
        if servo is not None
        else "reference_constraint_physics",
        "o6_motor_control": servo.report(motor_control) if servo is not None else None,
        "material_assumptions": material or "unchanged_source_asset",
        "autonomous_balance_verified": False,
        "active_object_state_writes": 0,
        "object_welds_added": 0,
        "free_mechanisms": True,
        "substeps": substeps,
        "max_robot_penetration_m": worst,
        "worst_robot_contact": worst_contact,
        "max_joint_tracking_error_rad_or_m": joint_error,
        "max_held_object_reference_error_m": held_error,
        "held_contact_fraction": contact_fraction,
        "held_samples": records,
        "peak_held_palm_frame_reference_error_m": max(
            (
                r["palm_frame_object_reference_error_m"]
                for r in records
                if "palm_frame_object_reference_error_m" in r
            ),
            default=None,
        ),
        "peak_palm_frame_displacement_from_hold_start_m": max(
            (
                r["palm_frame_displacement_from_hold_start_m"]
                for r in records
                if "palm_frame_displacement_from_hold_start_m" in r
            ),
            default=None,
        ),
        "first_held_contact_loss_frame": next(
            (r["frame"] for r in records if not r["contact"]), None
        ),
        "tracking_passed": tracking_passed,
        "holding_required": bool(held),
        "holding_passed": holding_passed,
        "mechanism_results": mechanisms,
        "mechanism_linkage": linkages,
        "release_alignment": alignment_reports,
        "carry_palm_orientation": palms,
        "carry_palm_orientation_passed": all(item["passed"] for item in palms),
        "release_alignment_passed": all(item["measured"]["passed"] for item in alignment_reports),
        "mechanism_passed": all(result["passed"] for result in mechanisms.values()),
        "limitations": [
            "Robot root and body joints follow soft equality targets. O6 motor probe uses bounded joint PD."
            if servo is not None
            else "Robot root and joints follow soft equality targets, not a motor policy.",
            "Material coefficients are asset assumptions, not calibrated hardware measurements.",
        ],
    }
    report["strict_reference_passed"] = all(
        (
            tracking_passed,
            holding_passed,
            goal_passed,
            quality_passed,
            report["mechanism_passed"],
            report["release_alignment_passed"],
            report["carry_palm_orientation_passed"],
        )
    )
    report["acceptance_checks"] = task_acceptance(report)
    if any("tabletop_release" in e or "tabletop_support" in e for e in held):
        from .tabletop import audit_return

        check = audit_return(model, actual, times, events, report)
        report["tabletop_return"] = check
        report["acceptance_checks"]["tabletop_return"] = check["passed"]
        report["strict_reference_passed"] &= check["passed"]
    contact_checks = contact_audit.report()
    report["contact_point_checks"] = contact_checks
    if contact_checks:
        report["acceptance_checks"]["loaded_contact_points"] = all(
            item["passed"] for item in contact_checks
        )
    if body_controller:
        from ..scene.replay_placement import press_heights

        balance = assess_balance(
            qpos[:, root:root + 7], np.asarray(states)[:, root:root + 7], times, held, impact
        )
        from .leg_quality import leg_quality

        legs = leg_quality(model, qpos, np.asarray(states), times, events)
        report["leg_quality"] = legs
        if "stance_preserved" in legs:
            report["acceptance_checks"]["stance_preserved"] = legs["stance_preserved"]
        fall_frame = balance["fall_frame"]
        if balance["terminal_stance"]["required"]:
            report["acceptance_checks"]["terminal_stance"] = balance["terminal_stance"]["passed"]
        heights = press_heights(model, np.asarray(states), times, events)
        report["press_approach_heights"] = heights
        if heights:
            report["acceptance_checks"]["foot_cleared_unloaded_surface"] = all(
                row["cleared_before_press"] for row in heights
            )
        report.update(
            mode="g1_o6_motor_physics",
            motor_channels=model.nu,
            motor_tracking=motor_tracking,
            fall_frame=fall_frame,
            balance_diagnostics=balance,
            contact_point_checks=contact_checks,
            limitations=[
                "Floating pelvis and objects are integrated under gravity and contact.",
                "Simulated motor gains and asset materials are not hardware calibration.",
            ],
        )
        report["acceptance_checks"].update(
            free_base_balance=fall_frame is None,
            loaded_contact_points=all(item["passed"] for item in contact_checks),
        )
    if "tabletop_return" in report and report["mode"] == "reference_constraint_physics":
        from .tabletop import reference_evidence

        obj = next(
            e["target_body"] for e in held if "tabletop_release" in e or "tabletop_support" in e
        )
        address = model.jnt_qposadr[model.body_jntadr[model.body_rootid[obj]]]
        evidence = reference_evidence(report, actual, address)
        report["acceptance_checks"]["tabletop_lift_sequence"] = evidence["matches_windows"]
        report["strict_reference_passed"] &= evidence["matches_windows"]
        report["tabletop_evidence"] = evidence
    report["passed"] = all(report["acceptance_checks"].values())
    trajectory = {"qpos": np.asarray(states), "time_s": times}
    if body_controller:
        trajectory["motor_controls"] = np.asarray(controls)
    np.savez_compressed(output / "trajectory.npz", **trajectory)
    write_json(output / "physics.json", report)
    return report, np.asarray(states)
