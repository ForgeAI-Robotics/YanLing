"""Compile semantic operators into timed contacts and native mechanism constraints."""

import copy
import json

import numpy as np

from .language import CYLINDRICAL_OBJECTS, OPS, validate_intent
from .motion_constraints import minimum_jerk_phase


def signals(plan, t):
    w = plan["windows"]
    press = minimum_jerk_phase(t, *w["press"]) * (1 - minimum_jerk_phase(t, *w["unpress"]))
    foot = minimum_jerk_phase(t, *w["foot_in"]) * (1 - minimum_jerk_phase(t, *w["foot_out"]))
    hand = minimum_jerk_phase(t, *w["hand_in"]) * (1 - minimum_jerk_phase(t, *w["hand_out"]))
    lift = plan["targets"]["foot_clearance_m"] * (
        minimum_jerk_phase(t, *w["lift_in"][:2])
        - minimum_jerk_phase(t, *w["lift_in"][2:])
        + minimum_jerk_phase(t, *w["lift_out"][:2])
        - minimum_jerk_phase(t, *w["lift_out"][2:])
    )
    return press, foot, hand, lift


def insertion_geometry(vertices):
    """Infer whether the mesh benefits from leading with its longest axis."""
    vertices = np.asarray(vertices, dtype=float)
    _, _, axes = np.linalg.svd(vertices - vertices.mean(axis=0), full_matrices=False)
    span = np.ptp(vertices @ axes.T, axis=0)
    first = int(np.argmax(span))
    axis = axes[first]
    if span[first] < 1.6 * np.delete(span, first).max():
        return None, float(np.linalg.norm(vertices, axis=1).max())
    transverse = vertices - (vertices @ axis)[:, None] * axis
    return axis, float(np.linalg.norm(transverse, axis=1).max())


def held_object_targets(plan, times, initial_rotation, vertices, start, goal):
    """Plan a supported deposit in object space before solving the wrist and arm."""
    from scipy.spatial.transform import Rotation

    orientation = initial_rotation.copy()
    axis_local, _ = insertion_geometry(vertices)
    horizontal_radius = np.linalg.norm((vertices @ initial_rotation.T)[:, :2], axis=1).max()
    if axis_local is not None and horizontal_radius > plan["targets"]["release_corridor_radius_m"]:
        # Either end may lead through the opening. Keep the original twist.
        axis = orientation @ axis_local
        vertical = np.array([0.0, 0.0, 1.0 if axis[2] >= 0 else -1.0])
        swing = np.cross(axis, vertical)
        magnitude = np.linalg.norm(swing)
        if magnitude > 1e-8:
            angle = np.arctan2(magnitude, axis @ vertical)
            orientation = Rotation.from_rotvec(swing * angle / magnitude).as_matrix() @ orientation
    transport = minimum_jerk_phase(times, *plan["windows"]["hand_in"])
    centers = start + transport[:, None] * (goal - start)
    return centers, orientation


def reachable_deposit_goal(goal, wrist_offset, shoulders, arm_length):
    """Keep the release in the opening corridor and within the arm's reach."""
    target = np.array(goal, dtype=float, copy=True)
    horizontal = np.linalg.norm(shoulders[:, :2] - (target + wrist_offset)[:2], axis=1)
    usable_length = arm_length - 0.015
    if np.any(horizontal >= usable_length):
        raise ValueError("Fixed grasp cannot reach the container release corridor horizontally")
    z_radius = np.sqrt(usable_length**2 - horizontal**2)
    lower = np.max(shoulders[:, 2] - z_radius) - wrist_offset[2]
    upper = np.min(shoulders[:, 2] + z_radius) - wrist_offset[2]
    if max(target[2], lower) > upper:
        raise ValueError("No common release height within arm reach")
    target[2] = max(target[2], lower)
    return target


def deposit_metrics(centers, rotations, times, opening, release, *, allow_level_yaw=False):
    """Measure the saved motion through the last held frame and detachment."""
    from scipy.spatial.transform import Rotation

    held = rotations[: release + 1]
    transforms = held @ held[0].T
    relative = Rotation.from_matrix(transforms)
    increments = Rotation.from_matrix(held[1:] @ held[:-1].transpose(0, 2, 1))
    dt = np.diff(times[: release + 1])
    speeds = np.linalg.norm(np.diff(centers[: release + 1], axis=0), axis=-1) / dt
    last = max(0, opening - 1)
    result = {
        "max_held_rotation_deg": float(np.rad2deg(relative.magnitude()).max()),
        "max_held_angular_speed_deg_s": float(np.rad2deg(increments.magnitude() / dt).max()),
        "max_speed_during_opening_m_s": float(speeds[last:].max()),
    }
    if allow_level_yaw:
        tilt = np.arccos(np.clip(transforms[:, 2, 2], -1., 1.))
        yaw = np.arctan2(transforms[:, 1, 0], transforms[:, 0, 0])
        result["max_held_rotation_deg"] = float(np.rad2deg(tilt).max())
        result["max_held_yaw_change_deg"] = float(np.rad2deg(abs(yaw)).max())
    return result


def compile_plan(intent, scene, initial_joints, bin_offset=(0, 0), yaw=None):
    validate_intent(intent)
    j = np.asarray(initial_joints)
    forward = j[11] - j[8]
    forward[2] = 0
    forward /= np.linalg.norm(forward)
    leg_length = np.linalg.norm(j[2] - j[5]) + np.linalg.norm(j[5] - j[8])
    distance = float(np.clip(0.4 * leg_length, 0.29, 0.38))
    position = j[11].copy() + forward * distance
    position[2] = 0
    position[:2] += bin_offset
    if yaw is None:
        # Native pedal points -Y; orient it towards the standing person.
        towards_person = -forward
        yaw = float(np.arctan2(towards_person[0], -towards_person[1]))
    pedal, lid = scene.opening_angle()
    pace = {"slow": 1.3, "normal": 1.0, "fast": 0.9}[intent["pace"]]
    duration = float(intent.get("duration_seconds") or 8 * pace)
    scale = duration / 8
    # Operator profiles are reusable timing policies; numerical contact targets are
    # instantiated from the scene and the person's geometry below/in the generator.
    boundaries = np.array([0, 0.85, 1.85, 2.4, 3.75, 4.65, 5.55, 6.0, 8.0]) * scale
    stages = [
        {"operator": op, "start": float(boundaries[i]), "end": float(boundaries[i + 1])}
        for i, op in enumerate(OPS)
    ]
    w = {
        k: (np.array(v) * scale).tolist()
        for k, v in {
            "press": [1.85, 2.4],
            "unpress": [5.55, 6.0],
            "foot_in": [1.0, 1.65],
            "foot_out": [5.8, 6.65],
            "lift_in": [0.85, 1.25, 1.55, 1.85],
            "lift_out": [5.5, 5.9, 6.25, 6.8],
            "hand_in": [2.25, 3.75],
            "hand_out": [4.65, 5.55],
            "foot_hold": [1.85, 5.5],
            "finger_release": [4.15, 4.40],
        }.items()
    }
    # Release point is above the bin opening and below neither lid nor rim. Actual
    # wrist target is subsequently solved using the optimized object-relative grip.
    opening_center = scene.release_center
    targets = {
        "paper_release_local_m": [*opening_center, float(scene.upper[2] + 0.38)],
        "release_corridor_radius_m": scene.corridor_radius(pedal),
        "foot_target_offset_bin_m": [0.0, 0.0, 0.0],
        "arm_target_offset_world_m": [0.0, 0.0, 0.0],
        "support_foot_correction_world_m": None,
        "foot_curve_offset_world_m": None,
        "foot_clearance_m": float(
            max(0.095, 3 * scene.model.geom_size[scene.model.geom("pedal_geom").id, 2])
        ),
        "pedal_contact_uv": [0.0, 0.0],
    }
    plan = {
        "schema_version": 1,
        "intent": intent,
        "stages": stages,
        "windows": w,
        "assets": {"scene": str(scene.path), "geometry": str(scene.geometry)},
        "duration_seconds": duration,
        "release_seconds": float(4.15 * scale),
        "deposit_motion": {
            "mode": "supported_grasp_then_gravity_drop",
            "max_held_rotation_deg": 15.0,
            **({"max_held_yaw_change_deg": 45.0} if intent["object"] in ("can", "bottle") else {}),
            "max_held_angular_speed_deg_s": 90.0,
            "max_speed_during_opening_m_s": 0.12,
        },
        "bin_position": position.tolist(),
        "bin_yaw_rad": yaw,
        "mechanism": {
            **scene.descriptor()["mechanism"],
            "open_pedal_rad": pedal,
            "open_lid_rad": lid,
        },
        "targets": targets,
        "contacts": [
            {
                "effector": "left_sole",
                "target": "floor",
                "interval": [0, duration],
                "kind": "support",
            },
            {
                "effector": "right_sole",
                "target": "pedal_geom",
                "interval": w["foot_hold"].copy(),
                "kind": "surface",
            },
            {
                "effector": "right_hand",
                "target": intent["object"],
                "interval": [0, float(4.15 * scale)],
                "kind": "optimized_grasp",
                "opening_allowed_after": "release",
                **({
                    "style": "palm_supported_wrap",
                    "contact_region": "cylindrical_sidewall",
                    "minimum_opposing_long_fingers": 2,
                    "palm_orientation": "toward_torso_midline",
                    "hand_commands": ["hold", "open"],
                } if intent["object"] in CYLINDRICAL_OBJECTS else {
                    "style": "enclosing_power_grasp",
                    "required_thumb_opposition": True,
                    "minimum_contact_digits": 3,
                }),
            },
            {
                "effector": intent["object"],
                "target": "bin_interior",
                "interval": [float(4.15 * scale), duration],
                "kind": "containment",
            },
        ],
        "dependencies": [
            "hold_before_transport",
            "step_before_press",
            "lid_open_before_release",
            "paper_inside_before_lid_closes",
            "hand_clear_before_unpress",
        ],
        "generation": "SMPL-X contact optimization, mesh grasp fitting and smooth release",
        "neural_whole_body_from_text": False,
        "physics_simulation": False,
    }
    validate_plan(plan, scene)
    return plan


def validate_plan(plan, scene):
    validate_intent(plan["intent"])
    if [s["operator"] for s in plan["stages"]] != OPS:
        raise ValueError("Invalid task dependency order")
    for i, stage in enumerate(plan["stages"]):
        if stage["end"] <= stage["start"] or (
            i and abs(stage["start"] - plan["stages"][i - 1]["end"]) > 1e-8
        ):
            raise ValueError("Non-contiguous stage schedule")
    p, l = plan["mechanism"]["open_pedal_rad"], plan["mechanism"]["open_lid_rad"]
    if not (scene.model.jnt_range[scene.pedal, 0] <= p <= scene.model.jnt_range[scene.pedal, 1]):
        raise ValueError("Pedal outside legal joint range")
    if abs(np.polynomial.polynomial.polyval(p, scene.polynomial) - l) > 1e-8:
        raise ValueError("Plan violates the native mechanism equality")
    w = plan["windows"]
    if not w["press"][1] < plan["release_seconds"] < w["unpress"][0]:
        raise ValueError("Release requires the pedal already pressed and held")
    if plan.get("deposit_motion") and not (
        w["hand_in"][1] < w["finger_release"][0] < w["finger_release"][1] < w["hand_out"][0]
    ):
        raise ValueError("A gravity deposit requires a stationary hand during release")
    # Do not silently clamp a task that requires navigation: that operator is not implemented.
    if np.linalg.norm(plan["targets"]["foot_target_offset_bin_m"]) > 0.12:
        raise ValueError("Contact repair exceeds local standing reach envelope")
    curve = plan["targets"].get("foot_curve_offset_world_m")
    if curve is not None and np.linalg.norm(curve, axis=-1).max() > 0.12:
        raise ValueError("Time-varying contact repair exceeds the local reach envelope")
    return plan


def repaired_plan(plan, feedback, scene):
    """Apply measured surface residuals. No task-specific hand-tuned centimetres."""
    new = copy.deepcopy(plan)
    actions = []
    foot = np.asarray(new["targets"]["foot_target_offset_bin_m"])
    yaw = plan["bin_yaw_rad"]
    rotation = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    failures = feedback["failures"]
    body_collision = feedback.get("body_collisions")
    if body_collision and any(f["code"] in {"bottle_body_collision", "right_arm_body_self_collision"}
                              for f in failures):
        measured = np.asarray(body_collision["carry_repair_offset_world_m"])
        if np.linalg.norm(measured) > 0:
            previous = np.asarray(new["targets"].get("carry_separation_world_m", [0., 0., 0.]))
            new["targets"]["carry_separation_world_m"] = (previous + measured).tolist()
            actions.append({"target": "carrying_arm", "reason": "separate_from_body_mesh",
                            "delta_world_m": measured.tolist()})
    if any(f["code"] == "foot_wall_crossing" for f in failures):
        crossing = feedback["right_foot_front_wall_crossing"]
        delta = np.asarray(crossing["escape_direction_world"]) * (
            (crossing["depth_m"] + 0.001) / max(0.15, crossing["foot_phase"])
        )
        foot += rotation.T @ delta
        actions.append(
            {
                "target": "right_sole",
                "reason": "outside_front_wall_halfspace",
                "delta_world_m": delta.tolist(),
            }
        )
    elif (
        any(f["code"] == "human_prop_penetration" for f in failures)
        and feedback["max_human_prop_vertex_penetration"].get("geom") != "pedal_geom"
    ):
        worst = feedback["max_human_prop_vertex_penetration"]
        if worst.get("body_part") == "right_foot":
            delta = np.asarray(worst["escape_direction_world"]) * (worst["depth_m"] + 0.001)
            foot += rotation.T @ delta
            actions.append(
                {
                    "target": "right_sole",
                    "reason": "collision",
                    "delta_world_m": delta.tolist(),
                }
            )
        else:
            raise ValueError(
                "Collision is outside the locally repairable right foot; candidate rejected"
            )
    contact_failure = any(f["code"] == "pedal_contact_gap" for f in failures)
    pedal_collision = (
        any(f["code"] == "human_prop_penetration" for f in failures)
        and feedback["max_human_prop_vertex_penetration"].get("geom") == "pedal_geom"
    )
    wall_failure = any(f["code"] == "foot_wall_crossing" for f in failures)
    if (
        (contact_failure or pedal_collision)
        and not wall_failure
        and "held_contact_frames" in feedback
    ):
        frames = np.asarray(feedback["held_contact_frames"])
        if not frames.size or any(g is None for g in feedback["held_foot_signed_gaps_m"]):
            raise ValueError("No visible contact patch for a local surface repair")
        gaps = np.asarray(feedback["held_foot_signed_gaps_m"])
        depth = np.asarray(feedback["held_pedal_penetrations_m"])
        tolerance = feedback["tolerance_m"]
        # Correct the whole contact curve: a constant offset that fixes the held
        # pose may penetrate the initially flat pedal during its depression.
        magnitude = np.maximum(tolerance / 3 - gaps, depth - tolerance + tolerance / 10)
        normal = np.asarray(feedback["held_pedal_normals_world"])
        samples = magnitude[:, None] * normal
        count = feedback["frames"]
        curve = np.column_stack(
            [np.interp(np.arange(count), frames, samples[:, axis]) for axis in range(3)]
        )
        previous = new["targets"].get("foot_curve_offset_world_m")
        if previous is not None:
            curve += np.asarray(previous)
        new["targets"]["foot_curve_offset_world_m"] = curve.tolist()
        actions.append(
            {
                "target": "right_sole",
                "reason": "time_varying_pedal_surface",
                "max_normal_adjustment_m": float(np.abs(magnitude).max()),
                "contact_frames": len(frames),
            }
        )
    elif contact_failure and not wall_failure:
        gap = feedback["held_foot_signed_gap_median_m"]
        if gap is None:
            raise ValueError("Foot misses pedal patch; resampling/locomotion is required")
        # Vertical gap closes along the mean native pedal normal, not a global Z assumption.
        normal = np.asarray(feedback["held_pedal_normal_world"])
        delta = normal * (-gap)
        foot += rotation.T @ delta
        actions.append(
            {
                "target": "right_sole",
                "reason": "contact_gap",
                "delta_world_m": delta.tolist(),
            }
        )
    release_failure = any(f["code"] in {"paper_outside", "paper_prop_penetration"} for f in failures)
    clearance = feedback.get("release_clearance")
    last_settle = new["targets"].get("settling_before_detachment_world_m")
    if release_failure and clearance and not np.allclose(clearance["settling_offset_world_m"], last_settle or [0, 0, 0]):
        settle = clearance["settling_offset_world_m"]
        new["targets"]["settling_before_detachment_world_m"] = settle
        actions.append({"target": "bottle", "reason": "align_fall_after_grip_settles",
                        "settling_world_m": settle})
    elif any(f["code"] == "paper_outside" for f in failures):
        delta = np.asarray(feedback["paper_release_center_error_world_m"])
        if clearance:
            delta[2] = 0.0
        new["targets"]["arm_target_offset_world_m"] = (
            np.asarray(new["targets"]["arm_target_offset_world_m"]) - delta
        ).tolist()
        actions.append(
            {
                "target": "right_wrist",
                "reason": "release_corridor",
                "delta_world_m": (-delta).tolist(),
            }
        )
    if any(f["code"] == "support_foot_motion" for f in failures):
        if feedback["left_support_max_slip_m"] > 0.02:
            raise ValueError("Support foot slips beyond local vertical repair envelope")
        gaps = np.asarray(feedback["left_support_signed_gap_per_frame_m"])
        delta = np.zeros((len(gaps), 3))
        delta[:, 2] = -gaps
        previous = new["targets"].get("support_foot_correction_world_m")
        if previous is not None:
            delta += np.asarray(previous)
        new["targets"]["support_foot_correction_world_m"] = delta.tolist()
        actions.append(
            {
                "target": "left_sole",
                "reason": "floor_contact",
                "max_vertical_adjustment_m": float(np.abs(gaps).max()),
            }
        )
    if not actions:
        raise ValueError("No validated local repair exists for these failures")
    new["targets"]["foot_target_offset_bin_m"] = foot.tolist()
    validate_plan(new, scene)
    return new, actions


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
