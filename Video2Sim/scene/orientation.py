"""Resolve grounded object yaw from visible asset landmarks, then audit their replay."""

import copy
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .contact_placement import robot_headings
from .specification import vector

PROMPT = Path(__file__).parents[1] / "prompts/orientation.txt"
POINTS = {
    "center": (0, 0, 0),
    "left": (-1, 0, 0),
    "right": (1, 0, 0),
    "near": (0, -1, 0),
    "far": (0, 1, 0),
    "top": (0, 0, 1),
    "bottom": (0, 0, -1),
}


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def landmarks(obj):
    """Expose part geometry IDs and their bounds, independent of the proposed world yaw."""
    return [
        {
            "id": part["id"],
            "parent": part.get("parent"),
            "position_m": part["position_m"],
            "joint": part.get("joint"),
            "geometry": [
                {k: geom[k] for k in ("shape", "size_m", "position_m", "rgba")}
                for geom in part["geometry"]
            ],
        }
        for part in obj["parts"]
    ]


def validate_evidence(result, objects, frames):
    if result.get("schema") != "yanling.orientation-evidence.v1":
        raise ValueError("Invalid orientation evidence schema")
    observations = result.get("observations")
    if not isinstance(observations, list) or len(observations) > 384:
        raise ValueError("Invalid orientation observation count")
    parts = {o["id"]: {p["id"]: p["geometry"] for p in o["parts"]} for o in objects}
    seen = set()
    for obs in observations:
        geom = parts[obs["object"]][obs["part"]]
        index = obs["geometry"]
        marker = (obs["object"], obs["frame"], obs["part"], index, obs["point"])
        if (
            type(index) is not int
            or not 0 <= index < len(geom)
            or obs["frame"] not in frames
            or obs["point"] not in POINTS
            or marker in seen
            or not isinstance(obs.get("evidence"), str)
            or not obs["evidence"].strip()
        ):
            raise ValueError("A landmark needs a unique visible frame and a known asset point")
        if not all(0 <= value <= 1 for value in vector(obs["uv"], 2, 1)):
            raise ValueError("Landmark coordinates must lie within the image")
        seen.add(marker)


def local_point(obj, obs, time):
    """Apply the same nested joint geometry used by the MuJoCo scene compiler."""
    bodies = {}
    keyframes = obj.get("keyframes", [])
    key_times = [key["time_s"] for key in keyframes]
    for part in obj["parts"]:
        parent_position, parent_rotation = bodies.get(
            part.get("parent"), (np.zeros(3), Rotation.identity())
        )
        pos = np.asarray(part["position_m"], dtype=float)
        rotation = parent_rotation
        if joint := part.get("joint"):
            axis = np.asarray(joint["axis"], dtype=float)
            axis /= np.linalg.norm(axis)
            value = np.interp(
                time, key_times, [key["joint_values"][part["id"]] for key in keyframes]
            )
            if joint["type"] == "slide":
                pos = pos + axis * value
            else:
                rotation = parent_rotation * Rotation.from_rotvec(axis * value)
        pos = parent_position + parent_rotation.apply(pos)
        bodies[part["id"]] = pos, rotation
        if part["id"] == obs["part"]:
            geom = part["geometry"][obs["geometry"]]
            point = (
                np.asarray(geom["position_m"])
                + 0.5 * np.asarray(geom["size_m"]) * POINTS[obs["point"]]
            )
            return pos + rotation.apply(point)
    raise ValueError("Landmark part not found")


def cameras(global_pose, camera_pose, actor_pelvis_z_up):
    """Recover the GVHMR world-to-camera transform from synchronized root poses."""
    world_to_camera = (
        Rotation.from_rotvec(camera_pose["global_orient"])
        * Rotation.from_rotvec(global_pose["global_orient"]).inv()
    )
    z_to_y = Rotation.from_euler("x", -90, degrees=True)
    # SMPL-X rotates around the subject's shaped rest pelvis, not transl's origin.
    pelvis = z_to_y.apply(actor_pelvis_z_up) - global_pose["transl"][0]
    shift = camera_pose["transl"] + pelvis - world_to_camera.apply(global_pose["transl"] + pelvis)
    return (world_to_camera * z_to_y).as_matrix(), shift, camera_pose["intrinsics"]


def camera_reprojection(camera, joints, actor_times, source_times, image_joints, image_size):
    """Check camera alignment against the independently detected ViTPose landmarks."""
    smpl, coco = (16, 17, 4, 5, 7, 8), (5, 6, 13, 14, 15, 16)
    source = joints[:, smpl].reshape(len(joints), -1).T
    world = np.stack([np.interp(source_times, actor_times, channel) for channel in source], axis=1)
    rot, shift, intrinsics = camera
    local = (
        np.einsum("tij,tkj->tki", rot, world.reshape(len(source_times), len(smpl), 3))
        + shift[:, None]
    )
    pixels = np.einsum("tij,tkj->tki", intrinsics, local)
    observed = image_joints[:, coco]
    visible = (observed[..., 2] >= 0.6) & (pixels[..., 2] > 0.05)
    if visible.sum() < 12:
        return {
            "passed": False,
            "reason": "insufficient_visible_body_landmarks",
            "samples": int(visible.sum()),
        }
    projected = pixels[visible, :2] / pixels[visible, 2, None]
    error = np.linalg.norm((projected - observed[visible, :2]) / image_size, axis=1)
    median, p90 = np.quantile(error, [0.5, 0.9])
    return {
        "passed": bool(median <= 0.035 and p90 <= 0.075),
        "samples": int(visible.sum()),
        "median_image_fraction": float(median),
        "p90_image_fraction": float(p90),
    }


def solve(spec, observations, frames, source_times, camera, *, max_pixel_error=0.025):
    """Fit XY and upright yaw, reject sparse, noisy and rotationally ambiguous fits."""
    spec = copy.deepcopy(spec)
    results = {}
    for obj in spec["objects"]:
        if obj["mobility"] == "free":
            continue
        rows = [row for row in observations if row["object"] == obj["id"]]
        results[obj["id"]] = _fit_object(obj, rows, frames, source_times, camera, max_pixel_error)
    return spec, results


def _fit_object(obj, rows, frames, source_times, camera, max_pixel_error):
    result = {"status": "unverified", "observations": len(rows)}
    indices = np.array([frames[row["frame"]] for row in rows], dtype=int)
    markers = {(row["part"], row["geometry"], row["point"]) for row in rows}
    unique_frames, observations_per_frame = np.unique(indices, return_counts=True)
    if len(markers) < 3 or len(unique_frames) < 3 or len(rows) < 7:
        result["reason"] = "insufficient_distinct_landmarks_or_frames"
        return result
    local = np.asarray(
        [
            local_point(obj, row, source_times[index])
            for row, index in zip(rows, indices, strict=True)
        ]
    )
    if np.linalg.matrix_rank(local[:, :2] - local[:, :2].mean(axis=0), tol=0.015) < 2:
        result["reason"] = "landmarks_do_not_span_the_horizontal_shape"
        return result
    observed = np.asarray([row["uv"] for row in rows])
    rot, trans, intrinsics, image_size = camera
    rot, trans, intrinsics = rot[indices], trans[indices], intrinsics[indices]
    base = np.asarray(obj["position_m"], dtype=float)
    original = Rotation.from_quat(np.asarray(obj["quaternion_wxyz"])[[1, 2, 3, 0]])
    eligible = unique_frames[
        (observations_per_frame >= 2) & (len(rows) - observations_per_frame >= 5)
    ]
    if not len(eligible):
        result["reason"] = "insufficient_held_out_landmarks"
        return result
    holdout = eligible[np.argmin(abs(eligible - unique_frames[len(unique_frames) // 2]))]
    validation = indices == holdout
    result["held_out_source_frame"] = int(holdout)

    def residual(params):
        world = (
            (Rotation.from_rotvec([0, 0, params[2]]) * original).apply(local)
            + base
            + [*params[:2], 0]
        )
        points = np.einsum("nij,nj->ni", rot, world) + trans
        pixels = np.einsum("nij,nj->ni", intrinsics, points)
        error = pixels[:, :2] / np.maximum(pixels[:, 2:], 0.05) / image_size - observed
        return error + np.maximum(0.05 - points[:, 2:], 0.0)

    def fit(seed):
        return least_squares(
            lambda p: residual(p)[~validation].ravel(),
            seed,
            bounds=([-0.6, -0.6, -2 * np.pi], [0.6, 0.6, 2 * np.pi]),
            loss="soft_l1",
            f_scale=0.01,
            max_nfev=100,
        )

    fits = [fit([0, 0, yaw]) for yaw in np.linspace(-np.pi, np.pi, 8, endpoint=False)]
    best = min(fits, key=lambda candidate: candidate.cost)
    errors = np.linalg.norm(residual(best.x), axis=1)
    held_out = float(np.max(errors[validation]))
    result["held_out_max_image_fraction"] = held_out
    result["fit_median_image_fraction"] = float(np.median(errors[~validation]))
    if (
        not best.success
        or held_out > max_pixel_error
        or result["fit_median_image_fraction"] > max_pixel_error
    ):
        result["reason"] = "landmarks_do_not_reproject"
        return result
    if any(
        abs(wrap(other.x[2] - best.x[2])) > np.deg2rad(30)
        and np.max(np.linalg.norm(residual(other.x), axis=1)) <= max_pixel_error
        for other in fits
    ):
        result["reason"] = "multiple_yaws_explain_observations"
        return result
    if np.min(np.linalg.svd(best.jac, compute_uv=False)) < 0.015:
        result["reason"] = "yaw_or_translation_underconstrained"
        return result
    position = (base + [*best.x[:2], 0]).tolist()
    quat = (Rotation.from_rotvec([0, 0, best.x[2]]) * original).as_quat()[[3, 0, 1, 2]].tolist()
    obj.update(position_m=position, quaternion_wxyz=quat)
    for frame in obj.get("keyframes", []):
        frame.update(position_m=position, quaternion_wxyz=quat)
    result.update(
        status="visual_reprojection_passed",
        yaw_correction_deg=float(np.degrees(wrap(best.x[2]))),
        position_xy_m=position[:2],
    )
    return result


def relative_audit(model, states, events, layout, human_xy, human_yaw, *, limit_deg):
    """Compare object yaw and bearing in the actor's frame at the same source phases."""
    heading = robot_headings(states)
    data = mujoco.MjData(model)
    checks = []
    for event in events:
        body = model.body(model.body_rootid[event["target_body"]])
        joint = body.jntadr[0]
        if not body.name.startswith("object_") or (
            joint >= 0 and model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE
        ):
            continue
        origin = layout.get(body.name)
        if origin is None:
            checks.append(
                {"object": body.name, "passed": False, "reason": "missing_source_registration"}
            )
            continue
        for frame in (event["start_frame"], event["end_frame"] - 1):
            if not 0 <= frame < len(states):
                checks.append(
                    {
                        "object": body.name,
                        "frame": frame,
                        "passed": False,
                        "reason": "missing_replay_frame",
                    }
                )
                continue
            data.qpos[:] = states[frame]
            mujoco.mj_kinematics(model, data)
            axes = data.xmat[body.id].reshape(3, 3)[:, 0]
            bearing = data.xpos[body.id, :2] - states[frame, :2]
            source_bearing = np.asarray(origin["source_position_xy_m"]) - human_xy[frame]
            delta = (
                np.arctan2(bearing[1], bearing[0])
                - heading[frame]
                - (np.arctan2(source_bearing[1], source_bearing[0]) - human_yaw[frame])
            )
            yaw_delta = (
                np.arctan2(axes[1], axes[0])
                - heading[frame]
                - (origin["source_heading_rad"] - human_yaw[frame])
            )
            bearing_error, yaw_error = abs(np.degrees(wrap([delta, yaw_delta])))
            checks.append(
                {
                    "object": body.name,
                    "frame": frame,
                    "event_id": event.get("event_id"),
                    "bearing_error_deg": float(bearing_error),
                    "yaw_error_deg": float(yaw_error),
                    "passed": bool(
                        min(np.linalg.norm(bearing), np.linalg.norm(source_bearing)) > 0.03
                        and max(bearing_error, yaw_error) <= limit_deg
                    ),
                }
            )
    return checks
