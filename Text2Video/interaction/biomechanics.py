"""Whole-body wrist refinement with anatomical-axis surrogates for SMPL-X."""

import hashlib
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from ..settings import ROOT

WRIST_LIMIT_DEG = np.array([60., 32., 24.])
WRIST_AXES = ("flexion_extension", "radial_ulnar_deviation", "axial_residual")
PUSH_WRIST_LIMIT_DEG = np.array([45., 24., 15.])
ELBOW_FLEXION_LIMIT_DEG = 130.
FOREARM_TWIST_LIMIT_DEG = 90.


def myoarm_profile(path):
    """Extract published MyoArm ranges without loading its muscle model."""
    root = ET.parse(path).getroot()
    names = {"wrist_flexion": "flexion_r", "wrist_deviation": "deviation_r",
             "forearm_rotation": "pro_sup_r", "elbow_flexion": "elbow_flexion_r"}
    ranges = {}
    for label, joint in names.items():
        element = root.find(f".//joint[@name='{joint}']")
        if element is None:
            raise ValueError(f"MyoArm range missing: {joint}")
        values = np.fromstring(element.get("range", ""), sep=" ")
        if values.shape != (2,) or not np.isfinite(values).all() or not values[0] < values[1]:
            raise ValueError(f"Invalid MyoArm range for {joint}")
        ranges[label] = np.rad2deg(values).tolist()
    return {"model": "MyoSim MyoArm joint ranges", "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "range_deg": ranges, "usage": "unsigned soft optimization prior"}


def configured_myoarm():
    path = Path(os.getenv("YANLING_MYOARM_CHAIN") or
                ROOT / "checkpoints/text-to-video/interaction/body/myo_sim/myoarm_r_chain.xml")
    return myoarm_profile(path) if path.is_file() or os.getenv("YANLING_MYOARM_CHAIN") else None


def wrist_basis(rest):
    """Map wrist local rotations onto anatomical directions inferred from rest joints."""
    longitudinal = rest[21] - rest[19]
    longitudinal /= np.linalg.norm(longitudinal)
    lateral = rest[40] - rest[46]
    lateral -= lateral.dot(longitudinal) * longitudinal
    lateral /= np.linalg.norm(lateral)
    return np.stack((lateral, np.cross(longitudinal, lateral), longitudinal), axis=-1)


def wrist_components(local_angles, basis):
    """Separate swing from forearm-axis twist in the wrist's neutral frame."""
    from scipy.spatial.transform import Rotation

    pose = Rotation.from_rotvec(local_angles)
    quaternion = pose.as_quat()
    axial = quaternion[:, :3] @ basis[:, 2]
    twist = 2 * np.arctan2(axial, quaternion[:, 3])
    twist = (twist + np.pi) % (2 * np.pi) - np.pi
    swing = pose * Rotation.from_rotvec(-twist[:, None] * basis[:, 2])
    return np.c_[swing.as_rotvec() @ basis[:, :2], twist]


def anatomical_wrist_report(local_angles, basis, frames, *, limits=WRIST_LIMIT_DEG):
    frames = np.asarray(frames, dtype=int)
    angles = np.abs(np.rad2deg(wrist_components(local_angles[frames], basis)))
    return {
        "model": "SMPL-X neutral anatomical-axis approximation",
        "maximum_deg": dict(zip(WRIST_AXES, angles.max(0).tolist(), strict=True)),
        "limits_deg": dict(zip(WRIST_AXES, limits.tolist(), strict=True)),
        "evaluated_frames": len(frames),
        "violation_frames": frames[np.any(angles > limits, axis=1)].tolist(),
        "myoarm_reference": configured_myoarm(),
    }


def anatomical_elbow_report(local_angles, basis):
    """Check signed flexion, off-axis swing and forearm twist independently."""
    components = np.rad2deg(wrist_components(local_angles, basis))
    off_axis, flexion, twist = components.T
    minimum_flexion, maximum_off_axis = -2., 5.
    violations = (
        (np.abs(off_axis) > maximum_off_axis) | (flexion < minimum_flexion) | (flexion > ELBOW_FLEXION_LIMIT_DEG)
        | (np.abs(twist) > FOREARM_TWIST_LIMIT_DEG)
    )
    return {
        "evaluated_frames": len(local_angles),
        "signed_flexion_range_deg": [float(flexion.min()), float(flexion.max())],
        "peak_off_axis_swing_deg": float(np.abs(off_axis).max()),
        "peak_forearm_twist_deg": float(np.abs(twist).max()),
        "violation_frames": np.flatnonzero(violations).tolist(),
        "limits_deg": {
            "signed_flexion": [minimum_flexion, ELBOW_FLEXION_LIMIT_DEG],
            "off_axis_swing": maximum_off_axis,
            "forearm_twist": FOREARM_TWIST_LIMIT_DEG,
        },
    }


def refine_reach(rest, parents, baseline_angles, baseline_roots, wrist_target, wrist_rotation,
                 active, *, medial_target=None, iterations=170, hinge_elbow=False, video_targets=None):
    """Optimize pelvis, legs, trunk and right arm while preserving both foot tracks."""
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle

    device = rest.device
    baseline = torch.as_tensor(baseline_angles, device=device)
    roots = torch.as_tensor(baseline_roots, device=device, dtype=baseline.dtype)
    target = torch.as_tensor(wrist_target, device=device, dtype=baseline.dtype)
    desired_r = torch.as_tensor(wrist_rotation, device=device, dtype=baseline.dtype)
    active = torch.as_tensor(active, device=device, dtype=baseline.dtype)
    parents = [int(index) for index in parents]
    offsets = rest[1:22] - rest[parents[1:22]]
    basis = torch.as_tensor(wrist_basis(rest.detach().cpu().numpy()), device=device, dtype=baseline.dtype)
    soft_limits = .82 * WRIST_LIMIT_DEG
    profile = configured_myoarm()
    if profile:
        ranges = profile["range_deg"]
        soft_limits[:2] = [max(map(abs, ranges[joint])) for joint in ("wrist_flexion", "wrist_deviation")]
    wrist_lim = torch.as_tensor(np.deg2rad(soft_limits), device=device, dtype=baseline.dtype)
    free = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 17, 19, 21]
    if video_targets is not None:
        from .video_condition import JOINTS

        target_points, weights = (torch.as_tensor(v, device=device, dtype=baseline.dtype)
                                  for v in video_targets)
        observed = weights.amax(dim=1)
        free += [13, 16, 18, 20]
    if hinge_elbow:
        free.remove(19)
    feet = [7, 8, 10, 11]
    if medial_target is not None:
        medial_target = torch.as_tensor(medial_target[:2], device=device, dtype=baseline.dtype)

    def fk(angles, position):
        local = axis_angle_to_matrix(angles)
        rr, pp = [local[:, 0]], [position]
        for j in range(1, 22):
            parent = parents[j]
            pp.append(pp[parent] + (rr[parent] @ offsets[j - 1, :, None])[..., 0])
            rr.append(rr[parent] @ local[:, j])
        return torch.stack(pp, dim=1), torch.stack(rr, dim=1)

    with torch.no_grad():
        start, start_r = fk(baseline, roots)
    delta = torch.nn.Parameter(torch.zeros_like(baseline[:, free]))
    shift = torch.nn.Parameter(torch.zeros_like(roots))
    parameters = [delta, shift]
    if hinge_elbow:
        components = wrist_components(baseline_angles[:, 19], basis.cpu().numpy())
        hinge = torch.as_tensor(components[:, 1:].copy(), device=device, dtype=baseline.dtype)
        hinge = torch.nn.Parameter(hinge)
        parameters.append(hinge)
        arm_weight = .22 + .78 * active
        delta_scale = active[:, None].expand(-1, len(free)).clone()
        for joint in (17, 21):
            delta_scale[:, free.index(joint)] = 1.
        limits = torch.as_tensor(np.deg2rad(PUSH_WRIST_LIMIT_DEG * [.94, .88, .94]),
                                 device=device, dtype=baseline.dtype)
        hinge_min = hinge.new_tensor([0., -np.deg2rad(FOREARM_TWIST_LIMIT_DEG)])
        hinge_max = hinge.new_tensor([np.deg2rad(ELBOW_FLEXION_LIMIT_DEG - 1.),
                                      np.deg2rad(FOREARM_TWIST_LIMIT_DEG)])
    else:
        arm_weight = active
        delta_scale = active[:, None]
    if video_targets is not None:
        delta_scale = torch.maximum(delta_scale.expand(-1, len(free)), observed[:, None])
    delta_limits = delta.new_tensor([
        1.4 if hinge_elbow and joint in (17, 21) else .62 if joint == 0 else .38
        for joint in free
    ])[None, :, None]
    optimizer = torch.optim.Adam(parameters, lr=.012)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, iterations, eta_min=.0005)

    def current():
        angles = baseline.clone()
        angles[:, free] += delta * delta_scale[..., None]
        shift_weight = active if video_targets is None else torch.maximum(active, observed)
        dr = shift * shift_weight[:, None]
        if hinge_elbow:
            elbow = hinge.clamp(hinge_min, hinge_max)
            flex = axis_angle_to_matrix(elbow[:, :1] * basis[:, 1])
            twist = axis_angle_to_matrix(elbow[:, 1:] * basis[:, 2])
            angles[:, 19] = matrix_to_axis_angle(flex @ twist)
            wrist = angles[:, 21].clone() @ basis
            angles[:, 21] = wrist.clamp(-limits, limits) @ basis.T
        return angles, dr

    for _ in range(iterations):
        angles, dr = current()
        pos, rot = fk(angles, roots + dr)
        wrist_error = ((pos[:, 21] - target).square().sum(1) * arm_weight).mean()
        rotation_error = ((rot[:, 21] - desired_r).square().sum((1, 2)) * arm_weight).mean()
        foot_error = (pos[:, feet] - start[:, feet]).square().mean()
        foot_rotation = (rot[:, feet] - start_r[:, feet]).square().mean()
        wrist_residual = ((angles[:, 21] @ basis).abs() - wrist_lim).relu().square().mean()
        # Avoid approaching full elbow extension when a torso shift can supply reach.
        upper = pos[:, 17] - pos[:, 19]
        lower = pos[:, 21] - pos[:, 19]
        straight = -(torch.nn.functional.normalize(upper, dim=1)
                     * torch.nn.functional.normalize(lower, dim=1)).sum(1)
        reach_reserve = ((straight - .98).relu().square() * active).mean()
        if profile:
            max_flex = np.deg2rad(ranges["elbow_flexion"][1])
            max_twist = np.deg2rad(max(map(abs, ranges["forearm_rotation"])))
            reach_reserve += ((np.cos(max_flex) - straight).relu().square() * active).mean()
            wrist_residual += ((angles[:, 19] @ basis[:, 2]).abs() - max_twist).relu().square().mean()
        jerk = delta.diff(n=2, dim=0).square().mean() + 5 * shift.diff(n=2, dim=0).square().mean()
        if hinge_elbow:
            jerk += hinge.diff(n=2, dim=0).square().mean()
            jerk += rot[:, [17, 19, 21]].diff(n=2, dim=0).square().mean()
        loss = (6500 * wrist_error + 45 * rotation_error + 120000 * foot_error + 280 * foot_rotation
                + 75 * wrist_residual + 70 * reach_reserve + 3 * delta.square().mean()
                + 90 * dr.square().mean() + 400 * jerk)
        if hinge_elbow:
            # Keep the trunk near its starting orientation while allowing a
            # small lean to support the reach.
            torso_rotation = (rot[:, [3, 9, 12]] - start_r[:, [3, 9, 12]]).square().mean()
            loss += 165 * torso_rotation
        if video_targets is not None:
            distance = (pos[:, JOINTS] - target_points).square().sum(-1)
            loss += 1800 * (weights * distance).mean()
        if medial_target is not None:
            medial = torch.nn.functional.normalize(pos[:, 1, :2] - pos[:, 2, :2], dim=-1)
            loss += 230 * (((medial - medial_target).square().sum(1)) * active).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            shift.clamp_(-.105, .105)
            delta.clamp_(-delta_limits, delta_limits)
            if hinge_elbow:
                hinge.clamp_(hinge_min, hinge_max)
        scheduler.step()
    with torch.no_grad():
        angles, dr = current()
        pos, rot = fk(angles, roots + dr)
    return tuple(value.detach().cpu().numpy() for value in (angles, dr, pos, rot))
