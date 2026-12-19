"""Geometry-driven tabletop candidates. No object targets after registration."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from .contact_regions import collision_ids, pad_distances
from .grasp import DIGITS


def resting_transform(vertices, centroid, *, transverse=True, reverse=False, alternative=False):
    """Level the nearest stable hull face and align its footprint with the pads.

    Inputs are world offsets from the free joint. Project the centre of mass
    onto each triangle, using a small tolerance at shared edges.
    """
    vertices = np.asarray(vertices, dtype=float)
    try:
        hull = ConvexHull(vertices)
    except QhullError as exc:
        raise ValueError("A volumetric collision hull is required") from exc
    normals = hull.equations[:, :3]
    triangles = vertices[hull.simplices]
    edges = np.roll(triangles, -1, axis=1) - triangles
    inward = np.cross(normals[:, None], edges)
    inward *= np.sign(
        np.sum(inward * (triangles.mean(axis=1, keepdims=True) - triangles), axis=2, keepdims=True)
    )
    distance = np.sum(inward * (centroid - triangles), axis=2)
    margin = np.min(distance / np.maximum(np.linalg.norm(inward, axis=2), 1e-9), axis=1)
    allowed = (margin >= -1e-6) & (normals[:, 2] < -0.55)
    if not allowed.any():
        raise ValueError("No nearby stable support on the mesh hull")
    rank = -normals[:, 2] + 1.5 * np.clip(margin, 0, 0.02)
    if alternative == "side":
        valid = (margin >= -1e-6) & (abs(normals[:, 2]) < 0.65)
        if not valid.any():
            raise ValueError("No balanced side face")
        height = -np.sum(normals * centroid, axis=1) - hull.equations[:, 3]
        rank = 4 * np.minimum(margin, 0.01) - abs(height - 0.034)
        allowed = valid
    elif alternative:
        # When a low resting profile gives no space for the pads, test a different
        # balanced face. Keep the original mesh, scale, centre of mass and support.
        other = (margin >= -1e-7) & (normals[:, 2] > -0.8)
        if other.any():
            height = -np.sum(normals * centroid, axis=1) - hull.equations[:, 3]
            rank = 6 * np.minimum(margin, 0.015) - abs(height - 0.034) + 0.018 * normals[:, 2]
            allowed = other
    normal = normals[np.argmax(np.where(allowed, rank, -np.inf))]
    axis = np.cross(normal, [0.0, 0.0, -1.0])
    if np.linalg.norm(axis) < 1e-10 and normal[2] > 0:
        level = Rotation.from_euler("x", np.pi)
    else:
        level = Rotation.from_rotvec(
            axis * np.arccos(np.clip(-normal[2], -1.0, 1.0)) / max(np.linalg.norm(axis), 1e-12)
        )
    points = level.apply(vertices[hull.vertices])
    if alternative == "side":
        short = np.linalg.eigh(np.cov(points[:, :2].T))[1][:, 0]
        return Rotation.from_euler("z", -np.arctan2(short[1], short[0]) + np.pi * reverse) * level
    # Minimum-area rectangle of the footprint, invariant to mesh tessellation.
    xy = points[ConvexHull(points[:, :2]).vertices, :2]
    boundary = np.roll(xy, -1, axis=0) - xy
    angles = np.arctan2(boundary[:, 1], boundary[:, 0])
    axes = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    widths = np.ptp(xy @ axes.T, axis=0)
    heights = np.ptp(xy @ np.stack([-axes[:, 1], axes[:, 0]]), axis=0)
    i = np.argmin(widths * heights)
    yaw = -angles[i] + np.pi / 2 * ((widths[i] > heights[i]) == transverse)
    yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2 + np.pi * reverse
    return Rotation.from_euler("z", yaw) * level


def register(model, pose, geom, address, reverse=False, alternative=False):
    """Change the initial attitude about the mesh origin, keeping support height."""
    import mujoco as mj

    from .mesh_grasp import _mesh_offsets

    data = mj.MjData(model)
    data.qpos[:] = pose
    mj.mj_fwdPosition(model, data)
    origin = pose[address : address + 3]
    vertices = _mesh_offsets(model, pose, geom) + (data.geom_xpos[geom] - origin)
    centre = data.xipos[model.geom_bodyid[geom]] - origin
    turn = resting_transform(vertices, centre, reverse=reverse, alternative=alternative)
    adjusted = turn.apply(vertices)
    rot = Rotation.from_quat(pose[address + 3 : address + 7], scalar_first=True)
    result = pose[address : address + 7].copy()
    result[3:] = (turn * rot).as_quat(scalar_first=True)
    result[2] += vertices[:, 2].min() - adjusted[:, 2].min()
    return result, adjusted


def fit_pinch(
    model,
    pose,
    side,
    geom,
    address,
    vertices,
    pitch,
    preload,
    *,
    deep=False,
    balanced=False,
    patch=None,
):
    """Jointly fit O6 closure and object translation with pad and support costs."""
    import mujoco as mj

    from .mesh_grasp import _couple, _motors

    data = mj.MjData(model)
    data.qpos[:] = pose
    mj.mj_fwdPosition(model, data)
    palm = model.body(side + "_o6_hand_base_link").id
    motors = _motors(model, side)
    axes = data.xmat[palm].reshape(3, 3).copy()
    pos = data.xpos[palm].copy()
    wrist = Rotation.from_euler("y", np.pi / 2 + pitch).as_matrix()
    relative = axes @ wrist.T
    rot = Rotation.from_quat(pose[address + 3 : address + 7], scalar_first=True)
    data.qpos[address + 3 : address + 7] = (Rotation.from_matrix(relative) * rot).as_quat(
        scalar_first=True
    )
    pads = []
    tips = []
    for digit in DIGITS:
        body = model.body(f"{side}_o6_{digit}_distal").id
        g = int(np.flatnonzero((model.geom_bodyid == body) & (model.geom_contype != 0))[0])
        pads.append(g)
        mesh = model.geom_dataid[g]
        start = model.mesh_vertadr[mesh]
        v = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
        tips.append(v[ConvexHull(v).vertices].astype(float))
    width, length, height = np.ptp(vertices, axis=0)
    count = int(np.clip(np.rint(length / 0.019), 1, 4))
    shift = np.zeros(3)
    if patch is not None:
        shift, width, count = patch
        vertices = vertices - shift
        height = max(0.008, -2 * vertices[:, 2].min())
    selected = np.arange(1 + count)
    sign = 1 if side == "right" else -1
    offset = np.array(
        [0.101, sign * (0.013 if count <= 2 else 0.003), -max(0.081, 0.097 - height * 0.43)]
    )
    if deep:
        offset[2] = -max(0.057, 0.098 - height * 0.5)
    if balanced:
        offset[2] = -max(0.073, 0.098 - height * 0.46)
    seed = np.r_[1.26, 0.32, 0.59, 0.57, 0.50, 0.43, offset]
    low, high = model.jnt_range[motors].T
    if width > 0.045:
        seed[1:6] -= 0.16
    lower = np.r_[low, 0.062, -0.05, -0.128]
    upper = np.r_[high, 0.144, 0.05, -0.051]
    bottom = vertices[:, 2].min()
    parts = collision_ids(model, model.geom_bodyid[geom])

    def residual(x):
        _couple(model, data.qpos, motors, x[:6])
        data.qpos[address : address + 3] = pos + relative @ (x[6:] - shift)
        mj.mj_fwdPosition(model, data)
        gaps = pad_distances(model, data, pads, parts, 0.08)
        clearance = []
        z = relative[:, 2]
        for g, v in zip(pads, tips, strict=True):
            lowest = (data.geom_xpos[g] - pos) @ z + (
                v @ (data.geom_xmat[g].reshape(3, 3).T @ z)
            ).min()
            clearance.append(lowest - x[8] - bottom)
        if deep:
            # Load distal pads on opposite sides rather than resting on the upper rim.
            z_cost = 0.38 * (np.array(clearance)[selected] - max(0.0015, 0.5 * height - 0.015))
            locations = (data.geom_xpos[pads] - pos) @ relative - x[6:]
            bias = np.maximum(
                0, 0.35 * width + np.r_[locations[0, 0], -locations[1 : count + 1, 0]]
            )
            balance = 0.12 * (locations[0, 1:] + locations[1 : count + 1, 1:].mean(axis=0))
            if balanced:
                z_cost = 0.22 * (np.array(clearance)[selected] - max(0.002, 0.5 * height - 0.004))
                bias *= 0.4
            extra = np.r_[z_cost, bias, balance]
            if patch is not None:
                # Distal phalanges are wider than the commanded negative gap.
                # Keep the thumb and the finger group near opposite patch ends.
                thumb = locations[0]
                fingers = locations[1 : count + 1].mean(axis=0)
                extra = np.r_[
                    extra,
                    0.14 * (thumb + [0.5 * width + 0.006, 0, 0]),
                    0.14 * (fingers - [0.5 * width + 0.006, 0, 0]),
                ]
        else:
            extra = []
        return np.r_[
            extra,
            gaps[selected] + preload,
            2 * np.minimum(gaps + preload * 1.2, 0),
            2 * np.minimum(np.asarray(clearance) - 0.001, 0),
            0.001 * (x[:6] - seed[:6]),
            0.05 * (x[6:] - offset),
            0.014 * (x[0] - seed[0]),
        ]

    fit = least_squares(
        residual,
        np.clip(seed, lower, upper),
        bounds=(lower, upper),
        max_nfev=38,
        diff_step=0.00015,
        x_scale="jac",
    )
    # The contact block is followed by two five-pad penalties and ten prior terms.
    costs = residual(fit.x)[-(len(selected) + 2 * len(pads) + 10) :]
    if max(abs(costs[:2])) > 0.002:
        raise ValueError("No opposing thumb and finger solution on the support")
    return np.r_[fit.x[:6], wrist.T @ (fit.x[6:] - shift)], wrist, costs[: len(selected)]
