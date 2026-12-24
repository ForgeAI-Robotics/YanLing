"""Offline BEHAVE registration to G1/O6. Kinematics only, with paired object tracks."""

import os
from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

from ..retargeting.human_prior import directions

DATA = Path("checkpoints/behave")
ROBOT = Path("checkpoints/video-to-sim/assets/g1_o6/robot.xml")
CAM = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.0]])
BASIS = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0.0]])
ACTIVE = np.r_[7:29, 40:47]
SCALE = 0.785


def smooth(a, s=1.6):
    return gaussian_filter1d(a, s, axis=0, mode="nearest")


def norm(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-6)


def rotate(a):
    shape = a.shape
    return R.from_matrix(smooth(a).reshape(-1, 3, 3)).as_matrix().reshape(shape)


def skeleton(folder):
    h = np.load(folder / "smpl_fit_all.npz")
    obj = np.load(folder / "object_fit_all.npz")
    if not np.array_equal(h["frame_times"], obj["frame_times"]):
        raise ValueError(folder)
    st = np.load(DATA / "skeleton.npz")
    j = st["base"] + st["dirs"] @ h["betas"].mean(0)
    a = R.from_rotvec(h["poses"][:, :66].reshape(-1, 3)).as_matrix().reshape(-1, 22, 3, 3)
    p = np.empty(a.shape[:3])
    p[:, 0] = h["trans"] + j[0]
    for i in range(1, 22):
        parent = int(st["parent"][i])
        a[:, i] = a[:, parent] @ a[:, i]
        p[:, i] = p[:, parent] + a[:, parent] @ (j[i] - j[parent])
    # Estimate gravity from planted heels across the take.
    p = p @ CAM.T
    ankle = p[np.arange(len(p)), 7 + np.argmin(p[:, 7:9, 2], axis=1)]
    coef = np.linalg.lstsq(np.c_[ankle[:, :2], np.ones(len(p))], ankle[:, 2], rcond=None)[0]
    level = R.from_rotvec(
        [np.clip(-coef[1], -0.05, 0.05), np.clip(coef[0], -0.05, 0.05), 0]
    ).as_matrix()
    p = smooth(p @ level.T)
    a = rotate(level @ CAM @ a)
    center = smooth(obj["trans"] @ CAM.T @ level.T)
    orientation = rotate(level @ CAM @ R.from_rotvec(obj["angles"]).as_matrix())
    origin = np.median(p[:, 0], axis=0)
    ground = np.min(p[:, 7:9, 2], axis=1)
    origin[2] = np.median(ground) - 0.083
    p = (p - origin) * SCALE
    center = (center - origin) * SCALE
    category = folder.name.split("_")[2]
    mesh = trimesh.load(next((DATA / "objects" / category).glob("*.ply")), process=False)
    vertices = (mesh.vertices - mesh.vertices.mean(0)) * SCALE
    bottom = center[:, 2] + np.min(orientation[:, 2] @ vertices.T, axis=1)
    correction = np.clip(np.percentile(bottom, 3), -0.045, 0.045)
    center[:, 2] -= correction
    center[:, 2] += np.maximum(0, -(bottom - correction))
    return p, a, center, orientation, vertices, h["poses"][:, 66:].reshape(len(p), 2, 15, 3)


def goals(folder):
    p, a, c, o, v, h = skeleton(folder)
    # Human bone directions constrain the solver independently of robot limb lengths.
    bones = directions(p)
    root = a[:, 0] @ BASIS
    chest = a[:, 9] @ BASIS
    feet = p[:, 7:9].copy()
    feet[:, :, 2] = np.maximum(0.044, feet[:, :, 2] - 0.022)
    feet[:, :, 2] -= feet[:, :, 2].min(1, keepdims=True) - 0.044
    feet += root[:, None, :, 1] * np.array([0.033, -0.033])[None, :, None]
    front = norm((p[:, 10:12] - p[:, 7:9]) * [1, 1, 0.55])
    front[:, :, 2] = np.clip(front[:, :, 2] + 0.23, -0.65, 0.22)
    forward = norm(front)
    palm = p[:, 20:22] + a[:, 20:22, :, 0] * np.array([0.075, -0.075])[None, :, None]
    local = (palm - c[:, None]) @ o
    dist, ind = cKDTree(v).query(local)
    weight = smooth(np.clip((0.145 - dist) / 0.092, 0, 1), 3)
    point = c[:, None] + smooth(v[ind], 2) @ o.transpose(0, 2, 1)
    outward = norm(palm - point)
    target = palm + weight[..., None] * (point + 0.018 * outward - palm)
    grip = (smooth(np.linalg.norm(h[:, :, :12], axis=-1).mean(-1), 3) * 0.55 + 0.28 * weight).clip(
        0.12, 0.76
    )
    return p, root, chest, feet, forward, target, bones, weight, grip, c, o


def solve(folder):
    solve_targets(folder, goals(folder))


def solve_targets(folder, targets, handle=None):
    p, root, chest, feet, forward, palm, bones, weight, grip, c, o = targets
    m = mj.MjModel.from_xml_path(str(ROBOT))
    d = mj.MjData(m)
    # Position targets on articulated chains, including two points on each foot.
    keys = [
        "knee_link",
        "ankle_roll_link",
        "ankle_roll_link",
        "elbow_link",
        "wrist_yaw_link",
        "wrist_yaw_link",
    ]
    bodies = [m.body(s + "_" + k).id for s in ["left", "right"] for k in keys] + [
        m.body("torso_link").id
    ] * 2
    tips = np.array(
        [[0, 0, 0], [0, 0, 0], [0.15, 0, 0], [0, 0, 0], [0, 0, 0], [0.128, -0.018, 0]] * 2
        + [[0, 0, 0.31], [0.18, 0, 0]]
    )
    tips[11, 1] = 0.018
    joints = m.dof_jntid[ACTIVE - 1]
    mask = np.zeros((len(bodies), len(joints)))
    for i, b in enumerate(bodies):
        while b:
            mask[i, m.jnt_bodyid[joints] == b] = 1
            b = m.body_parentid[b]
    limits = m.jnt_range[joints].copy()
    limits[[3, 9], 0] = 0.02
    q = np.zeros((len(p), 58))
    q[:, :3] = p[:, 0]
    q[:, 2] += 0.04
    q[:, 3:7] = np.roll(R.from_matrix(root).as_quat(), 1, 1)
    for k, start in enumerate((29, 47)):
        q[:, start : start + 11] = grip[:, k, None] * [
            1.1,
            0.48,
            0.6,
            1,
            0.85,
            1,
            0.85,
            1,
            0.85,
            1,
            0.85,
        ]
    rest = np.zeros(29)
    rest[[0, 3, 4, 6, 9, 10, 16, 23]] = [-0.23, 0.42, -0.2, -0.23, 0.42, -0.2, 0.21, -0.21]
    rest[[18, 25]] = 1.1
    goal = np.zeros((len(p), len(bodies), 3))
    w = np.tile([1.8, 7, 3, 1.6, 1.2, 2.3] * 2 + [3.0, 2.0], (len(p), 1))
    for k in range(2):
        s = k * 6
        goal[:, s] = (
            p[:, 0] + root @ np.array([0, 0.109 * (-1) ** k, -0.115]) + bones[:, 1 + k * 4] * 0.302
        )
        goal[:, s + 1] = feet[:, k]
        goal[:, s + 2] = feet[:, k] + 0.15 * forward[:, k]
        shoulder = p[:, 0] + chest @ np.array([0, 0.148 * (-1) ** k, 0.30])
        goal[:, s + 3] = shoulder + 0.19 * bones[:, 3 + k * 4]
        goal[:, s + 4] = palm[:, k] - 0.114 * bones[:, 4 + k * 4]
        goal[:, s + 5] = palm[:, k]
        w[:, s + 5] += 6 * weight[:, k]
    if handle is not None:
        side, center, axis = handle
        k = side * 6 + 5
        tips[k] = [0.158, 0.033 if side else -0.033, 0]
        tips[k - 1] = tips[k] + [0, 0, 0.092]
        goal[:, k] = center
        goal[:, k - 1] = center + 0.092 * axis
        w[:, k - 1 : k + 1] = [5, 10]
        palm[:, side] = center
    goal[:, -2] = p[:, 0] + 0.36 * chest[:, :, 2]
    goal[:, -1] = p[:, 0] + 0.18 * chest[:, :, 0] + 0.053 * root[:, :, 2]
    anc = np.broadcast_to(np.eye(3), (len(bodies), 3, 3))
    reg = np.r_[np.full(3, 3.0), np.full(29, 0.09)]
    temp = np.r_[np.full(3, 1.4), np.full(29, 0.12)]
    diag = np.diag(reg**2 + temp**2 + 0.002)
    for t, row in enumerate(q):
        origin = row[:3].copy()
        want = np.r_[origin, rest]
        prev = (
            np.r_[origin + (q[t - 1, :3] - p[t - 1, 0] - [0, 0, 0.04]), q[t - 1, ACTIVE]]
            if t
            else want
        )
        y = prev.copy()
        for _ in range(16 if t == 0 else 4):
            row[:3] = y[:3]
            row[ACTIVE] = y[3:]
            d.qpos[:] = row
            mj.mj_kinematics(m, d)
            pts = d.xpos[bodies] + np.einsum("ijk,ik->ij", d.xmat[bodies].reshape(-1, 3, 3), tips)
            jac = np.cross(d.xaxis[joints], pts[:, None] - d.xanchor[joints]) * mask[:, :, None]
            mat = (
                np.concatenate((anc, jac.transpose(0, 2, 1)), axis=2) * w[t, :, None, None]
            ).reshape(-1, 32)
            err = ((goal[t] - pts) * w[t, :, None]).ravel()
            dy = np.linalg.solve(
                mat.T @ mat + diag, mat.T @ err + reg**2 * (want - y) + temp**2 * (prev - y)
            )
            y += dy.clip(-0.19, 0.19)
            y[3:] = y[3:].clip(*limits.T)
        row[:3] = y[:3]
        row[ACTIVE] = y[3:]
    q[:, 7:] = smooth(q[:, 7:], 1.7)
    q[:, :3] = smooth(q[:, :3], 1.2)
    ground = []
    hands = []
    for row in q:
        d.qpos[:] = row
        mj.mj_kinematics(m, d)
        feet_pos = d.xpos[[bodies[1], bodies[7]]]
        mats = d.xmat[[bodies[1], bodies[7]]].reshape(2, 3, 3)
        z = np.min(
            feet_pos[:, 2, None]
            + mats[:, 2]
            @ np.array([[-0.05, 0.12, 0.12, -0.05], [-0.03, -0.03, 0.03, 0.03], [-0.04] * 4])
        )
        ground.append(z)
        ids = [bodies[5], bodies[11]]
        hands.append(
            d.xpos[ids] + np.einsum("ijk,ik->ij", d.xmat[ids].reshape(-1, 3, 3), tips[[5, 11]])
        )
    q[:, 2] -= ground
    delta = np.array(hands) - palm
    delta[:, :, 2] -= np.asarray(ground)[:, None]
    path = Path(os.environ["O"]) / "motions"
    path.mkdir(exist_ok=True)
    np.savez_compressed(
        path / (folder.name + ".npz"),
        qpos=q,
        object_xyz=c,
        object_rot=o,
        contact=weight,
        palm_error=delta,
        fps=30,
    )
    print(
        folder.name,
        len(p),
        np.round(np.percentile(np.linalg.norm(delta, axis=2)[weight > 0.65], [50, 90]), 3)
        if weight.max() > 0.65
        else "no hands",
        flush=True,
    )


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(14) as pool:
        list(pool.map(solve, sorted(DATA.glob("Date01_*"))))
