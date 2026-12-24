"""Read the 30 Hz InterAct ground truth used for ChoreoGrip evaluation."""

import json
import os
from multiprocessing import Pool
from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .geometry import mesh
from .motion import ROBOT, SCALE, directions, norm, rotate, smooth, solve_targets
from .variety import windows


def frame(left, up):
    y = norm(left)
    x = norm(np.cross(y, up))
    return rotate(np.stack([x, y, np.cross(x, y)], axis=-1))


def targets(u, vertices):
    raw = u[:, :156].reshape(-1, 52, 3)[:, :, [2, 0, 1]] * SCALE
    p = smooth(raw, 1.15)
    left = p[:, 1] - p[:, 2]
    root = frame(left, p[:, 3] - p[:, 0])
    chest = frame(p[:, 16] - p[:, 17], p[:, 12] - p[:, 6])
    a = norm(u[:, -9:-6])
    v = u[:, -6:-3]
    b = norm(v - (a * v).sum(1, keepdims=True) * a)
    rot = rotate(np.stack([a, b, np.cross(a, b)], axis=1)[:, [2, 0, 1]])
    c = smooth(u[:, [-1, -3, -2]] * SCALE, 1.15)
    bottom = c[:, 2] + (rot[:, 2] @ vertices.T).min(axis=1)
    c[:, 2] -= np.minimum(0, bottom)
    feet = p[:, 7:9].copy()
    feet[:, :, 2] -= feet[:, :, 2].min(1, keepdims=True) - 0.044
    front = norm(p[:, 10:12] - p[:, 7:9])
    front[:, :, 2] = np.clip(front[:, :, 2] + 0.28, -0.45, 0.18)
    fingers = np.stack([p[:, 22:37], p[:, 37:52]], axis=1)
    knuckles = fingers[:, :, ::3].mean(2)
    palm = knuckles + 0.014 * norm(knuckles - p[:, 20:22])
    local = (palm - c[:, None]) @ rot
    distance, index = cKDTree(vertices).query(local)
    weight = smooth(np.clip((0.115 - distance) / 0.075, 0, 1), 1.8)
    site = c[:, None] + vertices[index] @ rot.transpose(0, 2, 1)
    palm += weight[..., None] * (site + 0.017 * norm(palm - site) - palm)
    bend = norm(fingers[:, :, 1::3] - fingers[:, :, ::3])
    close = 1 - (bend * norm(knuckles - p[:, 20:22])[:, :, None]).sum(-1).mean(2)
    grip = smooth(np.clip(0.14 + 0.4 * weight + 0.4 * close, 0.1, 0.94), 1.7)
    return p, root, chest, feet, norm(front), palm, directions(p), weight, grip, c, rot


def run(job):
    src, obj, path, key = job
    root = Path(os.environ["W"])
    model = Path(os.environ["D"]) / src / "objects" / obj / (obj + ".obj")
    geom = trimesh.load(model, force="mesh", process=False)
    vertices = geom.vertices * SCALE
    with np.load(path) as f:
        u = f["motion"].astype(float)
    goals = targets(u, vertices)
    handle = None
    if obj in ("pan", "tennis", "dumbbell"):
        side = int(goals[7].mean(axis=0).argmax())
        hand = goals[5][:, side]
        c, rot = goals[-2:]
        axis = rot[:, :, 0]
        offset = {"pan": -0.165, "tennis": -0.211, "dumbbell": 0.0}[obj]
        local = vertices[np.abs(vertices[:, 0] - offset) < 0.024]
        anchor = np.array([offset, 0.0, 0.0])
        if len(local):
            anchor[1:] = (local[:, 1:].min(0) + local[:, 1:].max(0)) / 2
        center = c + rot @ anchor
        sign = 1 if np.median(((hand - goals[0][:, 20 + side]) * axis).sum(1)) > 0 else -1
        if obj == "dumbbell":
            sign = 1 if np.median(axis[:, 2]) > 0 else -1
        handle = side, center, axis * sign
        goals[8][:, side] = 0.87
    solve_targets(Path(key), goals, handle)
    m = mj.MjModel.from_xml_path(str(ROBOT))
    d = mj.MjData(m)
    with np.load(root / "motions" / (key + ".npz")) as data:
        x = np.empty((len(u), m.nbody + 1, 3, 4), "f")
        for i, q in enumerate(data["qpos"]):
            d.qpos[:] = q
            mj.mj_kinematics(m, d)
            x[i, :-1, :, :3] = d.xmat.reshape(-1, 3, 3)
            x[i, :-1, :, 3] = d.xpos
        x[:, -1, :, :3] = data["object_rot"]
        x[:, -1, :, 3] = data["object_xyz"]
        if handle is not None:
            x[:, -1, :, 3] += smooth(data["palm_error"][:, side], 1.0)
        starts = windows(data, 105)
        err = np.linalg.norm(data["palm_error"], axis=-1)
        if not starts:
            return None

        def quality(t):
            s = slice(t, t + 105)
            return float(np.quantile(err[s][data["contact"][s] > 0.6], 0.95))

        t = starts[0]
        np.save(root / (key + ".npy"), x)
        v, f = mesh(vertices, geom.faces, [1, 1, 1], m.nbody)
        np.savez(root / (key + ".npz"), v=v.astype("f"), f=f.astype("i"))
        return {
            "key": key,
            "source": str(path),
            "obj": obj,
            "mesh": str(model),
            "start": t,
            "p95": quality(t),
            "span": float(np.linalg.norm(np.ptp(x[t : t + 105, -1, :, 3], axis=0))),
        }


def main():
    root = Path(os.environ["W"])
    os.environ["O"] = str(root)
    jobs = []
    for obj in (
        "broom",
        "tennis",
        "dumbbell",
        "kettlebell",
        "pan",
        "skateboard",
        "book",
        "pillow",
        "tripod",
        "floorlamp",
        "smalltable",
        "woodchair",
        "largetable",
    ):
        src = (
            "neuraldome"
            if obj in ("book", "pillow")
            else "omomo"
            if obj in ("tripod", "floorlamp", "smalltable", "woodchair", "largetable")
            else "imhd"
        )
        paths = sorted(
            (Path(os.environ["D"]) / src / "sequences_canonical").glob("*_" + obj + "_*/data.npz")
        )
        for i, path in enumerate(paths[:12]):
            if len(np.load(path)["motion"]) >= 105:
                jobs.append((src, obj, path, f"gt{obj}v{i}"))
    with Pool(12) as pool:
        result = [v for v in pool.map(run, jobs) if v]
    (root / "interact.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
