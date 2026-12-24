"""Read previously recorded 50 Hz motor trials and bake their actual articulated props."""

import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from ..retargeting.wrench import grasp_manifold, load_support, object_load
from .geometry import mesh
from .physical import CASES, model

ROOT = Path(os.environ["W"])
FILES = {"pedal": "hold", "chair": "scene", "jug": "lock"}


def save_props(m, task):
    vertices = []
    faces = []
    offset = 0
    for i in np.flatnonzero((m.geom_bodyid >= 74) & (m.geom_rgba[:, 3] > 0) & (m.geom_group != 3)):
        b = m.geom_bodyid[i]
        k = m.geom_dataid[i]
        if k >= 0:
            a = m.mesh_vertadr[k]
            c = m.mesh_faceadr[k]
            v = m.mesh_vert[a : a + m.mesh_vertnum[k]]
            f = m.mesh_face[c : c + m.mesh_facenum[k]]
        else:
            assert m.geom_type[i] == mj.mjtGeom.mjGEOM_BOX
            v = trimesh.creation.box(extents=2 * m.geom_size[i]).triangles.reshape(-1, 3)
            f = np.arange(36).reshape(-1, 3)
        v = v @ Rotation.from_quat(np.roll(m.geom_quat[i], -1)).as_matrix().T + m.geom_pos[i]
        if task == "pedal":
            col = [[0.23, 0.5, 0.61], [0.86, 0.95, 1], [1, 0.6, 0.13], [1, 0.97, 0.9]][b - 74]
        elif task == "jug":
            col = [0.18, 0.63, 0.94] if "wrap" not in m.geom(i).name else [0.83, 0.94, 1.0]
        elif b == 93:
            col = [0.86, 0.68, 0.46] if "top" in m.geom(i).name else [0.42, 0.48, 0.57]
        else:
            col = [0.93, 0.45, 0.18] if b == 75 else [0.25, 0.32, 0.4]
        v, f = mesh(v, f, col, b, 0.009 if task == "chair" and k >= 0 else 0)
        vertices.append(v)
        faces.append(f + offset)
        offset += len(v)
    np.savez(
        ROOT / (task + ".npz"), v=np.vstack(vertices).astype("f"), f=np.vstack(faces).astype("i")
    )


def record(task, source):
    folder = source / "bones_calibration_20261216" / task
    scene = source / "frozen_cem_20261216" / task
    cache = ROOT / (task + ".mjb")
    if not cache.exists():
        m = mj.MjModel.from_xml_path(str(scene / (FILES[task] + ".xml")))
        mj.mj_saveModel(m, str(cache))
    m = mj.MjModel.from_binary_path(str(cache))
    save_props(m, task)
    d = mj.MjData(m)
    if task != "jug":
        fixed = m.body("desk" if task == "chair" else "bin")
        base = fixed.pos.copy()
        if task == "pedal":
            base[:2] += json.loads((scene / "late_check.json").read_text())["translation"]
        quat = fixed.quat.copy()
    files = sorted(folder.glob("bank/*/*.npz" if task == "jug" else "??.npz"))
    report = {}
    for f in files:
        label = task + f.stem
        if label in report:
            continue
        with np.load(f) as data:
            q = data["qpos"]
            if not np.isfinite(q).all() or data["targets"].shape != (len(q) - 1, 41):
                continue
            contacts = data["contacts"]
            if task == "jug":
                if not (
                    data["held"][-1]
                    and data["tilt"].max() < 36
                    and q[-1, 60] > 0.28
                    and contacts[:, 3:].min(1).sum() > 120
                ):
                    continue
            else:
                spec = json.loads(f.with_suffix(".json").read_text())
                if not spec["screen"] or spec["repeat_error"] != 0:
                    continue
                off = spec["offset"]
                turn = Rotation.from_euler("z", off[2], degrees=True)
                fixed.pos[:] = base
                if task == "chair":
                    fixed.pos[:] = q[0, 58:61] + turn.apply(base - m.body(74).pos)
                else:
                    fixed.pos[:2] += off[:2]
                fixed.quat[:] = np.roll((turn * Rotation.from_quat(np.roll(quat, -1))).as_quat(), 1)
            frames = np.empty((len(q), m.nbody, 3, 4), "f")
            depths = []
            touch = []
            support = []
            for i, row in enumerate(q):
                d.qpos[:] = row
                mj.mj_fwdPosition(m, d)
                frames[i, :, :, :3] = d.xmat.reshape(-1, 3, 3)
                frames[i, :, :, 3] = d.xpos
                bodies = np.sort(m.geom_bodyid[d.contact.geom], axis=1)
                a, b = bodies.T
                interact = (a > 0) & (a < 74) & (b >= 74)
                depths.append(-min(d.contact.dist[interact], default=0))
                if task == "chair":
                    touch.append(
                        ((b == 75) & (a >= 30) & (a < 54)).any()
                        and ((b == 75) & (a >= 54) & (a < 74)).any()
                    )
                    support.append(((a == 75) & (b == 93)).any())
                elif task == "jug":
                    touch.append(((b == 74) & (a >= 54) & (a < 74)).any())
                else:
                    touch.append(((b == 76) & (a == 14)).any())
                    support.append(((b == 77) & (a >= 54) & (a < 74)).any())
            print(
                label,
                len(q),
                int(sum(touch)),
                int(sum(support)),
                round(max(depths) * 1000, 2),
                flush=True,
            )
            if sum(touch) < 12 or (task != "jug" and sum(support) < 3):
                continue
            np.save(ROOT / (label + ".npy"), frames)
            report[label] = {
                "source": str(f),
                "frames": len(q),
                "touch": int(sum(touch)),
                "secondary": int(sum(support)),
                "max_robot_object_depth_mm": float(max(depths) * 1000),
                "assisted_grasp": task != "chair",
            }
    return report


def check_carries():
    report = {}
    for name in CASES:
        m = model(name)
        d = mj.MjData(m)
        poses = np.load(ROOT / "fast" / "calibrated" / (name + ".npz"))["qpos"]
        loads, scale = object_load(m, m.nbody - 1, poses[:, -7:], np.arange(len(poses)) / 30)
        unmet = []
        for t in range(0, len(poses), 6):
            d.qpos[:] = poses[t]
            mj.mj_fwdPosition(m, d)
            pair = [grasp_manifold(m, d, m.nbody - 1, s) for s in ["left", "right"]]
            if not all(len(x[0]) for x in pair):
                unmet.append(1.0)
                continue
            args = [np.concatenate([x[k] for x in pair]) for k in range(3)]
            unmet.append(load_support(*args, loads[t : t + 1], scale)[0][0])
        print(name, "unmet", np.percentile(unmet, [50, 95, 100]), flush=True)
        report[name] = {
            "samples": len(unmet),
            "p95": float(np.percentile(unmet, 95)),
            "maximum": float(max(unmet)),
        }
    return report


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    source = Path(os.environ["S"]) / "results"
    with ProcessPoolExecutor(4) as pool:
        items = [pool.submit(record, t, source) for t in FILES]
        carries = pool.submit(check_carries)
        result = {k: v for item in items for k, v in item.result().items()}
        (ROOT / "trials.json").write_text(json.dumps(result, indent=2))
        (ROOT / "support.json").write_text(json.dumps(carries.result(), indent=2))
