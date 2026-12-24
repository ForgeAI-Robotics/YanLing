"""Replay every control from reset and check the visible mesh at output frames."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from .physical import CASES, model, parts


def check(name):
    out = Path(os.environ["O"]) / "calibrated"
    m = model(name)
    d = mj.MjData(m)
    data = np.load(out / (name + ".npz"))
    d.qpos[:] = data["initial"]
    frames = data["qpos"]
    samples = {round((t + 30) / 0.06): t for t in range(len(frames))}
    errors = []
    forces = []
    obj = m.geom("payload0").id
    sides = np.array(
        [
            1
            if m.body(b).name.startswith("left_o6")
            else 2
            if m.body(b).name.startswith("right_o6")
            else 0
            for b in m.geom_bodyid
        ]
    )
    force = np.zeros(6)
    for step, ctrl in enumerate(data["ctrl"]):
        d.ctrl[:] = ctrl
        mj.mj_step(m, d)
        if step >= 500:
            load = np.zeros(3)
            for j in np.flatnonzero((d.contact.geom >= obj).any(1)):
                mj.mj_contactForce(m, d, j, force)
                load[sides[min(d.contact.geom[j])]] += max(0, force[0])
            forces.append(load)
        if step in samples:
            errors.append(np.max(abs(d.qpos - frames[samples[step]])))
    depth = 0
    peak = ""
    visuals = []
    for i in np.where((m.geom_group == 1) & (m.geom_rgba[:, 3] > 0))[0]:
        k = m.geom_dataid[i]
        if k < 0:
            continue
        v = np.unique(
            m.mesh_vert[m.mesh_vertadr[k] : m.mesh_vertadr[k] + m.mesh_vertnum[k]], axis=0
        )
        center = (v.max(0) + v.min(0)) / 2
        radius = np.linalg.norm(v - center, axis=1).max()
        visuals.append((i, v, center, radius))
    for q in frames:
        d.qpos[:] = q
        mj.mj_kinematics(m, d)
        mj.mj_fwdPosition(m, d)
        rot = d.xmat[-1].reshape(3, 3)
        tr = (d.geom_xpos - d.xpos[-1]) @ rot
        mats = d.geom_xmat.reshape(-1, 3, 3).transpose(0, 2, 1) @ rot
        for size, p, _ in parts(name):
            for i, v, c, r in visuals:
                offset = tr[i] - p
                if (np.abs(c @ mats[i] + offset) > np.array(size) + r).any():
                    continue
                mm = np.max(np.min(np.array(size) - np.abs(v @ mats[i] + offset), axis=1))
                if mm > depth:
                    peak = m.body(m.geom_bodyid[i]).name
                    depth = mm
    stats = json.loads((out / (name + ".json")).read_text())
    forces = np.array(forces)
    stats.update(
        loaded_fraction=float(np.all(forces[:, 1:] > 0.1, axis=1).mean()),
        mean_hand_normal_N=forces[:, 1:].mean(0).tolist(),
        peak_non_hand_payload_force_N=float(forces[:, 0].max()),
    )
    stats.update(
        replay_max_error=float(max(errors)),
        visible_vertex_depth_mm=float(depth * 1000),
        peak_link=peak,
    )
    print(name, peak, depth * 1000, max(errors), flush=True)
    return stats


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as pool:
        report = list(pool.map(check, CASES))
    (Path(os.environ["O"]) / "audit.json").write_text(json.dumps(report, indent=2))
    for row in report:
        if (
            row["replay_max_error"] > 1e-6
            or row["visible_vertex_depth_mm"] > 1
            or row["loaded_fraction"] < 0.995
            or row["peak_non_hand_payload_force_N"] > 0.01
        ):
            raise RuntimeError(f"Rejected interaction: {row}")
