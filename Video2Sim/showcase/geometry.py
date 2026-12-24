"""Bake world-space kinematics and indexed G1 meshes at three resolutions."""

import os
from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as R

from .motion import DATA, ROBOT, SCALE


def mesh(v, f, color, idx, cell=0):
    v = np.array(v, dtype=float)
    if cell:
        _, ii = np.unique(np.round(v / cell).astype(int), axis=0, return_inverse=True)
        ii = ii.ravel()
        v = np.stack([np.bincount(ii, x) / np.bincount(ii) for x in v.T], axis=1)
        f = ii[f]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    a, b, c = v[f].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    normal = np.stack(
        [np.bincount(f.ravel(), np.repeat(x, 3), minlength=len(v)) for x in n.T], axis=1
    )
    normal = normal / np.maximum(1.0e-12, np.linalg.norm(normal, axis=-1, keepdims=True))
    return np.c_[v, normal, np.tile([*color, idx], (len(v), 1))], f


def bake():
    work = Path(os.environ["W"])
    m = mj.MjModel.from_xml_path(str(ROBOT))
    d = mj.MjData(m)
    for lod, cell in enumerate([0.004, 0.013, 0.033]):
        vs = []
        fs = []
        offset = 0
        for i in np.flatnonzero((m.geom_group == 1) & (m.geom_rgba[:, 3] > 0)):
            k = m.geom_dataid[i]
            if k < 0:
                continue
            a = m.mesh_vertadr[k]
            b = m.mesh_faceadr[k]
            v = (
                m.mesh_vert[a : a + m.mesh_vertnum[k]]
                @ R.from_quat(np.roll(m.geom_quat[i], -1)).as_matrix().T
                + m.geom_pos[i]
            )
            f = m.mesh_face[b : b + m.mesh_facenum[k]]
            color = [0.84, 0.89, 0.95] if m.geom_rgba[i, 0] > 0.4 else [0.105, 0.15, 0.21]
            v, f = mesh(v, f, color, m.geom_bodyid[i], cell)
            vs.append(v)
            fs.append(f + offset)
            offset += len(v)
        print(lod, len(np.vstack(fs)), flush=True)
        np.savez(work / f"robot{lod}.npz", v=np.vstack(vs).astype("f"), f=np.vstack(fs).astype("i"))
    for path in sorted((Path(os.environ["O"]) / "motions").glob("*.npz")):
        category = path.stem.split("_")[2]
        obj = trimesh.load(next((DATA / "objects" / category).glob("*.ply")), process=False)
        v, f = mesh((obj.vertices - obj.vertices.mean(0)) * SCALE, obj.faces, [1, 1, 1], m.nbody)
        np.savez(work / (category + ".npz"), v=v.astype("f"), f=f.astype("i"))
        data = np.load(path)
        q = data["qpos"]
        x = np.empty((len(q), m.nbody + 1, 3, 4), np.float32)
        for t, row in enumerate(q):
            d.qpos[:] = row
            mj.mj_kinematics(m, d)
            x[t, :-1, :, :3] = d.xmat.reshape(-1, 3, 3)
            x[t, :-1, :, 3] = d.xpos
        x[:, -1, :, :3] = data["object_rot"]
        x[:, -1, :, 3] = data["object_xyz"]
        np.save(work / (path.stem + ".npy"), x)


if __name__ == "__main__":
    bake()
