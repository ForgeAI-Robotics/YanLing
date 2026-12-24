"""Fit arm and finger joints against the actual rendered object surface."""

import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np
import open3d as od
from scipy.ndimage import gaussian_filter1d

from .motion import ROBOT

ROOT = Path(os.environ["W"])
OUT = Path(os.environ["C"])
O = Path(os.environ["O"])
ROBOT_V = np.load(ROOT / "robot0.npz")["v"]
SHOTS = json.loads((O / "HOI_sources.json").read_text())["shots"]


def read(name, proxy=False):
    if name.endswith("00"):
        stem = name
        q = np.load(json.loads((ROOT / "archive.json").read_text())[name]["source"])["qpos"][:, :58]
        prop = {"chair00": 75, "pedal00": 77, "jug00": 74}[name]
        kind = name[:-2]
    else:
        gt = name.startswith("gt")
        stem = name if gt else "Date01_Sub01_" + name
        q = np.load((ROOT if gt else O) / "motions" / (stem + ".npz"))["qpos"]
        prop = 74
        kind = name.split("_")[0]
    x = np.load(ROOT / (stem + ".npy"))
    g = np.load(ROOT / (kind + ".npz"))
    v = g["v"]
    f = g["f"]
    f = f[v[f[:, 0], -1] == prop]
    if proxy and name in (
        "chair00",
        "pedal00",
        "yogaball_play",
        "gtpillowv8",
        "yogamat_hand",
        "gtbookv10",
    ):
        import trimesh

        verts = v[np.unique(f), :3]
        if name == "chair00":
            verts = verts[verts[:, 2] > 0.748]
        hull = trimesh.convex.convex_hull(verts)
        v = hull.vertices.astype("f")
        f = hull.faces
    scene = od.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(np.ascontiguousarray(v[:, :3]), f.astype("uint32"))
    return x, q, prop, scene, stem


def points(side, cell):
    h = 33 + 24 * side
    v = ROBOT_V[(ROBOT_V[:, -1] >= h) & (ROBOT_V[:, -1] <= h + 11)]
    if cell:
        _, idx = np.unique(np.round(v[:, [0, 1, 2, -1]] / cell), axis=0, return_index=True)
        v = v[np.sort(idx)]
    return v[:, :3], v[:, -1].astype(int)


def query(x, prop, scene, side, cell=0.009):
    v, idx = points(side, cell)
    pts = (x[:, idx, :, :3] @ v[None, :, :, None])[..., 0] + x[:, idx][..., 3]
    R = x[:, prop, :, :3]
    local = (pts - x[:, prop, None, :, 3]) @ R
    hit = scene.compute_closest_points(np.ascontiguousarray(local, dtype="f"), nthreads=2)
    diff = local - hit["points"].numpy()
    inside = (
        scene.compute_occupancy(
            np.ascontiguousarray(local, dtype="f"), nthreads=2, nsamples=3
        ).numpy()
        > 0.5
    )
    mag = np.linalg.norm(diff, axis=-1)
    d = np.where(inside, -mag, mag)
    normal = diff / np.maximum(mag[..., None], 1e-7) * np.where(inside, -1.0, 1.0)[..., None]
    return d, normal @ R.transpose(0, 2, 1), pts, idx, local


def schedule(name, side, x, prop):
    if name == "chairblack_sit":
        return np.zeros(len(x))
    if name == "pedal00":
        return np.clip((78 - np.arange(len(x))) / 6, 0, 1) * side
    if name == "chair00":
        return np.clip((np.arange(len(x)) + 48 - (59 if side else 36)) / 8, 0, 1)
    if name == "jug00":
        return np.clip((np.arange(len(x)) + 24 - (85 if side else 219)) / 16, 0, 1)
    gt = name.startswith("gt")
    path = (ROOT if gt else O) / "motions" / ((name if gt else "Date01_Sub01_" + name) + ".npz")
    start = next(r["source_frame"] for r in SHOTS if r["name"] == name)
    c = np.load(path)["contact"][start : start + len(x), side]
    return np.ones(len(x)) if c.mean() > 0.6 else np.zeros(len(x))


def fk(model, q, x, side):
    d = mj.MjData(model)
    idx = np.arange(18) + 22 + side * 18
    joints = model.dof_jntid[idx - 1]
    a = np.empty((len(q), 18, 3))
    b = np.empty_like(a)
    for t, row in enumerate(q):
        d.qpos[:] = row
        mj.mj_kinematics(model, d)
        x[t, :74, :, :3] = d.xmat.reshape(-1, 3, 3)
        x[t, :74, :, 3] = d.xpos
        a[t] = d.xaxis[joints]
        b[t] = d.xanchor[joints]
    return a, b


def solve(model, q, x, prop, scene, side, name, active):
    ids = np.arange(18) + 22 + side * 18
    joints = model.dof_jntid[ids - 1]
    h = 33 + 24 * side
    mask = np.zeros((12, 18))
    for i in range(12):
        j = h + i
        while j:
            mask[i, model.jnt_bodyid[joints] == j] = 1
            j = model.body_parentid[j]
    synergy = np.eye(18)[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16]]
    for i in (9, 11, 13, 15, 17):
        synergy[i] = synergy[i - 1] * (1.28 if i == 9 else 0.85)
    base = q[:, ids].copy()
    weight = np.array([0.045] * 4 + [0.019] * 3 + [0.008] * 6)
    u = np.zeros((len(q), 13))
    low, high = model.jnt_range[joints].T
    t = np.arange(len(q))[:, None]
    bulky = name in (
        "yogaball_play",
        "gtpillowv8",
        "yogamat_hand",
        "gtbookv10",
        "chair00",
        "suitcase_lift",
    )
    proxy = read(name, True)[3] if bulky or name == "pedal00" else scene
    for it in range(43 if bulky else 36):
        axis, anchor = fk(model, q, x, side)
        d, normal, p, body, _local = query(
            x,
            prop,
            proxy
            if it < 31 or name in ("chair00", "pedal00", "gtbookv10", "yogamat_hand")
            else scene,
            side,
            0.011 if it < 26 else 0.005,
        )
        link = body - h
        inds = []
        for j in range(12):
            ix = np.where(link == j)[0]
            inds.append(ix[d[:, ix].argmin(1)])
        ind = np.stack(inds, axis=1)
        distance = d[t, ind]
        # Limit attraction to regions in the source grasp. Every link repels penetration.
        want = np.zeros_like(distance)
        nearest = distance[:, 4:].argmin(1) + 4
        thumb = distance[:, 1:4].argmin(1) + 1
        want[t[:, 0], nearest] = 1.7
        want[t[:, 0], thumb] = 1.3
        want[:, 0] = 0.6
        want[:, [6, 8]] = np.maximum(want[:, [6, 8]], 0.38)
        if name == "chair00":
            want[:, 0] = 2
            want[:, 1:4] = 0
        if name in ("yogaball_play", "gtpillowv8"):
            want[:, 0] = 1.7
        want *= active[:, None]
        if name in ("yogaball_play", "gtpillowv8", "suitcase_lift", "yogamat_hand"):
            want *= np.clip((distance.min(1) + 0.035) / 0.035, 0.04, 1)[:, None]
        if bulky:
            want *= np.where(distance.min(1) < -0.004, 0.05, 1)[:, None]
        weight_d = np.where(distance < 0.0006, 5.0, want)
        if bulky and it < 10 and name != "chair00":
            weight_d = np.where(distance < 0.001, 2.0, 0.1 * want)

        n = normal[t, ind]
        if bulky and it < 10 and name != "chair00":
            outward = x[:, h, :, 3] - x[:, prop, :, 3]
            outward = outward / np.maximum(np.linalg.norm(outward, axis=1, keepdims=True), 1.0e-5)
            n = np.where((distance < 0.001)[..., None], outward[:, None, :], n)
        jac = np.cross(axis[:, None], p[t, ind][:, :, None] - anchor[:, None])
        jac = ((jac * n[:, :, None]).sum(-1) * mask) @ synergy
        if bulky and it < 10 and name != "chair00":
            jac[:, :, 7:] = 0
        A = jac * weight_d[..., None]
        delta = (0.0012 - distance).clip(-0.025, 0.025) * weight_d
        if bulky and it < 24:
            A[:, :, 7:] *= 0.25
        reg = weight**2
        H = A.transpose(0, 2, 1) @ A + np.diag(reg + 0.00018)
        grad = (A.transpose(0, 2, 1) @ delta[..., None])[..., 0] - reg * u
        if name == "chair00":
            center = x[:, h, :, 3] + x[:, h, :, :3] @ [0.014, 0, 0.073]
            target = x[:, prop, :, 3] + x[:, prop, :, :3] @ [
                0.085 if not side else -0.085,
                0.217,
                0.856,
            ]
            J = np.cross(axis[:, :7], center[:, None] - anchor[:, :7])
            K = J * (active[:, None, None] * (5 if it < 14 else 1.3))
            H[:, :7, :7] += K @ K.transpose(0, 2, 1)
            grad[:, :7] += (K @ ((target - center) * (5 if it < 14 else 1.3))[..., None])[..., 0]
        step = np.linalg.solve(H, grad[..., None])[..., 0]
        if bulky:
            step *= np.minimum(1, 0.14 / np.maximum(np.abs(step).max(1, keepdims=True), 0.001))
        u += (0.58 if it < 25 else 0.38) * np.clip(step, -0.11, 0.11)
        u = gaussian_filter1d(u, 1.15 if it < 22 else 0.72, axis=0, mode="nearest")
        u = np.clip(
            u,
            -np.array([0.33] * 4 + [0.64] * 3 + [1.1] * 6),
            np.array([0.33] * 4 + [0.64] * 3 + [1.1] * 6),
        )
        u = np.clip(
            u,
            (low - base)[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16]],
            (high - base)[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16]],
        )
        q[:, ids] = np.clip(base + u @ synergy.T, low, high)
    fade = gaussian_filter1d(active, 2, mode="nearest")
    q[:, ids] = base + fade[:, None] * gaussian_filter1d(
        q[:, ids] - base, 1.15, axis=0, mode="nearest"
    )
    if bulky or name.startswith("gt") or name == "boxlong_hand":
        for it in range(28 if name in ("yogaball_play", "gtpillowv8") else 14):
            axis, anchor = fk(model, q, x, side)
            proxy_fit = name in ("yogamat_hand", "gtbookv10") or (
                name == "yogaball_play" and it < 15
            )
            d, n, p, body, _ = query(x, prop, proxy if proxy_fit else scene, side, 0.006)
            ix = d.argmin(1)
            a = np.arange(len(q))
            depth = d[a, ix]
            arm = np.cross(axis[:, :7], p[a, ix, None] - anchor[:, :7])
            J = (arm * n[a, ix, None]).sum(-1)
            J[:, 4:] *= 0.35
            diff = np.where(
                depth < -0.0003, (0.001 - depth).clip(0, 0.027), np.minimum(0.0007 - depth, 0) * 0.6
            )
            move = J * (diff * fade / (0.003 + (J * J).sum(1)))[:, None]
            q[:, ids[:7]] = np.clip(
                q[:, ids[:7]] + gaussian_filter1d(move, 0.85, axis=0), low[:7], high[:7]
            )
    fk(model, q, x, side)


def score(x, prop, scene, side, active):
    d, _, _, body, _ = query(x, prop, scene, side, 0.004)
    link = body - 33 - side * 24
    gaps = np.stack(
        [
            np.min(np.abs(d[:, mask]), axis=1)
            for mask in (link == 0, (link >= 1) & (link <= 3), link >= 4)
        ],
        axis=1,
    )
    use = active > 0.8
    return {
        "frames": int(use.sum()),
        "near": float((gaps[use].min(1) < 0.004).mean()),
        "multi": float(((gaps[use] < 0.005).sum(1) >= 2).mean()),
        "depth": float(np.quantile(np.maximum(0, -d[use].min(1)), 0.95) * 1000),
        "palm_thumb_fingers_mm": np.round(np.median(gaps[use], 0).astype(float) * 1000, 2).tolist(),
    }


def fit(i):
    model = mj.MjModel.from_binary_path(str(OUT / "robot.mjb"))
    row = SHOTS[i]
    name = row["name"]
    x, q, prop, scene, stem = read(name)
    sl = slice(row["source_frame"], row["source_frame"] + row["frames"])
    part = x[sl]
    q = q[sl].copy()
    report = {}
    for side in range(2):
        active = schedule(name, side, part, prop)
        if not active.any():
            continue
        audit = read(name, True)[3] if name == "pedal00" else scene
        before = score(part, prop, audit, side, active)
        solve(model, q, part, prop, scene, side, name, active)
        after = score(part, prop, audit, side, active)
        report[str(side)] = [before, after]
        print(
            name,
            side,
            *[
                (
                    round(v["near"], 2),
                    round(v["multi"], 2),
                    round(v["depth"], 1),
                    v["palm_thumb_fingers_mm"],
                )
                for v in (before, after)
            ],
            flush=True,
        )
    np.save(OUT / (stem + ".npy"), x)
    np.savez(OUT / (name + "_pose.npz"), qpos=q, fps=30)
    (OUT / (name + ".json")).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    import sys
    from multiprocessing import Pool

    if not (OUT / "robot.mjb").is_file():
        mj.mj_saveModel(mj.MjModel.from_xml_path(str(ROBOT)), str(OUT / "robot.mjb"), None)
    with Pool(9) as pool:
        pool.map(fit, list(map(int, sys.argv[1:])) or range(len(SHOTS)))
