"""Select standing object carries by sustained annotated hand contact in InterAct."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d


def candidates(path):
    with np.load(path) as z:
        raw = z["motion"]
        contact = z["contact_ids"][:, 22:].reshape(-1, 2, 15)
        touch = contact.sum(2) > 0
        pts = z["obj_points"]
        cid = z["object_cids"][:, 22:].reshape(-1, 2, 15).astype(int)
    n = len(raw)
    if n < 91:
        return []
    a, b = raw[:, -9:-6], raw[:, -6:-3]
    R = np.stack([a, b, np.cross(a, b)], axis=1)
    c = raw[:, -3:]
    p = raw[:, :156].reshape(-1, 52, 3)
    root = p[:, 0]
    axis = p[:, 1] - p[:, 2]
    axis[:, 1] = 0
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    front = np.cross(axis, [0.0, 1.0, 0.0])
    disp = c - root
    reach = np.sum(disp * front, axis=1)
    hand = (p[:, 22:] - c[:, None]) @ R
    hand = hand.reshape(-1, 2, 15, 3)
    err = np.linalg.norm(hand - pts[cid], axis=-1)
    result = []
    for L in (174, 132, 96):
        if n < L:
            continue
        for side in ((0, 1), (0,), (1,)):
            active = touch[:, side].all(axis=1)
            if len(side) == 1:
                active &= ~touch[:, 1 - side[0]]
            good = uniform_filter1d(active.astype(float), L, mode="constant")[
                L // 2 : n - L // 2 + 1
            ]
            for start in np.flatnonzero(good > 0.925)[::9]:
                s = slice(start, start + L)
                if root[start, 1] < 0.80 or np.min(root[s, 1]) < 0.73:
                    continue
                err_active = err[s][contact[s] > 0]
                if not len(err_active) or np.median(err_active) > 0.05:
                    continue
                local = [np.median(hand[s, k][contact[s, k] > 0], axis=0) for k in side]
                h = np.ptp(c[s, 1])
                travel = np.linalg.norm(np.ptp(root[s][:, [0, 2]], axis=0))
                rel = np.linalg.norm(np.ptp(disp[s], axis=0))
                score = h + 0.12 * travel + rel * 0.4 + L * 0.002
                result.append(
                    {
                        "path": str(path),
                        "start": int(start),
                        "frames": L,
                        "side": list(side),
                        "loaded": round(float(good[start]), 4),
                        "height": np.round([c[s, 1].min(), c[s, 1].max()], 3).tolist(),
                        "reach": float(np.median(reach[s])),
                        "travel": float(travel),
                        "anchor": np.round(local, 3).tolist(),
                        "score": float(score),
                    }
                )
    return sorted(result, key=lambda r: -r["score"])[:1]


# Each entry identifies a single contiguous 30 Hz source window by subject.
SOURCES = {
    "monitor": ("omomo", "monitor", "sub11_monitor_053", 48, 132),
    "luggage": ("omomo", "suitcase", "sub1_suitcase_042", 66, 96),
    "keys": ("neuraldome", "keyboard", "subject02_keyboard_1283", 118, 132),
}

# Sweep winners in order: vertical scale, wrist offset, side gap, top inset,
# arm preload and optional bilateral ankle compensation in radians.
SETTINGS = {
    "monitor": (0.8, 0.156, 0.023, 0.014, 0.03, 0.023),
    "luggage": (0.95, 0.154, 0.025, 0.017, 0.034, 0.023),
    "keys": (0.95, 0.163, 0.021, 0.009, 0.043),
}


def scan():
    base = Path(os.environ["D"])
    out = Path(os.environ["Y"])
    with ThreadPoolExecutor(12) as pool:
        for dataset, obj, *_ in SOURCES.values():
            paths = sorted(
                (base / dataset / "sequences_canonical").glob("*_" + obj + "_*/data.npz")
            )
            rows = sorted(
                [r for group in pool.map(candidates, paths) for r in group],
                key=lambda r: -r["score"],
            )
            (out / f"{dataset}_{obj}.json").write_text(json.dumps(rows, indent=2))
            print(dataset, obj, len(paths), len(rows), flush=True)


def retarget(name):
    import trimesh

    from .interact import targets
    from .motion import SCALE, solve_targets

    dataset, obj, subject, start, length = SOURCES[name]
    base = Path(os.environ["D"]) / dataset
    out = Path(os.environ["Y"])
    os.environ["O"] = str(out)
    path = base / "sequences_canonical" / subject / "data.npz"
    row = next(iter(candidates(path)), None)
    if row is None or (row["start"], row["frames"]) != (start, length):
        raise ValueError(f"Unexpected contact window for {name}")
    with np.load(row["path"]) as z:
        u = z["motion"][start : start + length]
        c = z["contact_ids"][start : start + length, 22:].reshape(-1, 2, 15)
        corners = z["obj_points"]
    m = trimesh.load(base / "objects" / obj / f"{obj}.obj", force="mesh", process=False)
    goals = targets(u, np.asarray(m.vertices)[:: max(1, len(m.vertices) // 4000)] * SCALE)
    goals[7][:] = np.maximum(goals[7], c.any(axis=2))
    solve_targets(Path(name), goals)
    np.savez_compressed(
        out / (name + "_source.npz"),
        joints=goals[0],
        body=goals[1],
        object=goals[-2],
        rotation=goals[-1],
        fingers=c,
        points=corners * SCALE,
    )
    (out / (name + "_source.json")).write_text(json.dumps(row, indent=2))
    return name


# Camera-facing details sit inside the contact shell. All dimensions are in metres.
def payload(name):
    if name == "monitor":
        yield (0.029, 0.204, 0.116), (0, 0, 0), 1.0
        yield (0.019, 0.033, 0.055), (-0.006, 0, -0.171), 0.6
        yield (0.073, 0.103, 0.008), (-0.008, 0, -0.234), 0.5
    elif name == "luggage":
        w, h = 0.153, 0.206
        # The rear lip tapers near both grips to clear the wrist cameras.
        yield (0.043, w, h), (0, 0, 0), 1.0
        yield (0.019, w - 0.041, h - 0.012), (-0.062, 0, 0), 0.9
        yield (0.019, w - 0.041, h - 0.012), (0.062, 0, 0), 0.9
        for sign in (-1, 1):
            yield (0.012, 0.011, 0.026), (0, sign * 0.063, h + 0.026), 0.3
            for x in (-0.055, 0.055):
                yield (0.016, 0.013, 0.02), (x, sign * (w - 0.027), -h - 0.02), 0.26
        yield (0.012, 0.074, 0.01), (0, 0, h + 0.051), 0.2
    elif name == "parcel":
        yield (0.058,0.143,0.096),(0,0,0),1.
    elif name == "keys":
        yield (0.071, 0.164, 0.018), (0, 0, 0), 1.0
    else:
        raise KeyError(name)


def calibrated_targets(name, scale):
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation

    out = Path(os.environ["Y"])
    with np.load(out / "motions" / (name + ".npz")) as z:
        q = z["qpos"].copy()
        c = z["object_xyz"]
    with np.load(out / (name + "_source.npz")) as z:
        raw = z["joints"]
        body = z["body"]
        hand = raw[:, 20:22].mean(1)
    heading = np.unwrap(Rotation.from_quat(np.roll(q[:, 3:7], -1, axis=1)).as_euler("ZYX")[:, 0])
    rel = np.einsum("tji,tj->ti", body, c - raw[:, 0])
    yaw = 0.46 * np.tanh(1.25 * (heading - np.median(heading)) + 2.1 * rel[:, 1])
    z = 0.5 * (c[:, 2] + hand[:, 2])
    z0 = np.median(z)
    # Preserve the human turn and elevation signal within balanced two-foot reach.
    height = 0.96 + scale * 0.235 * np.tanh(3.6 * (z - z0))
    reach = 0.399 + 0.05 * np.tanh((rel[:, 0] - np.median(rel[:, 0])) * 10)
    if name == "monitor":
        reach += 0.015
    center = np.stack(
        [reach * np.cos(yaw), reach * np.sin(yaw) + 0.012 * np.tanh(4 * rel[:, 1]), height], axis=1
    )
    q[:, 20:22] = np.clip(q[:, 20:22] - np.median(q[:, 20:22], axis=0), -0.1, 0.1) * 0.17

    def ease(x):
        return np.pad(
            gaussian_filter1d(x, 3, axis=0), [(35, 9)] + [(0, 0)] * (x.ndim - 1), mode="edge"
        )

    return ease(center), ease(yaw), ease(q)


def simulate(job):
    from . import physical

    name, scale, offset, gap, top, pressure, *compensation = job
    m = physical.model(name)
    c, yaw, human = calibrated_targets(name, scale)
    ref = physical.targets(m, c, yaw, offset=offset, gap=gap, top=top, human=human)
    if compensation:
        # Load the ankle motor set point gradually while both soles are planted.
        ref[:, [11, 17]] += np.clip(np.arange(len(ref)) / 14.0, 0.0, 1.0)[:, None] * compensation[0]
    q, h, ctrl = physical.run(m, ref, pressure)
    s = h[500:]
    score = {
        "name": name,
        "parameters": list(job[1:]),
        "mass_kg": float(m.body_mass[-1]),
        "min_height": float(s[:, 0].min()),
        "max_depth_mm": float(-1000 * h[:, 1].min()),
        "max_payload_depth_mm": float(-1000 * h[:, 6].min()),
        "peak_error_m": float(s[:, 2].max()),
        "contact_fraction": float(np.all(s[:, 3:5], axis=1).mean()),
        "tilt_deg": float(np.rad2deg(s[:, 5].max())),
        "span_z_m": float(np.ptp(q[30:, -5])),
    }
    return score, q, h, ref, ctrl


def trial(job):
    from scipy.spatial.transform import Rotation

    score, q, _h, _ref, _ = simulate(job)
    attitude = Rotation.from_quat(np.roll(q[30:, -4:], -1, axis=1)).as_euler("ZYX", degrees=True)
    score["tip"] = float(np.max(np.linalg.norm(attitude[:, 1:], axis=1)))
    score["acc"] = float(np.linalg.norm(np.diff(q[30:, -7:-4], n=2, axis=0), axis=1).max())
    score["quality"] = float(
        score["peak_error_m"] * 3
        + score["tip"] * 0.008
        + score["acc"] * 4
        + score["max_payload_depth_mm"] * 0.06
        - 0.1 * score["span_z_m"]
    )
    return score


def select(row):
    return (
        row["max_depth_mm"] < 2
        and row["min_height"] > 0.745
        and row["peak_error_m"] < 0.09
        and row["tilt_deg"] < 8
        and row["contact_fraction"] > 0.995
        and row["tip"] < 18
        and row["acc"] < 0.013
    )


def replay(winner):
    from . import audit, physical

    root = Path(os.environ["Y"])
    name = winner["name"]
    job = [name, *winner["parameters"]]
    _, q, metrics, ref, ctrl = simulate(job)
    visible = q[30:]
    physical.bake(name, physical.model(name), visible)
    target = root / "calibrated"
    (target / (name + ".json")).write_text(json.dumps(winner, indent=2))
    np.savez_compressed(
        target / (name + ".npz"),
        initial=ref[0],
        ctrl=ctrl,
        metrics=metrics,
        reference=ref,
        qpos=visible,
    )
    result = audit.check(name)
    x = np.load(root / ("Date01_Sub01_" + name + ".npy"))
    result["wrist_second_difference_m"] = float(
        np.linalg.norm(np.diff(x[:, [33, 57]][:, :, :, 3], n=2, axis=0), axis=-1).max()
    )
    result["sole_xy_range_m"] = float(
        np.linalg.norm(np.ptp(x[:, [8, 14]][:, :, :2, 3], axis=0), axis=1).max()
    )
    result["motion_corr_z"] = float(
        np.corrcoef(ref[30 : 30 + len(visible), -5], visible[:, -5])[0, 1]
    )
    (target / (name + ".json")).write_text(json.dumps(result, indent=2))
    return result


def qualified(s):
    return (
        select(s)
        and s["replay_max_error"] <= 1e-6
        and s["visible_vertex_depth_mm"] < 1
        and s["loaded_fraction"] >= 0.995
        and s["peak_non_hand_payload_force_N"] <= 0.01
        and s["wrist_second_difference_m"] < 0.009
        and s["motion_corr_z"] > 0.96
    )


def process(name):
    retarget(name)
    row = replay(trial([name, *SETTINGS[name]]))
    if not qualified(row):
        raise ValueError(f"{name} failed motor or mesh audit")
    return row


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan", action="store_true", help="Also rank alternate standing takes.")
    args = parser.parse_args()
    root = Path(os.environ["Y"])
    for folder in ("motions", "calibrated"):
        (root / folder).mkdir(exist_ok=True, parents=True)
    os.environ.update(W=str(root), O=str(root))
    if args.scan:
        scan()
    with ProcessPoolExecutor(len(SOURCES)) as pool:
        scores = list(pool.map(process, SOURCES))
    (root / "standing_audit.json").write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
