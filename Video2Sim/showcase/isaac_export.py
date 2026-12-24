"""Bake calibrated rigid transforms and a shared camera track for Isaac Sim replay."""

import json
import os
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from .ensemble import Ensemble
from .formation import mask
from .verified import ORDER, prepare

FPS = 30
SECOND_START = 300
OPEN_START = 320
SEPARATION = 3.6


def fridge_camera(count):
    # Each interval follows one continuous source. Only the camera crosses the aisle.
    x = SEPARATION
    keys = [
        # Frame, target XYZ, azimuth (degrees), elevation, distance.
        (0, 0.12, -0.60, 0.93, 72, 12, 3.12),
        (90, 0.13, -0.56, 0.98, 58, 19, 1.76),
        (198, 0.23, -0.57, 0.97, 28, 24, 1.76),
        (248, 0.39, -0.61, 0.92, 7, 18, 2.55),
        (305, x / 2 + 0.19, -0.54, 0.85, 1, 14, 3.94),
        (362, x + 0.28, -0.66, 0.97, 42, 19, 2.52),
        (440, x + 0.32, -0.58, 0.97, 40, 24, 1.56),
        (518, x + 0.31, -0.57, 0.94, 44, 34, 1.37),
        (594, x + 0.29, -0.68, 0.84, 71, 17, 2.13),
        (695, x + 0.35, -0.61, 0.92, 68, 17, 1.72),
        (761, x + 0.41, -0.58, 0.98, 60, 23, 1.28),
        (830, x + 0.35, -0.68, 0.91, 73, 24, 1.64),
        (884, x + 0.28, -0.76, 0.82, 89, 13, 2.68),
    ]
    k = np.asarray(keys)
    cam = PchipInterpolator(k[:, 0], k[:, 1:], axis=0)(np.arange(count))
    yaw, pitch = np.deg2rad(cam[:, 3:5].T)
    right = np.stack([np.cos(yaw), np.sin(yaw), yaw * 0], axis=1)
    back = np.stack(
        [np.sin(yaw) * np.cos(pitch), -np.cos(yaw) * np.cos(pitch), np.sin(pitch)], axis=1
    )
    return np.stack([right, np.cross(back, right), back, cam[:, :3] + cam[:, 5:6] * back], axis=1)


def recorded_take(directory, label, output):
    door = label == "door"
    info = json.loads((directory / "geometry.json").read_text())
    poses = directory / ("episode_000000/poses.npz" if door else "poses_world0.npz")
    with np.load(poses) as z:
        p = z["body_to_world"].copy()
        rate = 50 if door else 25
        np.testing.assert_allclose(np.diff(z["frame_time_s"]), 1 / rate, atol=1e-5)
        if not door:
            np.testing.assert_allclose(p[:, [72, 73]], z["can_to_world"])
    ids = info["fridge_bodies"]
    # One constant translation per complete station, including all contact partners.
    shift = np.array([0.0 if door else SEPARATION, 0.0, 0.0]) - p[0, ids["base"], :3, 3]
    p[:, :, :3, 3] += shift
    if not door:
        align = json.loads((directory.parent / "assets/can_placement.json").read_text())
        for side in ("right", "left"):
            i = info["cans"][side]["body"]
            p[:, i] = p[:, i] @ np.array(align["cans"][side]["body_T_model"])
    pack = {}
    with np.load(directory / "robot_meshes.npz") as z:
        for g in info["robot_geoms"]:
            n, b = g["geom"], g["body"]
            T = np.asarray(g["matrix"])
            v = z[f"verts_{n}"] @ T[:3, :3].T + T[:3, 3]
            pack[f"v{b}"] = v.astype("f")
            pack[f"f{b}"] = z[f"faces_{n}"].astype("i")
            pack[f"c{b}"] = g["rgba"][:3]
    np.savez(output / f"{label}.npz", **pack)
    np.save(output / f"{label}.npy", p.transpose(0, 1, 3, 2))
    return p, {
        "source": str(poses),
        "frames": len(p),
        "rate": rate,
        "fridge": ids,
        "shift_m": shift.tolist(),
        "base_bones": info["robot_bodies"],
    }


def logo_mesh():
    import cv2
    import mapbox_earcut

    a = mask()
    contours, tree = cv2.findContours(
        (a > 128).astype("uint8"), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    vs, fs = [], []
    for i, c in enumerate(contours):
        if tree[0, i, 3] != -1:
            continue
        loops = [c] + [p for j, p in enumerate(contours) if tree[0, j, 3] == i]
        v = np.concatenate(loops).reshape(-1, 2).astype("f")
        faces = mapbox_earcut.triangulate_float32(
            v, np.cumsum([len(p) for p in loops]).astype("uint32")
        )
        fs.append(faces.reshape(-1, 3) + sum(map(len, vs)))
        vs.append(v)
    pos = (np.vstack(vs) - np.array(a.shape[::-1]) / 2.0) * 184 * 1.24 / a.shape[1]
    return np.column_stack([pos, np.full(len(pos), 0.003)]).astype("f"), np.vstack(fs).astype("i")


def ensemble_data(shot, out, custom_plan=None, excluded=(), full_color=()):
    scene = Ensemble(shot if shot != 7 else 3, custom_plan, excluded)
    n = scene.duration if shot != 7 else 885
    if shot == 7:
        cam = fridge_camera(n)
        glow = np.zeros(n)
    else:
        cam, glow = [], []
        for t in range(n):
            _, eye, vp, g = scene.frame(t)
            cam.append([vp[0, :3] / 1.46, vp[1, :3] / (1.46 * 16 / 9), -vp[3, :3], eye])
            glow.append(g)
        cam = np.array(cam)
    return write_take(shot, out, scene, cam, glow, full_color)


def write_take(shot, out, scene, cam, glow, full_color):
    n = len(cam)
    idx = np.arange(len(scene.actors))
    pads = scene.pads
    if not scene.final:
        # Frustum over the entire shot, retaining a margin for arm motion and shadows.
        rel = np.c_[pads, np.ones(len(pads)) * 0.8][None] - cam[:, 3, None]
        dist, side = np.sum(rel * -cam[:, 2, None], -1), np.abs(np.sum(rel * cam[:, 0, None], -1))
        keep = np.any((dist > 0) & (side < dist / 1.46 + 2.0) & (dist < 22.0), axis=0)
        if shot == 7:
            keep &= (np.linalg.norm(pads, axis=1) > 5.2) & (
                np.linalg.norm(pads - [SEPARATION, 0], axis=1) > 5.2
            )
        idx = idx[keep]
    rng = np.random.default_rng(42)
    actors = []
    tracks = {}
    for i in idx:
        frames, rot, off, name, start = scene.actors[i]
        key = f"{name}_{start}"
        tracks[key] = frames.astype("f")
        actors.append(
            {
                "track": key,
                "name": str(scene.categories[i]),
                "color": [1.0, 1.0, 1.0] if name in full_color else scene.color[i].tolist(),
                "hero": bool(i == scene.hero and shot != 7),
                "rot": rot.tolist(),
                "off": off.tolist(),
                "delay": int(rng.integers(-20, n - 40)) if shot == 7 else 0,
            }
        )
    np.savez(out / f"take{shot}.npz", camera=cam, glow=glow, **tracks)
    (out / f"take{shot}.json").write_text(json.dumps(actors))
    return set(scene.categories[idx])


def make_heads(root, out):
    import trimesh

    # An opaque inner shell fills the sensor cutout on the visual-only demo rig.
    def liner(level):
        inner = trimesh.creation.icosphere(subdivisions=level)
        inner.vertices = inner.vertices * [0.058, 0.052, 0.072] + [0.003, 0.0, 0.444]
        return inner

    visor = trimesh.load("checkpoints/video-to-sim/assets/g1_o6/meshes/head_link.STL") + liner(3)
    np.savez(out / "visor.npz", v=visor.vertices.astype("f"), f=visor.faces.astype("i"))
    for lod in (1, 2):
        file = f"robot{lod}.npz"
        with np.load(root / file) as z:
            v, f = z["v"], z["f"]
        m = liner(3 - lod)
        attr = np.tile([0, 0, 0, 0.1, 0.15, 0.21, 19], (len(m.vertices), 1))
        np.savez(
            out / file,
            v=np.vstack([v, np.c_[m.vertices, attr]]).astype("f"),
            f=np.vstack([f, m.faces + len(v)]).astype("i"),
        )


def main():
    prepare()
    root = Path(os.environ["W"])
    out = root / "isaac"
    out.mkdir(exist_ok=True)
    a = Path(os.environ["A"]) / "run"
    r = Path(os.environ["R"]) / "deploy"
    opening, door = recorded_take(a / "prepared", "door", out)
    fetch, cans = recorded_take(r / "rtx_dual/prepared", "cans", out)
    geometry = json.loads((r / "rtx_dual/prepared/geometry.json").read_text())
    mapping = np.array(geometry["mapping_mj_to_office"])
    with np.load(r / "video_u345/rec/traj_world0.npz") as z:
        np.testing.assert_allclose(
            z["qpos"][::2, :3] @ mapping[:3, :3].T + mapping[:3, 3] + cans["shift_m"],
            fetch[:, 1, :3, 3],
            atol=1e-5,
        )
    # A single high-detail G1 asset drives every foreground take.
    with np.load(out / "door.npz") as a, np.load(out / "cans.npz") as b:
        for key in a.files:
            if key.startswith("v"):
                np.testing.assert_allclose(a[key], b[key], atol=1e-6)
            elif key.startswith("f"):
                np.testing.assert_array_equal(a[key], b[key])
    (out / "cans.npz").unlink()
    k = door["fridge"]["door_right"]
    yaw = np.unwrap(np.arctan2(opening[:, k, 1, 0], opening[:, k, 0, 0]))
    door["travel_deg"] = float(np.rad2deg(yaw[-1] - yaw[0]))
    with np.load(r / "video_u345/rec/episodes.npz") as z:
        for side in ("left", "right"):
            cans[side + "_max_lift_m"] = float(z[side + "_object_max_lift_m"][0])
    info = {
        "door": door,
        "cans": cans,
        "door_start_frame": OPEN_START,
        "cans_begin": SECOND_START,
        "rate": FPS,
        "order": ORDER,
        "speed": 1.2,
        "mode": "Two separate recorded trials. Rigid visual replay only.",
    }
    (out / "stations.json").write_text(json.dumps(info, indent=2))
    make_heads(root, out)
    v, f = logo_mesh()
    np.savez(out / "word.npz", v=v, f=f)
    cat = set()
    for shot in [7, 0, 1, 2, 3, 4, 5, 6]:
        cat.update(ensemble_data(shot, out))
    import shutil

    for name in cat:
        shutil.copyfile(root / (name + ".npz"), out / (name + ".npz"))


if __name__ == "__main__":
    main()
