"""Compose full pickup cycles and the YanLing pullback on the shared Isaac set."""

import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .formation import formation
from .geometry import mesh
from .isaac_export import write_take
from .pickup import LEAD, smooth, support
from .pickup_audit import qualified
from .standing_props import build

CUTS = {
    1: ("monitor", 21, 190, 0.86, 2.08, 1.49, 2.41, 0.29),
    3: ("luggage", 21, 183, 2.24, 0.97, 1.47, 2.38, 0.23),
    5: ("parcel", 21, 180, 1.14, 2.44, 1.29, 1.94, 0.49),
    6: ("monitor", 19, 190, 0.37, 0, 3.55, 190.464, 0.30),
}
ORDER = [1, 3, 5, 6]
NEW = ["monitor", "luggage", "parcel"]


def visual(name):
    import trimesh

    v, f = build(name)
    basis = trimesh.creation.box().triangles.reshape(-1, 3)
    # The stand is fixed in the world frame. Only the item follows body 74.
    for size, pos, color in support(name):
        a, b = mesh(basis * 2 * size + pos, np.arange(36).reshape(-1, 3), color, 0)
        f = np.vstack([f, b + len(v)])
        v = np.vstack([v, a])
    return {"v": v.astype("f"), "f": f.astype("i")}


def scene(root, k):
    hero, start, n, a, b, r0, r1, pitch = CUTS[k]
    final = k == 6
    pads = (
        formation() * 1.24
        if final
        else np.array(
            [
                (x * 3.7, y * 3.65)
                for x in range(-6, 7)
                for y in range(-6, 7)
                if (x, y) == (0, 0) or x * x + y * y >= 2
            ]
        )
    )
    center = int(np.argmin(np.linalg.norm(pads, axis=1)))
    motions = {name: np.load(root / f"Date01_Sub01_{name}.npy") for name in NEW}
    rng = np.random.default_rng(3141 + k)
    actors = []
    categories = []
    for i, pad in enumerate(pads):
        name = hero if i == center else str(rng.choice(list(motions)))
        seq = motions[name]
        if i == center:
            first = start
        else:
            first = int(rng.integers(9, min(len(seq) - n, 27) + 1))
        track = seq[first : first + n]
        if not len(track) == n:
            raise ValueError(name)
        if name in NEW and first > LEAD + 2:
            raise ValueError("Pickup cut starts too late")
        yaw = (
            -np.arctan2(track[0, 1, 1, 0], track[0, 1, 0, 0])
            if i == center
            else rng.uniform(-np.pi, np.pi)
        )
        matrix = Rotation.from_euler("z", yaw).as_matrix().astype("f")
        off = np.r_[pad, 0] - (matrix @ track[0, 1, :, 3]) * [1, 1, 0]
        if i == center:
            # Anchor the lens to the object while keeping both wrists in view.
            target = gaussian_filter1d(track[:, 74, :, 3] @ matrix.T + off, 7, axis=0)
            target[:, :2] *= 0.81
            target[:, 2] = 0.895 + 0.63 * (target[:, 2] - 0.85)
            if final:
                target[:, :2] = np.array([0.35, 0]) + pad
                target[:, 2] = 0.73
        actors.append((track, matrix, off.astype("f"), name, first))
        categories.append(name)
    cast = SimpleNamespace(
        pads=pads,
        final=final,
        hero=center,
        actors=actors,
        categories=np.array(categories),
        color=np.ones((len(actors), 3)),
    )
    cam = []
    for j in range(n):
        u = j / (n - 1)
        rise = smooth((j - 31) / 131) if final else 0.0
        yaw = (a + (b - a) * u) * (1 - rise)
        el = pitch * (1 - rise) + rise * 1.57079
        if final:
            radius = r0 * (r1 / r0) ** rise
        else:
            radius = r0 + (r1 - r0) * smooth((u - 0.18) / 0.60) - 0.30 * smooth((u - 0.77) / 0.23)
        back = np.array([np.sin(yaw) * np.cos(el), -np.cos(yaw) * np.cos(el), np.sin(el)])
        right = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        cam.append(
            [
                right,
                np.cross(back, right),
                back,
                target[j] * [1 - rise, 1 - rise, 1] + radius * back,
            ]
        )
    return cast, np.array(cam)


def export(root):
    out = root / "isaac"
    out.mkdir(exist_ok=True)
    for f in ("g1", "visor", "robot1", "robot2", "word"):
        shutil.copyfile(Path(os.environ["Y"]) / "isaac" / f"{f}.npz", out / f"{f}.npz")
    for name in NEW:
        if not qualified(json.loads((root / "calibrated" / f"{name}.json").read_text())):
            raise ValueError(name)
        np.savez(out / f"{name}.npz", **visual(name))
    for k in ORDER:
        cast, cam = scene(root, k)
        objects = write_take(k, out, cast, cam, np.zeros(len(cam)), NEW)
        manifest = out / f"take{k}.json"
        cast_rows = json.loads(manifest.read_text())
        for actor in cast_rows:
            actor["rigid_prop"] = actor["hero"]
        manifest.write_text(json.dumps(cast_rows))
        if not objects.issubset(NEW):
            raise ValueError(objects)
        print(k, objects, flush=True)


def verify_cast(root):
    from .isaac_audit import compare
    from .pickup import model

    errors = {}
    seen = set()
    for k in ORDER:
        directory = root / "isaac"
        actors = json.loads((directory / f"take{k}.json").read_text())
        hero = [a["track"] for a in actors if a["hero"]]
        if hero != [f"{CUTS[k][0]}_{CUTS[k][1]}"]:
            raise ValueError("Unexpected featured track")
        with np.load(directory / f"take{k}.npz") as recorded:
            for actor in actors:
                name = actor["name"]
                key = actor["track"]
                first = int(key.split("_")[-1])
                if name not in NEW or first > LEAD + 2 or actor["delay"] != 0:
                    raise ValueError(f"Late or unverified cut {key}")
                if (k, key) in seen and not actor["hero"]:
                    continue
                seen.add((k, key))
                frames = recorded[key]
                original = np.load(root / f"Date01_Sub01_{name}.npy", mmap_mode="r")
                if not np.array_equal(frames, original[first : first + len(frames)]):
                    raise ValueError(f"Pose mismatch in {key}")
                if actor["hero"]:
                    with np.load(root / "calibrated" / f"{name}.npz") as s:
                        q = s["qpos"][first : first + len(frames)]
                    h = np.tile(np.eye(4), (*frames.shape[:2], 1, 1))
                    h[:, :, :3] = frames
                    errors[str(k)] = compare(model(name), q, h)
    if len(errors) != len(ORDER):
        raise ValueError("A featured track was skipped during verification")
    return {"max_staged_matrix_error": errors, "unique_cut_windows": len(seen)}


def publish(root, out, frames):
    from .isaac_edit import encode

    evidence = verify_cast(root)
    results = {name: json.loads((root / "calibrated" / f"{name}.json").read_text()) for name in NEW}
    if not all(map(qualified, results.values())):
        raise ValueError("Physical checks failed")
    film = encode(frames, ORDER, out / "YanLing_pickup_Isaac.mp4", CUTS, blend=0, tag="final")
    record = {
        "video": film,
        "contacts": results,
        "renderer": "Isaac Sim 4.5 RTX, 30 Hz rigid playback of independent MuJoCo trials",
        "retarget": "InterAct corrected OMOMO -> YanLing body.retarget (frozen UMR neutral shape) -> fingers.fit (SMPL-X native) -> task-specific contact and two-foot motor calibration",
        "clips": CUTS,
        "sources": {n: json.loads((root / f"{n}_source.json").read_text()) for n in NEW},
        "evidence": evidence,
        "replay": str(out / "InterAct_pickup_replay.zip"),
        "limitations": "Lightweight proxies on stands. Bimanual side grasps. Adapted range and support. Independent stations. No deployment or inference from RGB.",
    }
    (out / "result.json").write_text(json.dumps(record, indent=2))
    print(film, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export", "publish"], default="export", nargs="?")
    root = Path(os.environ["T"])
    if parser.parse_args().action == "export":
        export(root)
    else:
        publish(root, Path(os.environ["O"]), Path(os.environ["J"]))
