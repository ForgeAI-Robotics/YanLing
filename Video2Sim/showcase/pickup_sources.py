"""Locate continuous reach, grip and lift events from InterAct contact annotations."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def event(path):
    with np.load(path) as z:
        raw = z["motion"]
        finger = z["contact_ids"][:, 22:].reshape(-1, 2, 15).astype(bool)
    n = len(raw)
    touch = finger.any(-1)
    center = raw[:, -3:]
    p = raw[:, :156].reshape(-1, 52, 3)
    wrist = p[:, 20:22]
    r = np.linalg.norm(wrist - center[:, None], axis=-1)
    best = None
    for i in np.flatnonzero(touch.any(1) & ~np.r_[False, touch[:-1].any(1)]):
        i = int(i)
        if i < 11 or touch[i - 11 : i].any() or n < i + 36:
            continue
        both = touch[i:].all(1)
        if not both[:16].any():
            continue
        grip = i + int(both.argmax())
        release = next((j for j in range(grip + 12, n - 7) if not touch[j : j + 8].any()), n)
        if release - grip < 32 or touch[grip:release].all(1).mean() < 0.70:
            continue
        start = max(0, i - 38)
        earlier = np.flatnonzero(touch[start:i].any(1))
        if len(earlier):
            start += int(earlier[-1]) + 1
        stop = min(n, release + 34)
        h = center[:, 1]
        rest = float(np.median(h[start:i]))
        rise = float(h[grip:release].max() - rest)
        approach = float(np.min(r[start:i].max(0) - np.median(r[grip:release], axis=0)))
        if rise < 0.085 or approach < 0.063:
            continue
        drift = float(np.max(np.linalg.norm(center[start:i] - center[i - 1], axis=1)))
        down = bool(
            release < n - 10
            and abs(h[release:stop].mean() - rest) < 0.06
            and np.ptp(h[release:stop]) < 0.043
        )
        score = (
            approach
            + min(rise, 0.26)
            + 0.01 * min(i - start, 25)
            + down
            - 0.7 * drift
            + 0.2 * min(rest, 0.7)
        )
        row = {
            "path": str(path),
            "start": start,
            "first": int(i),
            "both": grip,
            "release": release,
            "stop": stop,
            "rest": rest,
            "down": down,
            "rise": rise,
            "approach": approach,
            "drift": drift,
            "score": score,
        }
        if not best or best["score"] < score:
            best = row
    return best


if __name__ == "__main__":
    d = Path(os.environ["D"])
    t = Path(os.environ["T"])
    t.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(10) as pool:
        for data, obj in [
            ("neuraldome", "keyboard"),
            ("omomo", "monitor"),
            ("omomo", "suitcase"),
            ("neuraldome", "box"),
            ("omomo", "smallbox"),
            ("omomo", "largebox"),
            ("neuraldome", "monitor"),
            ("neuraldome", "trolleycase"),
        ]:
            paths = sorted((d / data / "sequences_canonical").glob(f"*_{obj}_*/data.npz"))
            scores = sorted([s for s in pool.map(event, paths) if s], key=lambda s: -s["score"])
            (t / f"{data}_{obj}.json").write_text(json.dumps(scores, indent=2))
            print(data, obj, len(scores), len(paths), sum(v["down"] for v in scores), flush=True)


SOURCES = {
    "monitor": ("monitor", "sub11_monitor_047"),
    "luggage": ("suitcase", "sub14_suitcase_007"),
    "parcel": ("smallbox", "sub8_smallbox_026"),
}


def prepare(name):
    import trimesh

    from .interact import targets
    from .motion import SCALE

    obj, subject = SOURCES[name]
    root = Path(os.environ["D"]) / "omomo"
    output = Path(os.environ["T"])
    path = root / "sequences_canonical" / subject / "data.npz"
    row = event(path)
    if not row or not row["down"] or row["drift"] > 0.022 or row["first"] - row["start"] < 15:
        raise ValueError(f"Incomplete pickup and release for {name}")
    with np.load(path) as z:
        ix = slice(row["start"], row["stop"])
        u = z["motion"][ix]
        fingers = z["contact_ids"][ix, 22:].reshape(-1, 2, 15)
    m = trimesh.load(root / "objects" / obj / (obj + ".obj"), force="mesh", process=False)
    goals = targets(u, np.asarray(m.vertices)[:: max(1, len(m.vertices) // 4000)] * SCALE)
    np.savez_compressed(
        output / f"{name}_source.npz",
        joints=goals[0],
        body=goals[1],
        object=goals[-2],
        rotation=goals[-1],
        fingers=fingers,
    )
    (output / f"{name}_source.json").write_text(json.dumps(row, indent=2))
