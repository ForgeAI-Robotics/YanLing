"""Select active windows of full-length BEHAVE takes at their native frame rate."""

import json
import os
from pathlib import Path

import numpy as np

TAKES = [
    "yogaball_play",
    "chairblack_sit",
    "monitor_move",
    "backpack_hug",
    "yogamat_hand",
    "suitcase_lift",
    "tablesmall_lean",
    "chairwood_hand",
    "toolbox",
    "tablesmall_move",
    "trashbin",
    "boxsmall_hand",
    "boxlarge_hand",
    "plasticcontainer",
    "chairblack_lift",
    "tablesquare_lift",
    "boxlong_hand",
    "backpack_hand",
    "chairwood_lift",
]


def windows(data, length, *, seated=False):
    contact = data["contact"]
    error = np.linalg.norm(data["palm_error"], axis=-1)
    body = data["qpos"][:, :3]
    obj = data["object_xyz"]
    candidates = []
    for start in range(0, len(body) - length + 1, 4):
        part = slice(start, start + length)
        c = contact[part] > 0.6
        good = c.any(1).mean()
        err = np.quantile(error[part][c], 0.95) if c.any() else 1.0
        travel = np.linalg.norm(np.ptp(obj[part], axis=0))
        if seated:
            score = np.ptp(body[part, 2]) + body[start, 2] - body[start + length - 1, 2]
        else:
            score = travel + 0.45 * good + 0.24 * c.all(1).mean() - 4 * err
            if err > 0.04 or good < 0.65:
                continue
        candidates.append((float(score), start))
    starts = []
    for _, start in sorted(candidates, reverse=True):
        if all(abs(other - start) > length // 2 for other in starts):
            starts.append(start)
            if len(starts) == 5:
                break
    return starts


def main():
    root = Path(os.environ["W"])
    library = root.parent / "archive"
    root.mkdir(exist_ok=True)
    for name in [
        "archive.json",
        "support.json",
        "fast",
        *["robot" + str(i) + ".npz" for i in range(3)],
        *[kind + ext for kind in ("jug", "chair", "pedal") for ext in (".npz", "00.npy")],
    ]:
        file = root / name
        if not file.exists():
            file.symlink_to(library / name)
    pool = {}
    for name in TAKES:
        stem = "Date01_Sub01_" + name
        with np.load(Path(os.environ["O"]) / "motions" / (stem + ".npz")) as data:
            pool[name] = {
                str(n): windows(data, n, seated=name.endswith("_sit")) for n in (105, 190)
            }
        for file in (stem + ".npy", name.split("_")[0] + ".npz"):
            if not (root / file).exists():
                (root / file).symlink_to(root.parent / file)
    (root / "windows.json").write_text(json.dumps(pool, indent=2))


if __name__ == "__main__":
    main()


def plan(pool, archive):
    shots = list(archive)
    shots[6] = ("boxlong_hand", pool["boxlong_hand"]["190"][0], 190, 0.48, 0, 3.12, 153.6)
    for i, (name, a, b) in enumerate(
        [
            ("yogaball_play", 0.15, 0.9),
            ("chairblack_sit", -0.25, 0.32),
            ("monitor_move", 0.55, 1.48),
            ("backpack_hug", 0.18, 0.83),
            ("yogamat_hand", 0.58, 1.24),
            ("suitcase_lift", -0.46, 0.16),
            ("tablesmall_lean", 0.24, 0.84),
            ("chairwood_hand", -0.05, -0.65),
            ("toolbox", 0.18, 1.13),
            ("tablesmall_move", -0.1, 0.63),
            ("trashbin", 0.13, 0.8),
            ("boxsmall_hand", 0.3, 1.1),
            ("boxlarge_hand", 0.1, 0.77),
            ("plasticcontainer", 0.2, 0.96),
            ("chairblack_lift", 0.33, 1.33),
            ("tablesquare_lift", 0.2, 0.66),
            ("boxlong_hand", 0.21, 0.7),
            ("backpack_hand", -0.2, 0.64),
            ("chairwood_lift", 0.5, 1.2),
        ]
    ):
        entry = (name, pool[name]["105"][0], 105, a, b, 2.85, 2.54)
        if i < 3:
            shots[2 * i + 1] = entry
        else:
            shots.append(entry)
    return shots


def add_ground_truth(shots, pool, records):
    source = {r["key"]: r for r in records}
    for name in (
        "tablesmall_lean",
        "boxtiny_hand",
        "tablesquare_lift",
        "backpack_hug",
        "boxsmall_hand",
        "backpack_hand",
    ):
        pool.pop(name, None)
    for name, a, b in [
        ("gttennisv1", 0.84, 1.48),
        ("gtdumbbellv1", 2.38, 1.51),
        ("gtpanv2", 2.32, 1.57),
        ("gtbookv10", 0.23, 1.17),
        ("gtpillowv8", 0.39, 1.02),
        ("gttripodv1", 0.1, 0.37),
        ("gtfloorlampv3", 0.12, 0.63),
        ("gtwoodchairv1", 0.2, 0.92),
    ]:
        start = source[name]["start"]
        pool[name] = {"105": [start], "190": []}
        shots.append((name, start, 105, a, b, 3.12 if name == "gttennisv1" else 2.85, 2.7))
