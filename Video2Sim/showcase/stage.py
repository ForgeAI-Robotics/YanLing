"""Deterministic casting, camera paths and physical arrangement of the ensemble."""

import itertools
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

TAKES = [
    "boxlarge_hand",
    "boxlong_hand",
    "chairblack_lift",
    "chairwood_lift",
    "plasticcontainer",
    "tablesmall_lift",
    "tablesmall_move",
    "suitcase_lift",
    "trashbin",
    "toolbox",
    "backpack_hand",
    "yogamat_hand",
    "boxmedium_hand",
    "tablesquare_lift",
]
SHOTS = [
    ("boxlong_hand", 695),
    ("chairblack_lift", 0),
    ("tablesmall_lift", 1150),
    ("trashbin", 150),
]
CUTS = [0, 150, 300, 450, 780]
PALETTE = np.array(
    [
        [1, 0.43, 0.15],
        [0.11, 0.78, 0.78],
        [0.98, 0.69, 0.21],
        [0.24, 0.58, 0.99],
        [0.94, 0.31, 0.24],
        [0.5, 0.81, 0.42],
    ]
)


def letters():
    pts = []

    def stroke(*pairs):
        for a, b in itertools.pairwise(pairs):
            for p in np.linspace(a, b, max(2, round(np.linalg.norm(np.subtract(a, b)) / 0.73) + 1)):
                if all(np.linalg.norm(p - q) > 0.54 for q in pts):
                    pts.append(p)

    stroke((0, 7), (2.25, 3.7), (4.5, 7))
    stroke((2.25, 3.7), (2.25, 0))
    for x in [6.8, 29.6]:
        stroke(*[(x + 1.9 * np.cos(t), 2.2 + 2.2 * np.sin(t)) for t in np.arange(19) * np.pi / 9])
        stroke((x + 1.9, 4.4), (x + 1.9, 0))
    for x in [10.5, 22.25]:
        stroke((x, 0), (x, 4.4))
        stroke(
            (x, 3.15),
            (x + 0.65, 4.05),
            (x + 1.55, 4.4),
            (x + 2.45, 4.35),
            (x + 3.25, 3.75),
            (x + 3.55, 2.85),
            (x + 3.55, 0),
        )
    stroke((16.1, 7), (16.1, 0), (19.4, 0))
    stroke((20.55, 0), (20.55, 4.4))
    pts.append(np.array([20.55, 6.05]))
    stroke((31.5, 0), (31.35, -1), (30.7, -1.85), (29.6, -2.2), (28.7, -2.1), (27.8, -1.65))
    return (np.array(pts) - [15.75, 2.4]) * 5.8


def ease(f):
    f = np.clip(f, 0, 1)
    return f * f * (3 - 2 * f)


class Stage:
    def __init__(self, shot, physical=False):
        self.shot = shot
        duration = CUTS[shot + 1] - CUTS[shot]
        work = Path(os.environ["W"])
        rng = np.random.default_rng(2026 + shot)
        tracks = {}
        starts = {}
        if physical:
            from .formation import formation
            from .physical import CASES
        for name in CASES if physical else TAKES:
            stem = "Date01_Sub01_" + name
            tracks[name] = np.load(work / (stem + ".npy"), mmap_mode="r")
            if physical:
                starts[name] = np.arange(len(tracks[name]) - duration + 1)
                continue
            a = np.load(Path(os.environ["O"]) / "motions" / (stem + ".npz"))
            w = a["contact"]
            e = np.linalg.norm(a["palm_error"], axis=-1)
            c = a["object_xyz"]

            def cost(i, e=e, w=w, c=c):
                s = slice(i, i + duration)
                return (
                    15 * (e[s] * w[s]).max()
                    + 2 * np.maximum(0, 0.65 - w[s].max(1)).mean()
                    - 0.25 * np.ptp(c[s], axis=0).sum()
                )

            starts[name] = sorted(range(0, len(c) - duration, 10), key=cost)[:8]
        pads = (
            (formation() if physical else letters())
            if shot == 3
            else np.array(
                [[x * 3.6, y * 3.55] for y in range(11) for x in range(-7, 8) if y or abs(x) < 4]
            )
        )
        hero = np.argmin(np.linalg.norm(pads, axis=1))
        self.pads = pads
        self.actors = []
        for i, pad in enumerate(pads):
            name = rng.choice(list(tracks))
            start = int(rng.choice(starts[name]))
            theta = rng.uniform(-np.pi, np.pi)
            if i == hero:
                name, start = SHOTS[shot]
                if physical:
                    name, start = [
                        ("boxlong_hand", 0),
                        ("chairblack_lift", 6),
                        ("tablesmall_lift", 60),
                        ("trashbin", 0),
                    ][shot]
                x = tracks[name][start + 65]
                v = x[-1, :2, 3] - x[1, :2, 3]
                theta = -np.arctan2(*v[::-1]) - 0.72
            rot = Rotation.from_euler("z", theta).as_matrix().astype("f")
            data = tracks[name][start : start + duration]
            mid = (data[:, 1, :2, 3] + data[:, -1, :2, 3]) * 0.5 @ rot[:2, :2].T
            shift = np.r_[pad - (mid.max(0) + mid.min(0)) / 2, 0]
            if i == hero:
                self.focus = gaussian_filter1d(mid + shift[:2], 13, axis=0)
            self.actors.append(
                (data, name.split("_")[0], rot, shift, PALETTE[(i + shot) % len(PALETTE)])
            )
        self.rot = np.array([x[2] for x in self.actors])
        self.shift = np.array([x[3] for x in self.actors], dtype="f")
        self.color = np.array([x[4] for x in self.actors], dtype="f")
        self.categories = np.array([x[1] for x in self.actors])

    def frame(self, t):
        pose = self.rot[:, None] @ np.stack([x[0][t] for x in self.actors])
        pose[:, :, :, 3] += self.shift[:, None]
        u = t / 150
        rise = ease((t - 28) / 231) if self.shot == 3 else 0
        yaw = [-0.46 + 0.93 * u, 0.54 - 0.98 * u, -0.22 + 0.96 * u, 0.3 - 0.35 * u][self.shot] * (
            1 - rise
        )
        pitch = [0.22 + 0.105 * (1 - u), 0.36 - 0.23 * u, 0.17 + 0.23 * u, 0.22][self.shot] * (
            1 - rise
        ) + rise * 1.57079
        radius = [2.65 + 5.2 * (1 - u) ** 2, 4.6 - 2.05 * u, 2.85 + 2.8 * u, 3.2 * 48**rise][
            self.shot
        ]
        center = np.r_[self.focus[t] * (1 - rise), 0.73]
        back = np.array([np.sin(yaw) * np.cos(pitch), -np.cos(yaw) * np.cos(pitch), np.sin(pitch)])
        eye = center + radius * back
        right = np.array([np.cos(yaw), np.sin(yaw), 0])
        view = np.stack([right, np.cross(back, right), back])
        projection = np.array(
            [[1.46, 0, 0, 0], [0, 1.46 * 16 / 9, 0, 0], [0, 0, -1.0002, -0.1], [0, 0, -1, 0]]
        )
        vp = projection @ np.vstack([np.c_[view, -view @ eye], [0, 0, 0, 1]])
        return pose, eye, vp, ease((rise - 0.66) / 0.34)
