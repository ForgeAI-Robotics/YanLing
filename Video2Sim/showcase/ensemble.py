"""Cut motion at active intervals without looping, freezing or reversing the trials."""

import functools
import json
import operator
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .formation import formation
from .stage import PALETTE, ease

# Name, source frame, duration in video frames, azimuth range, distance range
PLAN = [
    ("pedal04", 8, 162, 0.05, 0.74, 5.9, 2.33),
    ("boxlong_hand", 28, 105, 1.6, 0.6, 1.52, 2.45),
    ("jug03", 31, 195, 0.28, 1.05, 2.45, 2.28),
    ("tablesmall_lift", 14, 97, 1.27, 2.49, 2.6, 1.83),
    ("chair01", 236, 198, 0.12, -0.43, 3.24, 2.94),
    ("chairblack_lift", 18, 109, 0.58, 1.2, 2.5, 1.9),
    ("pedal10", 44, 216, 0.48, 0, 2.55, 153.6),
]
BONES = 94


def trial_kind(name):
    if name.startswith("gt"):
        return name
    return name[:-2] if name[-2:].isdigit() else name.split("_")[0]


ARCHIVE_PLAN = [
    ("pedal00", 0, 190, 0.05, 0.74, 5.9, 2.45),
    PLAN[1],
    ("jug00", 24, 190, 0.12, 0.58, 2.65, 2.72),
    PLAN[3],
    ("chair00", 48, 190, 0.12, -0.43, 3.24, 2.94),
    PLAN[5],
    ("pedal00", 0, 190, 0.48, 0, 2.55, 153.6),
]


class Ensemble:
    def __init__(self, shot, custom_plan=None, excluded=()):
        root = Path(os.environ["W"])
        self.shot = shot
        archived = (root / "archive.json").is_file()
        self.plan = ARCHIVE_PLAN if archived else PLAN
        windows_file = root / "windows.json"
        windows = json.loads(windows_file.read_text()) if windows_file.exists() else {}
        if windows:
            from .variety import plan

            self.plan = plan(windows, ARCHIVE_PLAN)
            if (root / "interact.json").exists():
                from .variety import add_ground_truth

                add_ground_truth(
                    self.plan, windows, json.loads((root / "interact.json").read_text())
                )
        self.verified = (root / "verified.json").exists()
        if self.verified:
            from .verified import PLAN as verified_plan

            self.plan = list(verified_plan)
        if custom_plan is not None:
            self.plan = list(custom_plan)
        self.duration = length = self.plan[shot][2]
        self.final = shot == len(PLAN) - 1
        if self.final:
            self.pads = formation() * 1.24
        else:
            self.pads = np.array(
                [
                    (x * 3.7, 3.65 * y)
                    for y in (range(-6, 10) if windows else range(10))
                    for x in range(-7, 8)
                    if (y or abs(x) < 5) and not (windows and y == -1 and abs(x) < 2)
                ]
            )
        trials = json.loads((root / ("archive.json" if archived else "trials.json")).read_text())
        support = json.loads((root / "support.json").read_text())
        audit = json.loads((root / "fast/audit.json").read_text())
        groups = {
            g: [
                k
                for k, v in trials.items()
                if k.startswith(g) and (archived or v["max_robot_object_depth_mm"] < lim)
            ]
            for g, lim in [("chair", 9), ("jug", 3), ("pedal", 5)]
        }
        groups["carry"] = [
            r["name"]
            for r in audit
            if r["peak_non_hand_payload_force_N"] <= 0.01
            and r["loaded_fraction"] >= 0.995
            and r["visible_vertex_depth_mm"] <= 1
            and r["replay_max_error"] <= 1e-6
            and support[r["name"]]["p95"] < 0.1
        ]
        review_path = root / "reviewed.json"
        intervals = json.loads(review_path.read_text()) if review_path.exists() else {}
        if intervals:
            if self.final:
                self.plan[shot] = ("boxlarge_hand", *self.plan[shot][1:])
            elif self.plan[shot][0] not in intervals and self.plan[shot][0] not in groups["carry"]:
                raise ValueError("Unreviewed shot")
            windows = {
                n: {str(length): [start]}
                for n, (start, count) in intervals.items()
                if count >= length and n not in trials
            }
            for n in groups["carry"]:
                if n.split("_")[0] in {
                    "boxlarge",
                    "boxmedium",
                    "tablesmall",
                    "toolbox",
                    "trashbin",
                    "plasticcontainer",
                }:
                    windows[n] = {str(length): list(range(218 - length))}
        for n in excluded:
            windows.pop(n, None)
        if windows:
            groups["carry"] = [n for n in windows if windows[n][str(length)]]
        self.hero = int(np.argmin(np.linalg.norm(self.pads, axis=1)))
        rng = np.random.default_rng(723 + shot)
        names = functools.reduce(operator.iadd, groups.values(), [])
        tracks = {
            n: np.load(
                root / ((n if n in trials or n.startswith("gt") else "Date01_Sub01_" + n) + ".npy"),
                mmap_mode="r",
            )
            for n in names
        }
        if windows:
            hero_name = self.plan[shot][0]
            if hero_name not in tracks:
                tracks[hero_name] = np.load(
                    root / ("Date01_Sub01_" + hero_name + ".npy"), mmap_mode="r"
                )
        self.actors = []
        colors = []
        cats = []
        groups_seq = ["chair", "carry", "pedal", "jug", "carry", "jug", "chair", "pedal", "carry"]
        if windows:
            groups_seq = ["carry"] * 6 + ["chair", "carry", "jug", "carry", "pedal"]
            deck = []
        for i, pad in enumerate(self.pads):
            family = groups_seq[(i + shot) % len(groups_seq)]
            if intervals and family != "carry" and intervals[groups[family][0]][1] < length:
                family = "carry"
            if self.final and family == "chair":
                family = "carry"
            name = str(rng.choice(groups[family]))
            if windows and family == "carry":
                if not deck:
                    deck = list(rng.permutation(groups["carry"]))
                name = str(deck.pop())
            if i == self.hero:
                name = self.plan[shot][0]
            rate = 50 / 30 if name in trials and not archived else 1.0
            avail = len(tracks[name]) - 1 - int(np.rint((length - 1) * rate))
            start = int(
                rng.integers(
                    0,
                    min(avail, {"pedal": 145, "jug": 175, "chair": 350, "carry": 200}[family]) + 1,
                )
            )
            if name in windows:
                start = int(rng.choice(windows[name][str(length)]))
            if intervals and name in trials:
                first, size = intervals[name]
                start = int(rng.integers(first, first + size - length + 1))
            if i == self.hero:
                start = self.plan[shot][1]
            assert 0 <= start <= avail, (name, start, avail)
            frames = (
                tracks[name][start : start + length]
                if rate == 1
                else tracks[name][start + np.rint(np.arange(length) * rate).astype(int)]
            )
            theta = rng.uniform(-np.pi, np.pi)
            if i == self.hero:
                theta = -np.arctan2(frames[0, 1, 1, 0], frames[0, 1, 0, 0])
            rot = Rotation.from_euler("z", theta).as_matrix().astype("f")
            mid = (frames[:, 1, :2, 3] + frames[:, 74, :2, 3]) * 0.5 @ rot[:2, :2].T
            shift = np.r_[pad - (mid.max(0) + mid.min(0)) / 2, 0].astype("f")
            if i == self.hero:
                self.focus = gaussian_filter1d(mid + shift[:2], 10, axis=0)
                self.height = gaussian_filter1d(frames[:, 1, 2, 3], 9)
            self.actors.append((frames, rot, shift, name, start))
            colors.append(np.ones(3) if name in trials else PALETTE[(i + shot) % 6])
            cats.append(trial_kind(name))
        self.color = np.array(colors, "f")
        self.categories = np.array(cats)
        self.pose = np.zeros((len(self.actors), BONES, 3, 4), "f")
        self.rotation = np.array([x[1] for x in self.actors])
        self.shift = np.array([x[2] for x in self.actors])
        (root / f"cast{shot}.json").write_text(
            json.dumps([[actor[3], actor[4]] for actor in self.actors])
        )

    def frame(self, t):
        for i, (frames, *_) in enumerate(self.actors):
            self.pose[i, : frames.shape[1]] = frames[t]
        pose = self.rotation[:, None] @ self.pose
        pose[:, :, :, 3] += self.shift[:, None]
        u = t / (self.duration - 1)
        _, _, _, a, b, r, s = self.plan[self.shot]
        rise = ease((t - 31) / 131) if self.final else 0.0
        yaw = (a + (b - a) * u) * (1 - rise)
        angle = self.shot if self.shot < 7 else 5
        pitch = [0.31 - 0.14 * u, 0.29, 0.21 + 0.15 * u, 0.25, 0.26, 0.21, 0.29][angle] * (
            1 - rise
        ) + rise * 1.57079
        radius = r * (s * 1.24 / r) ** rise if self.final else r + (s - r) * ease(u)
        if self.shot in (0, 2, 4):
            event, dwell, zoom = {
                0: (0.52, 0.14, 0.52),
                2: (0.37, 0.16, 0.89),
                4: (0.48, 0.18, 0.62),
            }[self.shot]
            focus = np.exp(-0.5 * ((u - event) / dwell) ** 2)
            if not self.verified:
                radius -= zoom * focus
            pitch += 0.14 * focus
        z = [0.69, 0.9, self.height[t] * 0.8 + 0.104, 0.85, 0.67, 0.75, 0.72][angle]
        if self.plan[self.shot][0] == "keys":
            pitch = 0.44 + 0.28 * ease(u)
            z = 0.91
        if self.shot == 2:
            z += 0.045 * focus
        center = np.r_[self.focus[t] * (1 - rise), z]
        back = np.array([np.sin(yaw) * np.cos(pitch), -np.cos(yaw) * np.cos(pitch), np.sin(pitch)])
        eye = center + radius * back
        right = np.array([np.cos(yaw), np.sin(yaw), 0])
        view = np.stack([right, np.cross(back, right), back])
        projection = np.array(
            [[1.46, 0, 0, 0], [0, 1.46 * 16 / 9, 0, 0], [0, 0, -1.0002, -0.1], [0, 0, -1, 0]]
        )
        vp = projection @ np.vstack([np.c_[view, -view @ eye], [0, 0, 0, 1]])
        return pose, eye, vp, ease((rise - 0.56) / 0.4)
