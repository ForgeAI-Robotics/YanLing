"""Render independent close views of each audited interaction."""

import os
import subprocess
from pathlib import Path

import numpy as np

from .physical import CASES
from .render import Renderer
from .stage import PALETTE


class Inspection:
    def __init__(self, name, index):
        self.x = np.load(Path(os.environ["W"]) / ("Date01_Sub01_" + name + ".npy"))
        self.categories = np.array([name.split("_")[0]])
        self.color = PALETTE[[index % len(PALETTE)]]
        self.offset = CASES[name][1][2]

    def frame(self, t):
        pose = self.x[t : t + 1]
        center = pose[0, -1, :, 3].copy()
        center[2] += self.offset - 0.05
        theta = np.pi * 0.32 * np.cos(t / 149 * np.pi)
        back = np.array([np.cos(theta), np.sin(theta), 0.44])
        back /= np.linalg.norm(back)
        right = np.array([-np.sin(theta), np.cos(theta), 0])
        eye = center + 1.04 * back
        view = np.stack([right, np.cross(back, right), back])
        projection = np.array(
            [[1.46, 0, 0, 0], [0, 1.46 * 16 / 9, 0, 0], [0, 0, -1.0002, -0.1], [0, 0, -1, 0]]
        )
        vp = projection @ np.vstack([np.c_[view, -view @ eye], [0, 0, 0, 1]])
        return pose, eye, vp, 0


def main():
    r = Renderer(1920, 0)
    path = Path(os.environ["O"]) / "O6_contacts.mp4"
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-r",
        "30",
        "-i",
        "-",
        "-vf",
        "vflip",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-threads",
        "8",
        "-crf",
        "16",
        "-preset",
        "fast",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i, name in enumerate(CASES):
            stage = Inspection(name, i)
            for t in range(150):
                proc.stdin.write(r.render(stage, t))
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Encoding failed")


if __name__ == "__main__":
    main()
