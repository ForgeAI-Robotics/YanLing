"""Reframe reviewed clips without changing the original pose or timing."""

import json
import os
from pathlib import Path
from shutil import copy2

import mujoco as mj
import numpy as np

from .library import save_props

CLIPS = {"jug00": "carry_bucket", "chair00": "push_chair", "pedal00": "throw_rubbish"}


def main():
    root = Path(os.environ["W"])
    source = Path(os.environ["REFERENCE_DIR"]).resolve()
    library = root.parent / "ensemble"
    (root / "fast").mkdir(parents=True, exist_ok=True)
    for pattern in ("*.npz", "Date01*.npy", "support.json", "fast/audit.json"):
        for file in library.glob(pattern):
            if file.name not in ("chair.npz", "pedal.npz", "jug.npz"):
                copy2(file, root / file.relative_to(library))
    trials = {}
    for name, stem in CLIPS.items():
        path = source / (stem + "_fitted.npz")
        xml = source / (stem + ".xml")
        model = mj.MjModel.from_xml_path(str(xml))
        data = mj.MjData(model)
        with np.load(path) as archive:
            q = archive["qpos"]
            if float(archive["fps"]) != 30 or q.shape[1] != model.nq or not np.isfinite(q).all():
                raise ValueError(str(path))
        save_props(model, name[:-2])
        x = np.empty((len(q), model.nbody, 3, 4), np.float32)
        for i, row in enumerate(q):
            data.qpos[:] = row
            mj.mj_kinematics(model, data)
            x[i, :, :, :3] = data.xmat.reshape(-1, 3, 3)
            x[i, :, :, 3] = data.xpos
        np.save(root / (name + ".npy"), x)
        trials[name] = {
            "video": str(source / (stem + ".mp4")),
            "source": str(path),
            "scene": str(xml),
            "frames": len(q),
            "fps": 30,
        }
        print(name, len(q), flush=True)
    (root / "archive.json").write_text(json.dumps(trials, indent=2))


if __name__ == "__main__":
    main()


class GripView:
    """Inspect the recorded jug lift in a moving camera without modifying the pose."""

    categories = np.array(["jug"])
    color = np.ones((1, 3), "f")
    actors = ("jug00",)

    def __init__(self, root):
        from scipy.ndimage import gaussian_filter1d

        self.poses = np.load(root / "jug00.npy")[45:217]
        self.duration = len(self.poses)
        jug = self.poses[:, 74]
        self.target = gaussian_filter1d(jug[:, :, 3] + jug[:, :, :3] @ [0, 0, 0.31], 2, axis=0)

    def frame(self, t):
        center = self.target[t]
        back = np.array([0.34, 0.87, 0.43])
        back /= np.linalg.norm(back)
        right = np.cross([0, 0, 1.0], back)
        right /= np.linalg.norm(right)
        eye = center + back * 0.68
        view = np.stack([right, np.cross(back, right), back])
        projection = np.array(
            [[1.46, 0, 0, 0], [0, 1.46 * 16 / 9, 0, 0], [0, 0, -1.0002, -0.1], [0, 0, -1, 0]]
        )
        vp = projection @ np.vstack([np.c_[view, -view @ eye], [0, 0, 0, 1]])
        return self.poses[t : t + 1], eye, vp, 0.0
