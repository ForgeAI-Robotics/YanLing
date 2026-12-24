"""Replay a pickup from the free initial state, without supplying any subsequent poses."""

from pathlib import Path

import mujoco as mj
import numpy as np


def verify(folder):
    model = mj.MjModel.from_xml_path(str(folder / "scene.xml"))
    if model.nu != 41 or model.nq != 65 or model.opt.timestep != 0.002:
        raise ValueError("Unexpected simulation configuration")
    data = mj.MjData(model)
    with np.load(folder / "replay.npz") as z:
        data.qpos[:] = z["initial"]
        expected = z["qpos"]
        controls = z["ctrl"]
    samples = {round(t * 500 / 30): t for t in range(len(expected))}
    errors = []
    for step, u in enumerate(controls):
        data.ctrl[:] = u
        mj.mj_step(model, data)
        if step in samples:
            errors.append(np.max(np.abs(data.qpos - expected[samples[step]])))
    peak = np.max(errors)
    if len(errors) != len(expected) or not np.isfinite(peak) or peak > 1e-6:
        raise ValueError(f"{folder.name} mismatch {peak}")
    print(folder.name, len(controls), "motor steps,", len(expected), "poses, maximum error", peak)


if __name__ == "__main__":
    for name in ("monitor", "luggage", "parcel"):
        verify(Path(__file__).resolve().parent / name)
