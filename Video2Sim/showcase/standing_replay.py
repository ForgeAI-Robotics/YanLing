"""Verify a portable standing carry archive on CPU with NumPy and MuJoCo."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np


def check(root, name):
    model = mj.MjModel.from_xml_path(str(root / (name + ".xml")))
    state = mj.MjData(model)
    with np.load(root / name / "replay.npz") as z:
        state.qpos[:] = z["initial"]
        controls, expected = z["ctrl"], z["qpos"]
    samples = {round((i + 30) / 0.06): i for i in range(len(expected))}
    errors = []
    for step, ctrl in enumerate(controls):
        state.ctrl[:] = ctrl
        mj.mj_step(model, state)
        if step in samples:
            errors.append(np.max(np.abs(state.qpos - expected[samples[step]])))
    peak = np.max(errors)
    if len(errors) != len(expected) or not np.isfinite(peak) or peak > 1e-6:
        raise ValueError(f"{name} failed replay with maximum error {peak}")
    print(name, len(controls), "controls,", len(errors), "poses, max error", peak)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", default=["monitor", "luggage", "keys"])
    for entry in parser.parse_args().names:
        check(Path(__file__).resolve().parent, entry)
