"""Compare each source scene against the visual replay, before camera composition."""

import json
import os
from pathlib import Path
from xml.etree import ElementTree

import mujoco as mj
import numpy as np


def door_scene(trial):
    runtime = trial.parent.parent / "fridge_gpu_runtime_20261019/runtime/fqsim"
    path = (
        trial.parent / "fridge_v34_dataset_20261116/physical/standing/batch_0000/visual_scene.xml"
    )
    xml = ElementTree.parse(path)
    for node in xml.iter():
        for name in ("file", "meshdir"):
            value = node.get(name, "")
            for prefix, location in (
                ("/simple/", "simple"),
                ("/work/", "work"),
                ("/fridge/", "work/fridge_codex_20261016"),
            ):
                if value.startswith(prefix):
                    node.set(name, str(runtime / location / value[len(prefix) :]))
    model = mj.MjModel.from_xml_string(ElementTree.tostring(xml.getroot(), encoding="unicode"))
    with np.load(trial / "run/pose_cases.npz") as layout:
        i = int(layout["layout_body"])
        model.body_pos[i] = layout["placed_pos"][0]
        model.body_quat[i] = layout["placed_quat"][0]
    manifest = json.loads((trial / "run/surface.json").read_text())
    states = []
    contact_times = []
    for f in manifest["files"]:
        with np.load(trial / "run" / f) as z:
            iv = z["interval_s"][:, 0]
            states.append(z["qpos_before"][iv[:, 1] > iv[:, 0], 0])
            geom = z["ids"][:, -1]
            force = z["normal_force_N"]
            hit = np.flatnonzero(
                (force > 0)
                & np.array(
                    [manifest["geom_names"][i].startswith("asset_col_076_") for i in geom],
                    dtype=bool,
                )
            )
            if len(hit):
                intervals = np.searchsorted(z["starts"], hit, side="right") - 1
                contact_times.extend(iv[intervals, 0].tolist())
    if not contact_times:
        raise ValueError("No recorded finger contacts on refrigerator door")
    return model, np.vstack(states), min(contact_times)


def compare(model, qpos, frames):
    if (len(frames), model.nq) != qpos.shape or frames.shape[1] != model.nbody:
        raise ValueError("Source dimensions changed")
    d = mj.MjData(model)
    pose = np.tile(np.eye(4), (model.nbody, 1, 1))
    error = []
    for j, q in enumerate(qpos):
        d.qpos[:] = q
        mj.mj_kinematics(model, d)
        pose[:, :3, :3] = d.xmat.reshape(-1, 3, 3)
        pose[:, :3, 3] = d.xpos
        if j == 0:
            origin = frames[0, 1] @ np.linalg.inv(pose[1])
        error.append(np.abs(origin @ pose[1:] - frames[j, 1:]).max())
    peak = float(max(error))
    if not np.isfinite(peak) or peak > 1e-5:
        raise ValueError(f"Relative pose drift exceeds tolerance: {peak}")
    return peak


def main():
    path = Path(os.environ["W"]) / "isaac"
    trial = Path(os.environ["A"])
    root = Path(os.environ["R"]) / "deploy"
    station = json.loads((path / "stations.json").read_text())
    info = json.loads((root / "rtx_dual/prepared/geometry.json").read_text())
    parts = json.loads((root / "rtx_dual/assets/can_placement.json").read_text())
    a = np.load(path / "door.npy").transpose(0, 1, 3, 2)
    b = np.load(path / "cans.npy").transpose(0, 1, 3, 2)
    model, q, first_force = door_scene(trial)
    results = {"door_fk_max_abs": compare(model, q, a)}
    results["door_first_loaded_interval_s"] = first_force
    model = mj.MjModel.from_xml_path(info["scene"])
    with np.load(root / "video_u345/rec/traj_world0.npz") as z:
        q = z["qpos"][::2]
    for side in ("left", "right"):
        idx = info["cans"][side]["body"]
        b[:, idx] = b[:, idx] @ np.linalg.inv(parts["cans"][side]["body_T_model"])
    results["can_fk_max_abs"] = compare(model, q, b)
    data = mj.MjData(model)
    contacts = {"left": [], "right": []}
    for frame, state in enumerate(q):
        data.qpos[:] = state
        mj.mj_fwdPosition(model, data)
        pairs = model.geom_bodyid[data.contact.geom]
        for side, touch_frames in contacts.items():
            idx = info["cans"][side]["body"]
            fingers = np.arange(33, 45) if side == "left" else np.arange(56, 68)
            hit = (pairs == idx).any(axis=1) & np.isin(pairs, fingers).any(axis=1)
            if hit.any():
                touch_frames.append(frame)
    for side, frames in contacts.items():
        i = info["cans"][side]["body"]
        z = b[:, i, 2, 3]
        up = np.flatnonzero(z > z[0] + 0.03)
        if not len(up) or not frames or frames[0] >= up[0] or frames[-1] != len(b) - 1:
            raise ValueError(f"Unverified lift or end contact on {side}")
        results[side] = {
            "hand_contact_frames": len(frames),
            "first_touch": min(frames, default=None),
            "first_lift_over_3cm": int(up[0]),
            "last_touch": max(frames, default=None),
            "peak_rise_m": float(z.max() - z[0]),
            "at_end": len(b) - 1 in frames,
        }
    results["door_samples"] = len(a)
    results["retrieval_samples"] = len(b)
    results["playback_speed"] = station["speed"]
    results["scope"] = (
        "Source forward kinematics and collision detection at snapshots. No new policy rollout."
    )
    print(results)
    (path / "audit.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
