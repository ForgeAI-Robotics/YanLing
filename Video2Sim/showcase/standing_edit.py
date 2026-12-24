"""Rebuild a seven-shot Isaac film from reviewed and newly calibrated trials."""

import json
import os
import shutil
from pathlib import Path

import numpy as np

from .standing import qualified

PLAN = [
    ("pedal00", 0, 186, 0.12, 0.60, 6.3, 4.5),
    ("monitor", 5, 132, 0.82, 2.09, 2.8, 2.05),
    ("jug00", 24, 183, 0.18, 0.8, 4.4, 4.7),
    ("luggage", 5, 96, 2.31, 1.12, 2.5, 2.9),
    ("chair00", 114, 122, 0.27, -0.42, 4.55, 4.1),
    ("keys", 5, 132, 0.82, 2.13, 2.46, 1.87),
    ("boxlarge_hand", 12, 190, 0.45, 0, 3.05, 153.6),
]
ORDER = list(range(len(PLAN)))
ADDITIONS = [1, 3, 5]
CARRIES = [PLAN[i][0] for i in ADDITIONS]
ARCHIVE = {
    "pedal",
    "chair",
    "jug",
    "boxlarge",
    "boxmedium",
    "toolbox",
    "trashbin",
    "plasticcontainer",
}


def verify_cast(actors, hero):
    if any(a["name"] not in ARCHIVE.union(CARRIES) for a in actors):
        raise ValueError("Unreviewed object in cast")
    if [a["track"] for a in actors if a["hero"]] != [hero]:
        raise ValueError("Incorrect featured motion")


def export(root, prior):
    from .isaac_export import ensemble_data
    from .standing_props import build

    stage = root / "stage"
    out = root / "isaac"
    for d in (stage, out):
        d.mkdir(exist_ok=True)
    files = ["archive.json", "windows.json", "support.json", "verified.json", "fast"]
    for file in [
        *(prior / p for p in files),
        *prior.glob("Date01_Sub01_*.npy"),
        *(prior / (PLAN[i][0] + ".npy") for i in [0, 2, 4]),
        *(root / f"Date01_Sub01_{k}.npy" for k in CARRIES),
    ]:
        link = stage / file.name
        if not link.is_symlink():
            link.symlink_to(file.resolve(strict=True))
    intervals = {n: [start, length] for n, start, length, *_ in PLAN[:-1]}
    (stage / "reviewed.json").write_text(json.dumps(intervals))
    for name in CARRIES:
        score = json.loads((root / "calibrated" / f"{name}.json").read_text())
        if not qualified(score):
            raise ValueError(name)
        v, f = build(name)
        np.savez(out / f"{name}.npz", v=v, f=f)
    os.environ["W"] = str(stage)
    needed = set()
    for i in ORDER:
        needed.update(ensemble_data(i, out, PLAN, ("tablesmall_lift",), CARRIES))
        actors = json.loads((out / f"take{i}.json").read_text())
        verify_cast(actors, f"{PLAN[i][0]}_{PLAN[i][1]}")
        print(i, len(actors), sorted({a["name"] for a in actors}), flush=True)
    for name in sorted((needed - set(CARRIES)) | {"door", "robot1", "robot2", "visor", "word"}):
        # The old rig archive contains only G1 visual geometry.
        shutil.copyfile(
            prior / "isaac" / f"{name}.npz", out / ("g1.npz" if name == "door" else f"{name}.npz")
        )


def archive(root, output):
    import xml.etree.ElementTree as et
    from zipfile import ZIP_DEFLATED, ZipFile

    import mujoco as mj

    from .motion import ROBOT
    from .physical import scene_xml

    dest = output / "InterAct_standing_trajectories.zip"
    dependencies = set()
    with ZipFile(dest.with_suffix(".partial"), "w", ZIP_DEFLATED, compresslevel=4) as z:
        for i in ADDITIONS:
            name, start, duration, *_ = PLAN[i]
            score_path = root / "calibrated" / f"{name}.json"
            if not qualified(json.loads(score_path.read_text())):
                raise ValueError(name)
            xml = scene_xml(name).replace(str(ROBOT.resolve().parent) + "/", "")
            dependencies.update(
                node.attrib["file"] for node in et.fromstring(xml).iter() if "file" in node.attrib
            )
            z.writestr(f"{name}.xml", xml)
            z.write(root / "calibrated" / f"{name}.npz", f"{name}/replay.npz")
            z.write(root / "motions" / f"{name}.npz", f"{name}/retarget.npz")
            z.write(root / "isaac" / f"{name}.npz", f"{name}/visual_mesh.npz")
            z.write(score_path, f"{name}/audit.json")
            source = json.loads((root / f"{name}_source.json").read_text())
            source["path"] = "/".join(Path(source["path"]).parts[-4:])
            source["qpos_window"] = [start, start + duration]
            z.writestr(f"{name}/source.json", json.dumps(source, indent=2))
        for file in sorted(dependencies):
            if not file.startswith("dependencies/"):
                raise ValueError(file)
            z.write(ROBOT.parent / file, file)
        z.write(Path(__file__).with_name("standing_replay.py"), "verify.py")
        z.writestr(
            "README.md",
            f"""# YanLing G1 / O6 standing carries

Use Python with numpy and mujoco=={mj.__version__}. Extract all files together and run
`python verify.py` for CPU replay or `python verify.py monitor` for one take.
Keep the original G1 assets and InterAct dataset terms for internal research use.

Each MJCF includes the robot, floor and a dynamic compound payload. The Isaac
visual mesh is separate. Its array v stores xyz, normals, RGB and body ID.
Faces f use zero-based vertex indices. The simulator uses collision geometry
when rendering the included XML. No raw human footage is included.

- retarget.npz stores the initial G1 fit, object pose and contact weights before calibration.
- replay.npz contains reset qpos (initial), zero initial velocities, actuator commands
  (ctrl, 500 Hz), target configuration (reference, 30 Hz including lead-in) and
  simulated qpos (30 Hz after the first second). Apply each ctrl row once.
  qpos contains floating G1 position and quaternion, 51 joint angles,
  payload position and quaternion. Quaternions are wxyz. Units are SI.
- metrics columns are base height, minimum contact distance, payload centre
  tracking error, left and right contact flags, base tilt and minimum payload
  contact distance. Negative contact distance is penetration.
- source.json records the raw interval and half-open qpos_window for the cut.
  audit.json reports the replay, grip loads and sampled surface checks.

These are standing transport segments starting in contact. The simulator uses
lightweight proxies, adjusted workspace and two-foot support. These files are
for simulation only. They contain no robot deployment controller or policy.
""",
        )
    dest.with_suffix(".partial").replace(dest)
    print(dest)


def compare_staged(root):
    """Require the recorded poses to survive framing without a change of contact."""
    import mujoco as mj

    from .isaac_audit import compare
    from .physical import scene_xml

    errors = {}
    for i in ADDITIONS:
        name, start, duration, *_ = PLAN[i]
        with (
            np.load(root / "calibrated" / f"{name}.npz") as sim,
            np.load(root / "isaac" / f"take{i}.npz") as scene,
        ):
            q = sim["qpos"][start : start + duration]
            frames = scene[f"{name}_{start}"]
        h = np.tile(np.eye(4), (*frames.shape[:2], 1, 1))
        h[:, :, :3, :] = frames
        errors[name] = compare(mj.MjModel.from_xml_string(scene_xml(name)), q, h)
    return errors


def edit(root, output, frames):
    from .isaac_edit import encode

    errors = compare_staged(root)
    intro = encode(frames, ADDITIONS, output / "InterAct_standing_Isaac.mp4", PLAN)
    film = encode(frames, ORDER, output / "YanLing_InterAct_Isaac.mp4", PLAN)
    record = {
        "video": film,
        "standing_carries": intro,
        "max_staged_matrix_error": errors,
        "plan": PLAN,
        "renderer": "Isaac Sim 4.5 RTX, rigid replay at 30 Hz",
        "standing_simulation": "MuJoCo, floating base, 41 actuators, 500 Hz. Starts in bilateral contact. Scaled lightweight proxies.",
        "standing_trajectories": str(output / "InterAct_standing_trajectories.zip"),
        "standing_audit": [
            json.loads((root / "calibrated" / f"{name}.json").read_text()) for name in CARRIES
        ],
        "sources": [json.loads((root / f"{name}_source.json").read_text()) for name in CARRIES],
        "cast": [
            sorted({a["name"] for a in json.loads((root / "isaac" / f"take{i}.json").read_text())})
            for i in ORDER
        ],
    }
    (output / "result.json").write_text(json.dumps(record, indent=2))
    print(film, intro, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export", "archive", "edit"])
    root = Path(os.environ["Y"])
    action = parser.parse_args().action
    if action == "export":
        export(root, Path(os.environ["W"]))
    elif action == "archive":
        archive(root, Path(os.environ["O"]))
    else:
        edit(root, Path(os.environ["O"]), Path(os.environ["J"]))
