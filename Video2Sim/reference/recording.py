"""Load source-bound observations and proposals, never a delivered reference."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from Text2Video.artifacts import sha256

from ..contracts import write_json
from ..retargeting.human_prior import human_skeleton
from ..retargeting.source_reference import fit_interaction
from ..scene.build import portable_tree
from .fit import calibrate, contact_events

ROOT = Path(__file__).resolve().parents[2]


def lookup(video):
    digest = sha256(video)
    for path in (ROOT / "config/reference").glob("*.json"):
        profile = json.loads(path.read_text())
        if digest == profile["source_sha256"]:
            return path.stem, profile
    raise ValueError("No recorded proposal for this video. Use the fresh video pipeline.")


def reconstruct(video, name, profile, resources, work, out):
    if resources.is_file():
        entries = json.loads(resources.read_text())[name]
        paths = {
            key: (resources.parent / entries[key]).resolve(strict=True) for key in profile["files"]
        }
    else:
        paths = {k: (resources / name / k).resolve(strict=True) for k in profile["files"]}
    for key, path in paths.items():
        if sha256(path) != profile["files"][key]:
            raise ValueError(f"Invalid {name} input digest for {key}")
    template = ROOT / "checkpoints/video-to-sim/body-models/smplx/SMPLX_NEUTRAL.npz"
    body = human_skeleton(paths["observations"], template)
    if len(body) != profile["frames"]:
        raise ValueError("Observation duration does not match calibration")
    initial = mj.MjModel.from_xml_path(str(paths["proposal_scene"]))
    with np.load(paths["proposal"]) as data:
        q, frames, alignment = fit_interaction(
            video,
            profile["source_sha256"],
            initial,
            body,
            profile["rate"],
            data["qpos"],
            float(data["fps"].item()),
            anchors=profile["anchors"],
        )
    alignment.update(
        observation_mode="archived_video_estimates_and_scene_proposal",
        inputs=profile["files"],
        template_sha256=sha256(template),
    )
    write_json(work / "alignment.json", alignment)
    np.savez_compressed(work / "source_fit.npz", qpos=q, proposal_frame=frames, human=body)
    tree = portable_tree(paths["scene"], out / "assets")
    if name == "jug":
        equality = tree.find("equality")
        for e in list(equality):
            if e.get("active") in ("false", "0"):
                equality.remove(e)
        for b in tree.findall(".//body[@mocap='true']"):
            tree.find("worldbody").remove(b)
    ET.ElementTree(tree).write(out / "scene.xml", encoding="utf-8", xml_declaration=True)
    m = mj.MjModel.from_xml_path(str(out / "scene.xml"))
    if m.nq != initial.nq or any(m.joint(j).name != initial.joint(j).name for j in range(m.njnt)):
        raise ValueError("Calibration changed the joint order")
    q, phase, repairs = calibrate(mj.MjModel.from_xml_path(str(paths["scene"])), q, profile, m)
    write_json(work / "calibration.json", {"profile": profile, "repairs": repairs})
    return (
        m,
        q,
        body,
        np.interp(phase, np.arange(len(frames)), frames),
        contact_events(m, profile),
        paths.get("prefix", video),
    )
