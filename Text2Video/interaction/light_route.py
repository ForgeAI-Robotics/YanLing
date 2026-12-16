"""Optional LIGHT backend for human interaction with a single rigid object."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from ..artifacts import sha256, write_json
from ..settings import ROOT
from .generic_scene import UnsupportedPush

ALIASES = {
    "backpack": ("backpack", "rucksack"),
    "basketball": ("basketball",),
    "boxlarge": ("large box", "big box"),
    "boxlong": ("long box",),
    "boxmedium": ("medium box", "medium sized box", "box"),
    "boxsmall": ("small box",),
    "boxtiny": ("tiny box",),
    "chairblack": ("black chair",),
    "chairwood": ("wooden chair", "wood chair", "chair"),
    "keyboard": ("keyboard",),
    "monitor": ("monitor", "computer screen"),
    "plasticcontainer": ("plastic container",),
    "stool": ("stool",),
    "suitcase": ("suitcase", "luggage"),
    "tablesmall": ("small table",),
    "tablesquare": ("square table", "table"),
    "toolbox": ("toolbox", "tool box"),
    "trashbin": ("trashbin", "trash bin", "garbage bin", "trash can", "bin"),
    "yogaball": ("yoga ball", "exercise ball", "fitness ball"),
    "yogamat": ("yoga mat",),
}


def resolve_object(prompt):
    text = " ".join(re.findall(r"[a-z0-9]+", prompt.lower()))
    found = set()
    for label, name in sorted(
        ((label, name) for name, labels in ALIASES.items() for label in labels),
        key=lambda pair: -len(pair[0]),
    ):
        text, matches = re.subn(r"\b" + label + r"\b", " ", text)
        if matches:
            found.add(name)
    if len(found) > 1:
        raise UnsupportedPush("LIGHT requires one object category")
    return next(iter(found), None)


def animate(prompt, name, output, record, count, plan_only, video_condition):
    root = Path(
        os.environ.get("YANLING_LIGHT_ROOT", ROOT / "checkpoints/text-to-video/interaction/light")
    ).resolve()
    work = root / "data/behave/interact_work"
    frames = 180
    if video_condition:
        with np.load(video_condition) as data:
            frames = max(frames, int(np.ceil(float(data["time_s"][-1]) * 30 - 1e-4)) + 1)
        if frames > 300:
            raise UnsupportedPush("LIGHT accepts at most 300 frames of video evidence")
    plan = {
        "prompt": prompt,
        "object": name,
        "frames": frames,
        "fps": 30,
        "seed": 1,
        "guidance": 2.0,
        "candidates": min(count, 5),
        "backend": "LIGHT",
        "body": "SMPL-H neutral",
    }
    if video_condition:
        plan["video_condition"] = str(Path(video_condition).resolve(strict=True))
    path = output / "task_plan.json"
    write_json(path, plan)
    record.update(stage="planned", backend="LIGHT", object=name)
    if plan_only:
        return record
    record["stage"] = "light_sampling"
    files = [
        root / "checkpoints/light/interact_pretrained/model000248000.pt",
        work / "data/behave/objects" / name / f"{name}.obj",
        work / "data/behave/objects_bps" / name / f"{name}_1024.npy",
        work / "models/smplh/SMPLH_NEUTRAL.pkl",
        work / "assets/bps_basis_set_1024_1.npy",
        root / "checkpoints/light/interact_pretrained/args.json",
        root / "upstream/light/InterAct/stats/interact_mean.npy",
        root / "upstream/light/InterAct/stats/interact_std.npy",
    ]
    if not all(f.is_file() for f in files):
        raise FileNotFoundError(
            "Missing LIGHT assets. See doc/text-to-video/light.md and YANLING_LIGHT_ROOT"
        )
    write_json(output / "inputs.json", {str(f.relative_to(root)): sha256(f) for f in files})
    runtime = root / ".venv/bin/python"
    python = os.getenv("YANLING_LIGHT_PYTHON") or (
        str(runtime) if runtime.is_file() else sys.executable
    )
    with (output / "light.log").open("w") as log:
        result = subprocess.run(
            [python, "-m", "Text2Video.interaction.light", str(path)],
            cwd=ROOT,
            env=dict(os.environ, YANLING_LIGHT_ROOT=str(root), PYTHONDONTWRITEBYTECODE="1"),
            check=False,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if result.returncode:
        raise RuntimeError(f"LIGHT worker exited {result.returncode}. See {output / 'light.log'}")
    if video_condition:
        record["video_fit"] = json.loads((output / "video_fit.json").read_text())
        if record["video_fit"]["mean_visible_joint_error_m"] > 0.20:
            record["video_fit"]["warning"] = (
                "Weak video alignment. Review the registered body landmarks."
            )
    record["stage"] = "render"
    from .render import render

    render(output / "motion.npz", output / "full_body.mp4")
    render(output / "motion.npz", output / "hand_detail.mp4", detail=True)
    record.update(
        stage="preview_ready",
        accepted=True,
        video="full_body.mp4",
        hand_detail="hand_detail.mp4",
        interaction_validation="smplh_fit_only",
    )
    return record
