"""Named stages, exact fingerprints and atomic public results."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from .contracts import write_json


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def timestamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")


def stage_inputs(name, inputs):
    """Invalidate the stages that consume changed code, preserving upstream evidence."""
    groups = {
        "01_video": ("adapters/", "perception/media.py"),
        "02_human": ("adapters/", "perception/"),
        "03_scene_analysis": (
            "scene/director.py",
            "scene/contact_process.py",
            "scene/specification.py",
            "scene/orientation.py",
            "scene/contact_placement.py",
            "perception/media.py",
            "prompts/",
        ),
        "04_body_retarget": ("retargeting/body.py",),
        "05_hand_retarget": ("retargeting/fingers.py", "retargeting/temporal.py"),
        "06_scene_and_contacts": (
            "scene/",
            "simulation/",
            "evaluation/",
            "retargeting/contacts.py",
            "retargeting/grasp.py",
            "retargeting/mesh_grasp.py",
            "retargeting/grasp_search.py",
            "retargeting/contact_search.py",
            "retargeting/contact_regions.py",
            "retargeting/release_clearance.py",
            "retargeting/region_search.py",
            "retargeting/return_search.py",
            "retargeting/wrench.py",
            "retargeting/grip_feedback.py",
            "retargeting/clearance.py",
            "retargeting/temporal.py",
            "repair.py",
            "replay.py",
            "prompts/",
            "adapters/",
        ),
        "07_replay": ("replay.py", "retargeting/temporal.py"),
        "08_physics": (
            "simulation/",
            "evaluation/",
            "scene/orientation.py",
            "retargeting/temporal.py",
            "replay.py",
            "adapters/",
        ),
    }
    if name not in groups or "code" not in inputs:
        return inputs
    prefixes = ("pipeline.py", "contracts.py", "runtime.py", "__init__.py") + groups[name]
    code = {
        k: v
        for k, v in inputs["code"].items()
        if any(k.startswith("Video2Sim/" + prefix) for prefix in prefixes)
    }
    return {**inputs, "code": code}


class Stages:
    def __init__(self, root):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / "stages.json"
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {}

    def run(self, name, inputs, action):
        inputs = stage_inputs(name, inputs)
        signature = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
        previous = self.state.get(name, {})
        prior_signature = hashlib.sha256(
            json.dumps(stage_inputs(name, previous.get("inputs", {})), sort_keys=True).encode()
        ).hexdigest()
        if previous.get("status") == "complete" and prior_signature == signature:
            folder = self.root / previous["directory"]
            if all(
                (folder / p).is_file() and sha256(folder / p) == digest
                for p, digest in previous["outputs"].items()
            ):
                print("reuse", name, flush=True)
                return folder
        folder = self.root / name
        if folder.exists():
            folder = folder.with_name(name + "--" + timestamp())
        folder.mkdir()
        self.state[name] = {
            "status": "running",
            "signature": signature,
            "directory": folder.name,
            "inputs": inputs,
        }
        write_json(self.path, self.state)
        print("stage", name, flush=True)
        try:
            action(folder)
        except BaseException as exc:
            self.state[name].update(status="failed", error=f"{type(exc).__name__}: {exc}")
            write_json(self.path, self.state)
            raise
        self.state[name].update(
            status="complete",
            outputs={
                str(p.relative_to(folder)): sha256(p)
                for p in folder.rglob("*")
                if p.is_file() and not p.is_symlink()
            },
        )
        write_json(self.path, self.state)
        return folder
