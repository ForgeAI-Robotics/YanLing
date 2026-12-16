"""Validate and refit an exported scene reference without authorizing training."""

import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

from Text2Video.artifacts import index_run, sha256, task_run

from .contracts import SCHEMA as SIMULATION_SCHEMA
from .contracts import write_json
from .retargeting.stabilize import fit_supported

SCHEMA = "yanling.reference-review.v1"
CORE = ("scene.xml", "contacts.json", "reference.npz")


def artifacts(folder, paths):
    return {
        str(p.relative_to(folder)): {"path": str(p.relative_to(folder)), "sha256": sha256(p)}
        for p in paths
    }


def scene_assets(folder):
    """Only accept flattened scenes with local, relative asset references."""
    scene = ET.parse(folder / "scene.xml")
    if scene.findall(".//include") or any(
        key in compiler.attrib
        for compiler in scene.findall("compiler")
        for key in ("meshdir", "texturedir", "assetdir")
    ):
        raise ValueError("Flatten scene includes and asset directories before export")
    paths = set()
    for node in scene.findall(".//*[@file]"):
        rel = Path(node.attrib["file"])
        if rel.is_absolute() or ".." in rel.parts or rel.parts[:1] != ("assets",):
            raise ValueError(f"Expected a local scene asset under assets/: {rel}")
        p = folder / rel
        if not p.resolve(strict=True).is_relative_to(folder):
            raise ValueError(f"Scene asset escapes the export: {rel}")
        paths.add(p)
    return sorted(paths)


def validate_motion(model, arrays, events):
    q, t = arrays["qpos"], arrays["time_s"]
    if (
        t.ndim != 1
        or len(t) < 3
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
        or not np.allclose(np.diff(t), t[1] - t[0])
        or q.shape != (len(t), model.nq)
        or not np.isfinite(q).all()
    ):
        raise ValueError("Expected finite scene poses and a uniform increasing clock")
    names = [model.joint(i).name for i in range(model.njnt)]
    if arrays["joint_names"].tolist() != names:
        raise ValueError("Joint order does not match the scene")
    for j, kind in enumerate(model.jnt_type):
        if kind in (mj.mjtJoint.mjJNT_FREE, mj.mjtJoint.mjJNT_BALL):
            adr = model.jnt_qposadr[j] + (3 if kind == mj.mjtJoint.mjJNT_FREE else 0)
            if not np.allclose(np.linalg.norm(q[:, adr : adr + 4], axis=1), 1, atol=1e-4):
                raise ValueError("Non-unit scene rotation")
    if not events:
        raise ValueError("Expected interaction events")
    for e in events:
        body, start, end = e["target_body"], e["start_frame"], e["end_frame"]
        if (
            not all(type(x) is int for x in (body, start, end))
            or not 0 <= start < end <= len(t)
            or not 0 <= body < model.nbody
            or e.get("target_name", model.body(body).name) != model.body(body).name
            or not start <= e.get("opening_frame", end) <= end
        ):
            raise ValueError("Invalid contact interval or target body")


def core_files(folder, report):
    """Resolve the two supported upstream contracts, never promoting a failed run."""
    files = report["files"]
    if report.get("schema") == SIMULATION_SCHEMA:
        if (
            report.get("status") != "reference_ready"
            or report.get("kinematic_quality_passed") is not True
        ):
            raise ValueError("Video2Sim has not accepted this source")
        labels = ("scene", "contacts", "kinematic-reference")
    else:
        labels = CORE
    paths = {}
    for name, label in zip(CORE, labels, strict=True):
        entry = files[label]
        # v1 reviews used absolute local paths. Only read the sibling file.
        p = folder / (entry["path"] if label != name else name)
        if (
            not p.resolve(strict=True).is_relative_to(folder)
            or sha256(p) != entry["sha256"]
            or (name == "scene.xml" and p != folder / name)
        ):
            raise ValueError(f"Invalid source artifact: {name}")
        paths[name] = p
    return paths


def load_reference(source):
    source = Path(source).resolve(strict=True)
    folder = source.parent
    report = json.loads(source.read_text())
    if report.get("schema") != SIMULATION_SCHEMA:
        if (
            report.get("schema") != SCHEMA
            or report.get("status") != "kinematic_review"
            or report.get("training_approved") is not False
            or report.get("dynamic_execution_verified") is not False
        ):
            raise ValueError("Expected a kinematic review without training or motor approval")
        checks = report.get("geometry_checks", {})
        required = {
            "joint_limits",
            "body_acceleration",
            "hand_acceleration",
            "geometric_contacts",
            "collision_depth",
        }
        if "upstream_kinematics" in checks:
            required = {"upstream_kinematics", "upstream_reference_ready", "balance"}
        if not required.issubset(checks) or not all(v is True for v in checks.values()):
            raise ValueError("Missing or failed source geometry checks")
    files = report["files"]
    paths = core_files(folder, report)
    for p in scene_assets(folder):
        key = str(p.relative_to(folder))
        digest = sha256(p)
        # Earlier exports only recorded a SHA-256 prefix in the asset filename.
        if key in files:
            valid = files[key]["sha256"] == digest
        else:
            valid = (
                report["schema"] == SCHEMA
                and not report.get("assets_indexed")
                and p.name.startswith(digest[:12] + "_")
            )
        if not valid:
            raise ValueError(f"Scene asset integrity failure: {key}")
    model = mj.MjModel.from_xml_path(str(folder / "scene.xml"))
    with np.load(paths["reference.npz"], allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    contacts = json.loads(paths["contacts.json"].read_text())
    validate_motion(model, arrays, contacts)
    return report, model, arrays, contacts


def publish(source, run, route):
    """Refit support with the production solver and publish self-contained scene data."""
    report, model, arrays, events = load_reference(source)
    _, work, folder = task_run(
        run.parents[2],
        report["prompt"],
        "video-to-sim",
        route,
        name=run.parent.parent.name,
        run_directory=run,
    )
    q, t = arrays["qpos"], arrays["time_s"]
    fitted, fit = fit_supported(model, q, t, events)
    write_json(work / "support.json", fit)
    if not fit["passed"]:
        raise ValueError("Reference support fit failed, see intermediate/support.json")
    arrays["qpos"] = fitted
    validate_motion(model, arrays, events)
    arrays["qvel"] = velocities(model, fitted, t)
    paths = []
    for p in [source.parent / "scene.xml", *scene_assets(source.parent)]:
        dest = folder / p.relative_to(source.parent)
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(p, dest)
        paths.append(dest)
    write_json(folder / "contacts.json", events)
    paths.append(folder / "contacts.json")
    np.savez_compressed(folder / "reference.npz", **arrays)
    paths.append(folder / "reference.npz")
    source_checks = report.get("geometry_checks")
    if report["schema"] == SIMULATION_SCHEMA:
        source_checks = {"upstream_kinematics": True, "upstream_reference_ready": True}
    result = {
        "schema": SCHEMA,
        "status": "kinematic_review",
        "prompt": report["prompt"],
        "source": {
            "manifest_sha256": sha256(source),
            "source_sha256": report.get("source", {}).get("source_sha256"),
            "pose_video_sha256": report.get("source", {}).get("pose_video_sha256"),
        },
        "geometry_checks": {**source_checks, "balance": True},
        "geometry_scope": "Source checks inherited. Support fit and motion limits audited separately.",
        "support_fit": fit,
        "assets_indexed": True,
        "files": artifacts(folder, paths),
        "training_approved": False,
        "dynamic_execution_verified": False,
    }
    write_json(folder / "result.json", result)
    index_run(work, folder, result["status"])
    return folder / "result.json"


def velocities(model, q, times):
    v = np.empty((len(q), model.nv))
    for i in range(len(q)):
        a, b = max(i - 1, 0), min(i + 1, len(q) - 1)
        mj.mj_differentiatePos(model, v[i], times[b] - times[a], q[a], q[b])
    return v
