"""Audit real pipeline outputs, media integrity, handoffs and portable scene loading."""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Text2Video.artifacts import probe, sha256, write_json


def audit(run, load_scenes=False):
    run = Path(run).resolve()
    state = json.loads((run / "run.json").read_text())
    errors, media, scenes = [], [], []
    checked = 0
    reviews = {}
    if not state.get("stages"):
        errors.append("Run contains no stages")
    for stage, entry in state.get("stages", {}).items():
        report = (run / entry["report"]).resolve()
        if not report.is_relative_to(run) or not report.is_file():
            errors.append(f"Invalid stage report: {report}")
            continue
        if entry.get("report_sha256") and sha256(report) != entry["report_sha256"]:
            errors.append(f"Stage report changed after publication: {stage}")
        if entry.get("upstream_sha256"):
            stage_name, route = stage.split("/", 1)
            upstream = {
                "video-to-sim": "text-to-video",
                "data-augment": "video-to-sim",
                "policy": "data-augment",
            }[stage_name]
            parent_entry = state.get("stages", {}).get(f"{upstream}/{route}", {})
            if parent_entry.get("report_sha256") not in (None, entry["upstream_sha256"]):
                errors.append(f"Stage source changed after publication: {stage}")
        data = json.loads(report.read_text())
        if data.get("schema") == "yanling.augmentation-review.v1":
            from DataAugment.verification import verify_review

            try:
                reviews[stage] = verify_review(run, report, data)
            except (ValueError, KeyError, IndexError, TypeError, OSError) as exc:
                errors.append(f"Review audit failed in {stage}: {exc}")
        if data.get("schema") == "yanling.augmented-references.v1":
            source = (run / data["source"]).resolve()
            if (
                not source.is_relative_to(run)
                or not source.is_file()
                or sha256(source) != data["source_sha256"]
            ):
                errors.append(f"Invalid augmentation input: {stage}")
            accepted = [item for item in data["candidates"] if item["accepted"]]
            if len(accepted) != data["accepted"] or (
                data["status"] == "dataset_ready" and len(accepted) != data["requested"]
            ):
                errors.append(f"Invalid augmentation count: {stage}")
        artifacts = dict(data.get("files", {}))
        artifacts.update({k: data[k] for k in ("video", "hand_video") if data.get(k)})
        artifacts.update({k: {"path": v} for k, v in data.get("motion_files", {}).items()})
        artifacts.update({k: {"path": v} for k, v in data.get("artifacts", {}).items()})
        for key in ("scene_file", "run_report"):
            if data.get(key):
                artifacts[key] = {"path": data[key]}
        handoff_hashes = data.get("handoff_sha256", {})
        for artifact in artifacts.values():
            if artifact["path"] in handoff_hashes:
                artifact["sha256"] = handoff_hashes[artifact["path"]]
        if data.get("work_directory") and not Path(data["work_directory"]).is_relative_to(run):
            errors.append(f"Intermediate directory escapes run: {stage}")
        for label, artifact in artifacts.items():
            path = (report.parent / artifact["path"]).resolve()
            checked += 1
            if not path.is_relative_to(run) or not path.is_file():
                errors.append(f"Missing or external generated artifact: {path}")
                continue
            if artifact.get("sha256") and sha256(path) != artifact["sha256"]:
                errors.append(f"Hash mismatch: {path}")
            if path.suffix == ".mp4":
                try:
                    info = probe(path)
                    media.append({"path": str(path.relative_to(run)), **info})
                except Exception as exc:  # noqa: BLE001 - collect independent audit failures
                    errors.append(f"Video failed: {path}: {exc}")
            if load_scenes and (label in {"scene", "scene_file"} or path.name == "scene.xml"):
                try:
                    os.environ["MUJOCO_GL"] = "disable"
                    import mujoco

                    model = mujoco.MjModel.from_xml_path(str(path))
                    scenes.append({"path": str(path.relative_to(run)), "nq": model.nq})
                except Exception as exc:  # noqa: BLE001 - collect independent audit failures
                    errors.append(f"Scene failed: {path}: {exc}")
        if data.get("status") != entry["status"]:
            errors.append(f"Inconsistent stage status: {stage}")
    storage = {}
    for folder in sorted(p for p in run.iterdir() if p.is_dir()):
        files = [p for p in folder.rglob("*") if p.is_file() and not p.is_symlink()]
        storage[folder.name] = {
            "files": len(files),
            "logical_bytes": sum(p.stat().st_size for p in files),
        }
    project = run.parents[3]
    if (project / ".work").exists():
        errors.append("Unexpected separate .work directory")
    result = {
        "run": str(run),
        "pipeline_status": state["status"],
        "stages": state.get("stages", {}),
        "artifacts_checked": checked,
        "review_counts": reviews,
        "storage": storage,
        "media": media,
        "loaded_scenes": scenes,
        "errors": errors,
        "layout_passed": not errors,
        "execution_completed": state.get("execution_completed", False),
        "complete_pipeline": state["status"] == "complete"
        and state.get("completed_through") in {"video-to-sim", "data-augment"},
    }
    output = run / "verification"
    output.mkdir(exist_ok=True)
    write_json(output / "layout.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--load-scenes", action="store_true")
    args = parser.parse_args()
    result = audit(args.run, args.load_scenes)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["layout_passed"] else 1)
