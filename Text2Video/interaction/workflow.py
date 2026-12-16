"""Text intent, per-task MuJoCo assets, human motion, contact checks, and rendering."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from ..artifacts import sha256, write_json
from ..settings import ROOT
from .assets import export
from .checking import check
from .generic_scene import (
    UnsupportedPush,
    compile_push_scene,
    interaction_family,
    validate_push_request,
)
from .language import CYLINDRICAL_OBJECTS, OBJECT_LABELS, plan_language
from .planning import compile_plan, repaired_plan
from .runtime import model_path
from .scene import Scene

CAPABILITIES = {
    "assets": {
        **OBJECT_LABELS,
        "bin": "foot pedal trash bin",
        "pedal": "actuated by foot",
        "lid": "pedal-linked hinge",
    },
    "initial_state": "standing, requested item held in right hand; lid closed",
    "supported_effectors": {"hand": ["right"], "foot": ["right"]},
}


def initial_pose(source, output):
    import torch
    from human_body_prior.body_model.body_model import BodyModel

    with np.load(source) as data:
        values = {k: data[k] for k in ("betas", "gender", "fps")}
        values.update(local_axis_angle=data["local_axis_angle"][:1], transl=data["transl"][:1])
    np.savez_compressed(output, **values)
    gender = str(values["gender"]).upper()
    body = BodyModel(bm_fname=str(model_path("smplx") / f"SMPLX_{gender}.npz"), num_betas=16).cuda()
    angles = torch.tensor(values["local_axis_angle"], device="cuda")
    with torch.inference_mode():
        posed = body(
            root_orient=angles[:, 0],
            pose_body=angles[:, 1:].reshape(1, 63),
            trans=torch.tensor(values["transl"], device="cuda"),
            betas=torch.tensor(values["betas"].reshape(1, -1), device="cuda"),
        )
    joints = posed.Jtr[0].cpu().numpy()
    joints[:, 2] -= float(posed.v[0, :, 2].min())
    return joints


def grasp_matches_scene(folder, pose, scene):
    import trimesh
    from scipy.spatial import cKDTree

    try:
        with (
            np.load(folder / "grasp.npz") as data,
            np.load(pose) as human,
            np.load(folder / "collision_proxy.npz") as proxy,
        ):
            expected = trimesh.Trimesh(scene.paper_vertices, process=False).convex_hull
            return (
                str(data["gender"]) == str(human["gender"])
                and np.allclose(data["betas"], human["betas"], atol=1e-6)
                and all(
                    np.isfinite(data[key]).all()
                    for key in (
                        "wrist_position_in_object",
                        "wrist_rotation_in_object",
                        "finger_local_rotation_6d",
                    )
                )
                and len(proxy["vertices"]) == len(expected.vertices)
                and cKDTree(expected.vertices).query(proxy["vertices"])[0].max() < 1e-7
            )
    except (OSError, KeyError, ValueError):
        return False


def worker(log, stage, **args):
    command = [
        sys.executable,
        "-m",
        "Text2Video.interaction.worker",
        stage,
        json.dumps(args, default=str),
    ]
    with log.open("w") as stream:
        subprocess.run(command, check=True, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)


def attach_condition(plan, path, rest):
    if path is not None:
        plan["video_condition"] = str(Path(path).resolve(strict=True))
        plan["video_registration_joints"] = rest[:22].tolist()


def record_video_fit(plan, attempt, record):
    if "video_condition" in plan:
        from .video_condition import audit_prefix

        fit = audit_prefix(plan["video_condition"], attempt / "motion.npz",
                           plan["video_registration_joints"])
        record["video_fit"] = fit
        write_json(attempt / "video_fit.json", fit)


def animate_task(output, body, grasp, plan, scene, max_attempts, record):
    first_attempt = len(record["attempts"])
    for offset in range(max_attempts):
        index = first_attempt + offset
        attempt = output / f"attempt_{index:02d}"
        attempt.mkdir()
        current_plan = attempt / "plan.json"
        write_json(current_plan, plan)
        record["stage"] = "contact_refinement"
        worker(
            attempt / "hands.log",
            "hands",
            source=body,
            grasp=grasp,
            output=attempt,
            task_plan=current_plan,
        )
        feedback = check(attempt, current_plan)
        record_video_fit(plan, attempt, record)
        record["attempts"].append(
            {"index": index, "accepted": feedback["accepted"], "failures": feedback["failures"]}
        )
        write_json(output / "interaction.json", record)
        if feedback["accepted"]:
            for kind, name in (("motion", "full_body"), ("hand_detail", "hand_detail")):
                worker(
                    attempt / f"render_{name}.log",
                    "render",
                    path=attempt / f"{kind}.npz",
                    output=attempt / f"{name}.mp4",
                )
            record.update(
                stage="accepted",
                accepted=True,
                attempt=attempt.name,
                video=f"{attempt.name}/full_body.mp4",
                hand_detail=f"{attempt.name}/hand_detail.mp4",
                interaction_validation="kinematic_contact",
            )
            return record
        if any(f["code"].startswith("grasp_") for f in feedback["failures"]):
            record["stage"] = "grasp_rejected"
            return record  # Retry the grasp generator, not unrelated foot targets.
        if offset + 1 < max_attempts:
            plan, actions = repaired_plan(plan, feedback, scene)
            write_json(attempt / "repair.json", {"actions": actions, "targets": plan["targets"]})
    record["stage"] = "exhausted"
    return record


def workflow(prompt, output, max_attempts=5, plan_only=False, video_condition=None):
    if not 1 <= max_attempts <= 12:
        raise ValueError("max_attempts must be 1–12")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ["YANLING_AUTHOR_WORKSPACE"] = str(output / "author_work")
    record = {"stage": "intent", "accepted": False, "attempts": []}
    try:
        from .light_route import animate, resolve_object

        family = interaction_family(prompt)
        if family == "object":
            name = resolve_object(prompt)
            if name is None:
                raise UnsupportedPush("No matching rigid asset. See doc/text-to-video/light.md")
            return animate(prompt, name, output, record, max_attempts, plan_only, video_condition)
        if family == "push":
            validate_push_request(prompt)
        intent = plan_language(
            prompt, CAPABILITIES, model_path("qwen"), output / "language", family=family,
        )
        if family == "push":
            return animate_push(output, intent, record, plan_only, video_condition)
        requirements = {
            "objects": [
                {"id": intent["object"], "role": "grasped item"},
                {"id": intent["destination"], "role": "articulated container"},
            ],
            "mechanism": ["pedal_hinge", "lid_hinge", "pedal_to_lid"],
            "adapter": "pedal_bin_deposit",
        }
        write_json(output / "requested_assets.json", requirements)
        export(model_path("bin_scene"), output / "assets", object_kind=intent["object"])
        scene = Scene(output / "assets/scene.xml", output / "assets/geometry.npz")
        write_json(output / "scene_graph.json", scene.descriptor())
        pose = output / "initial_pose.npz"
        source = model_path("initial_pose")
        joints = initial_pose(source, pose)
        write_json(
            output / "initial_pose.json",
            {"source": str(source), "sha256": sha256(source), "retained_frames": 1},
        )
        plan = compile_plan(intent, scene, joints)
        attach_condition(plan, video_condition, joints)
        plan_path = output / "task_plan.json"
        write_json(plan_path, plan)
        record.update(stage="planned", assets="assets/assets.json")
        if plan_only:
            return record
        body = output / "body"
        record["stage"] = "body"
        worker(
            output / "body.log",
            "body",
            source=pose,
            output=body,
            task_plan=plan_path,
            iterations=320,
        )

        record["stage"] = "grasp"
        # Tight contacts on small irregular objects can need a stronger
        # distance objective than the upstream defaults for larger meshes.
        settings = ((2, 400),) if intent["object"] in CYLINDRICAL_OBJECTS else ((2, 400), (1, 600), (3, 800))
        for index, (seed, distance_weight) in enumerate(settings, start=1):
            grasp = output / f"grasp_{index:02d}"
            worker(
                output / f"grasp_{index:02d}.log",
                "grasp",
                source=body,
                output=grasp,
                geometry_path=scene.geometry,
                seed=seed,
                distance_weight=distance_weight,
            )
            if not grasp_matches_scene(grasp, pose, scene):
                continue
            grasp_report = json.loads((grasp / "grasp_report.json").read_text())
            # A static grasp is a proposal. Publication depends on the
            # hand contact and penetration checks on the animated motion.
            if not grasp_report.get("enclosure", {}).get("accepted", False):
                continue
            write_json(
                output / "grasp_provenance.json",
                {
                    "path": grasp.name,
                    "sha256": sha256(grasp / "grasp.npz"),
                    "reused": False,
                    "author_grasp_thresholds_passed": grasp_report[
                        "author_grasp_thresholds_passed"
                    ],
                },
            )
            result = animate_task(output, body, grasp, plan, scene, max_attempts, record)
            if result.get("accepted") or result["stage"] != "grasp_rejected":
                return result
        raise RuntimeError(
            "No enclosed multi-digit grasp passed animated contact and penetration checks"
        )
    except UnsupportedPush as exc:
        record.update(stage="unsupported_request", reason=str(exc))
        return record
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        fingerprint = {
            str(p.relative_to(ROOT)): sha256(p)
            for p in sorted((ROOT / "Text2Video/interaction").glob("*.py"))
        }
        record["code_sha256"] = hashlib.sha256(json.dumps(fingerprint).encode()).hexdigest()
        write_json(output / "interaction.json", record)


def animate_push(output, intent, record, plan_only, video_condition=None):
    pose = output / "initial_pose.npz"
    joints = initial_pose(model_path("initial_pose"), pose)
    plan = compile_push_scene(intent, joints, output / "assets")
    attach_condition(plan, video_condition, joints)
    write_json(output / "assets" / "assets.json", plan["asset"])
    write_json(output / "scene_graph.json", {k: plan[k] for k in ("body", "joint", "contact_geom")})
    write_json(output / "task_plan.json", plan)
    record.update(stage="planned", assets="assets/assets.json")
    if plan_only:
        return record
    attempt = output / "attempt_00"
    attempt.mkdir()
    current_plan = attempt / "plan.json"
    write_json(current_plan, plan)
    record["stage"] = "contact_refinement"
    worker(attempt / "push.log", "push", source=pose, output=attempt, task_plan=current_plan)
    feedback = json.loads((attempt / "geometry_assessment.json").read_text())
    record_video_fit(plan, attempt, record)
    record["attempts"].append({"index": 0, "accepted": feedback["accepted"], "failures": feedback["failures"]})
    if feedback["accepted"]:
        for kind, name in (("motion", "full_body"), ("hand_detail", "hand_detail")):
            worker(attempt / f"render_{name}.log", "render", path=attempt / f"{kind}.npz",
                   output=attempt / f"{name}.mp4")
        record.update(stage="accepted", accepted=True, attempt=attempt.name,
                      video=f"{attempt.name}/full_body.mp4", hand_detail=f"{attempt.name}/hand_detail.mp4",
                      interaction_validation="kinematic_contact")
    else:
        record["stage"] = "rejected_by_contact_checks"
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt-file", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-attempts", type=int, default=5)
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--video-condition", type=Path)
    args = p.parse_args()
    record = workflow(args.prompt_file.read_text(), args.output, args.max_attempts, args.plan_only, args.video_condition)
    return 0 if record["accepted"] or args.plan_only else 3


if __name__ == "__main__":
    raise SystemExit(main())
