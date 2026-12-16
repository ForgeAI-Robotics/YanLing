"""Publish verified variants from a Video2Sim handoff in the owning run."""

import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from Text2Video.artifacts import index_run, sha256, task_run, write_json
from Video2Sim.contracts import SCHEMA
from Video2Sim.retargeting.balance import audit
from Video2Sim.scene.build import portable_tree
from Video2Sim.simulation.constraints import ACCEPTANCE_POLICY, rollout

from .approach import fit
from .balance import screen
from .coverage import coverage, measure, primary_target
from .grasp import release_checks, transfer
from .handoff import assess, select
from .transforms import parameters, transform


def generate(source, *, run, results, route, count, seed, attempts=2, preview=False):
    """Apply a finite sequence of proposals and publish only passing references."""
    from Video2Sim.runtime import prepare_graphics

    if not 1 <= count <= 128 or seed < 0 or not 1 <= attempts <= 8:
        raise ValueError("Invalid augmentation sampling budget")
    prepare_graphics()
    manifest = json.loads(source.read_text())
    _, work, public = task_run(
        results, manifest["prompt"], "data-augment", route, manifest["task"], run_directory=run
    )
    report_path = public / "result.json"
    report = {
        "schema": "yanling.augmented-references.v1",
        "status": "failed",
        "requested": count,
        "accepted": 0,
        "source": str(source.relative_to(run)),
        "source_sha256": sha256(source),
        "work_directory": str(work),
        "seed": seed,
        "mode": "contact_phase_pickup_pose_timing_and_approach",
        "dynamic_execution_verified": False,
        "files": {},
        "candidates": [],
    }
    write_json(report_path, {**report, "status": "running"})
    for prior in public.glob("sample_[0-9][0-9][0-9][0-9]"):
        if prior.is_dir():
            archive = work / "previous_publication"
            archive.mkdir(exist_ok=True)
            prior.rename(archive / prior.name)
    state = json.loads((run / "run.json").read_text())
    if state.get("request"):
        upstream = state.get("stages", {}).get(f"video-to-sim/{route}", {})
        if (
            upstream.get("status") != "reference_ready"
            or upstream.get("report") != report["source"]
            or upstream.get("report_sha256") != report["source_sha256"]
        ):
            report["reason"] = "source_reference_is_not_current"
    if manifest.get("schema") != SCHEMA or manifest.get("status") != "reference_ready":
        report["reason"] = "source_reference_not_accepted"
    if "reason" not in report:
        try:
            _generate(source, work, public, manifest, report, attempts, preview)
        except (KeyError, OSError, ValueError) as exc:
            report["reason"] = f"{type(exc).__name__}: {exc}"
    write_json(report_path, report)
    index_run(work, public, report["status"])
    return report_path, report


def _generate(source, work, public, manifest, report, attempts, preview):
    import mujoco

    def artifact(name):
        entry = manifest["files"][name]
        path = (source.parent / entry["path"]).resolve(strict=True)
        if not path.is_relative_to(source.parent) or sha256(path) != entry["sha256"]:
            raise ValueError(f"Invalid simulation handoff artifact: {name}")
        return path

    verified = {label: artifact(label) for label in manifest["files"]}
    physics = json.loads(verified["physics"].read_text())
    fidelity = json.loads(verified["motion-fidelity"].read_text())
    kinematics = json.loads(verified["kinematic-assessment"].read_text())
    if physics.get("passed") is not True:
        raise ValueError("Simulation handoff failed the physics gate")
    if kinematics.get("kinematic_quality_passed") is not True:
        raise ValueError("Simulation handoff failed the kinematic-assessment gate")
    if manifest.get("acceptance_policy") == ACCEPTANCE_POLICY:
        checks = physics.get("acceptance_checks")
        if physics.get("acceptance_policy") != ACCEPTANCE_POLICY or not (
            checks and all(value is True for value in checks.values())
        ):
            raise ValueError("Simulation handoff lacks safe task completion evidence")
    elif fidelity.get("passed") is not True:
        raise ValueError("Simulation handoff failed the motion-fidelity gate")
    scene = verified["scene"]
    reference = verified["kinematic-reference"]
    contacts = json.loads(verified["physical-contacts"].read_text())
    model = mujoco.MjModel.from_xml_path(str(scene))
    with np.load(reference, allow_pickle=False) as source_motion:
        arrays = {k: source_motion[k] for k in source_motion.files}
    qpos = arrays["qpos"]
    times = arrays["time_s"]
    if (
        times.ndim != 1
        or len(times) < 2
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
        or qpos.shape != (len(times), model.nq)
        or not np.isfinite(qpos).all()
    ):
        raise ValueError("Source scene and reference dimensions disagree")
    candidates = report["candidates"]
    has_grasp = any(
        e.get("kind", "grasp") in ("grasp", "carry") and e["effector"].endswith("_hand")
        for e in contacts
    )
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "config/video2sim.json").read_text())
    g1 = model.njnt >= 30 and model.nu == 41
    control = config["replay"]["actuation"]["o6"] if has_grasp else None
    tracker = None
    strict_motor = config["replay"].get("mode", "motor") == "motor"
    report["motor_required"] = strict_motor and g1
    if g1 and config.get("augmentation_motor_check", False):
        from Video2Sim.simulation.boneseed import Boneseed

        try:
            tracker = Boneseed(root / config["boneseed_bundle"])
        except (OSError, ImportError, ValueError, RuntimeError) as exc:
            if strict_motor:
                raise
            report["motor_unavailable"] = str(exc)
    report["motor_check"] = "boneseed" if tracker is not None else "not_run"
    if tracker is not None:
        try:
            baseline, _ = rollout(
                scene,
                qpos,
                times,
                contacts,
                work / "seed_motor",
                motor_policy=tracker,
                motor_control=config["replay"]["actuation"]["o6"],
            )
            report["seed_motor"] = {
                "passed": baseline["passed"],
                "checks": baseline["acceptance_checks"],
                "report": "seed_motor/physics.json",
            }
        except (FloatingPointError, ValueError, RuntimeError, OSError) as exc:
            if strict_motor:
                raise
            report["seed_motor"] = {"passed": False, "reason": str(exc)}
    target = primary_target(contacts)
    pending = list(parameters(report["requested"], report["seed"], attempts))
    accepted_bands = {b: 0 for b in ("near", "medium", "far")}
    attempted_bands = accepted_bands.copy()
    for index in range(len(pending)):
        choice = min(
            range(len(pending)),
            key=lambda i: (
                accepted_bands[pending[i]["approach_band"]],
                attempted_bands[pending[i]["approach_band"]],
            ),
        )
        values = pending.pop(choice)
        band = values["approach_band"]
        attempted_bands[band] += 1
        name = f"sample_{index:04d}"
        candidate = work / name
        candidate.mkdir()
        record = {"name": name, "parameters": values, "accepted": False}
        candidates.append(record)
        try:
            tree = portable_tree(scene, candidate / "assets")
            q, t, events = transform(model, tree, qpos, times, contacts, values)
            xml = candidate / "scene.xml"
            ET.ElementTree(tree).write(xml, encoding="utf-8", xml_declaration=True)
            variant = mujoco.MjModel.from_xml_path(str(xml))
            grasp = None
            if has_grasp and index % 2 == 0:
                q, grasp = transfer(variant, q, t, events, values["pickup_offset_m"])
            prefix = 0
            if model.njnt >= 30:
                q, t, events, prefix, checks = fit(variant, q, t, events, values)
                record["approach_checks"] = checks
            record["approach_prefix_frames"] = prefix
            record["variation"] = "relative_start_approach" if prefix else "scene_pose_and_timing"
            if grasp:
                record.update(
                    variation="relative_pickup_and_approach" if prefix else "relative_pickup",
                    grasp=grasp,
                )
            if target is not None:
                start = measure(variant, q[0], target)
                record["relative_start"] = start
                if start["head_rgb_hits"] == 0:
                    record["reason"] = "target_outside_initial_head_view"
                    continue
            if tracker is not None and prefix:

                def probe(commands, clock, stop, xml=xml, events=events, candidate=candidate):
                    _, samples = rollout(
                        xml,
                        commands,
                        clock,
                        events,
                        candidate / "motor",
                        motor_policy=tracker,
                        motor_control=config["replay"]["actuation"]["o6"],
                        motor_probe_frames=stop,
                    )
                    return samples

                try:
                    proposed, handoff = select(variant, q, t, prefix, events, target, probe)
                except (FloatingPointError, ValueError, RuntimeError, OSError) as exc:
                    handoff = {"passed": False, "reason": str(exc)}
                if handoff["passed"] and strict_motor:
                    t = proposed
                record["handoff"] = handoff
                if strict_motor and not handoff["passed"]:
                    record["reason"] = "no_supported_handoff"
                    continue
            if prefix:
                # Recheck the final clock after any motor handoff timing changes.
                record["final_approach_balance"] = screen(variant, q, t, events, prefix)
                record["full_balance"] = audit(variant, q, t, events)
                if not record["full_balance"]["passed"]:
                    record["reason"] = "interaction_balance_failed"
                    continue
            velocity = np.empty((len(q), model.nv))
            for frame in range(len(q)):
                left, right = max(0, frame - 1), min(len(q) - 1, frame + 1)
                mujoco.mj_differentiatePos(
                    model, velocity[frame], t[right] - t[left], q[left], q[right]
                )
            augmented = {"qpos": q, "qvel": velocity, "time_s": t}
            if np.allclose(np.diff(t), t[1] - t[0], rtol=1e-5, atol=1e-7):
                augmented["fps"] = 1 / (t[1] - t[0])
            if "joint_names" in arrays:
                augmented["joint_names"] = arrays["joint_names"]
            if "hand_observed" in arrays:
                observations = arrays["hand_observed"]
                if prefix:
                    observations = np.concatenate((np.zeros((prefix, 2), dtype=bool), observations))
                augmented["hand_observed"] = observations
            np.savez_compressed(candidate / "reference.npz", **augmented)
            write_json(candidate / "contacts.json", events)
            if control:
                record["o6_control"] = control
            checked, simulated = rollout(
                xml, q, t, events, candidate / "physics", motor_control=control
            )
            record["physics"] = str((candidate / "physics/physics.json").relative_to(work))
            if not checked["passed"]:
                record["reason"] = "physical_reference_validation_failed"
                continue
            if control and not (checked["holding_required"] and checked["strict_reference_passed"]):
                record["reason"] = "unverified_grasp"
                continue
            if control:
                variant = mujoco.MjModel.from_xml_path(str(xml))
                checks = release_checks(variant, simulated, t, events)
                record["release_checks"] = checks
                if not all(check["passed"] for check in checks):
                    record["reason"] = "missing_detachment"
                    continue
            if tracker is not None:
                try:
                    motor, states = rollout(
                        xml,
                        q,
                        t,
                        events,
                        candidate / "motor",
                        motor_policy=tracker,
                        motor_control=config["replay"]["actuation"]["o6"],
                    )
                    record["motor_checks"] = motor["acceptance_checks"]
                    record["motor_report"] = str(
                        (candidate / "motor/physics.json").relative_to(work)
                    )
                    if strict_motor and (not motor["passed"] or len(states) != len(t)):
                        record["reason"] = "independent_motor_validation_failed"
                        continue
                    if prefix and "frame" in handoff:
                        confirmed = assess(
                            variant, q, t, states, prefix, events, target, entry=handoff["frame"]
                        )
                        record["confirmed_handoff"] = confirmed
                        if strict_motor and not confirmed["passed"]:
                            record["reason"] = "motor_handoff_not_reproduced"
                            continue
                    if (
                        strict_motor
                        and control
                        and not all(
                            item["passed"] for item in release_checks(variant, states, t, events)
                        )
                    ):
                        record["reason"] = "motor_release_failed"
                        continue
                except (FloatingPointError, ValueError, RuntimeError, OSError) as exc:
                    if strict_motor:
                        raise
                    record["motor_error"] = str(exc)
            destination = candidate / "delivery"
            destination.mkdir()
            np.savez_compressed(destination / "replay.npz", qpos=simulated, time_s=t)
            moved = portable_tree(xml, destination / "assets")
            ET.ElementTree(moved).write(
                destination / "scene.xml", encoding="utf-8", xml_declaration=True
            )
            for file in ("reference.npz", "contacts.json"):
                shutil.copyfile(candidate / file, destination / file)
            delivered = [
                destination / file
                for file in ("scene.xml", "reference.npz", "contacts.json", "replay.npz")
            ]
            if preview and not report["accepted"]:
                from Video2Sim.replay import render

                try:
                    preview_path = destination / "preview.mp4"
                    variant = mujoco.MjModel.from_xml_path(str(destination / "scene.xml"))
                    render(variant, q, t, preview_path, 640, 480, mode="Augmented reference")
                except (OSError, RuntimeError, ValueError) as error:
                    preview_path.unlink(missing_ok=True)
                    record["preview_error"] = str(error)
                else:
                    delivered.append(preview_path)
            delivered.extend(path for path in (destination / "assets").rglob("*") if path.is_file())
            delivered_files = {}
            for path in delivered:
                key = str(path.relative_to(destination))
                relative = f"{name}/{key}"
                delivered_files[relative] = {"path": relative, "sha256": sha256(path)}
            destination.rename(public / name)
            report["files"].update(delivered_files)
            record.update(accepted=True, output=name)
            report["accepted"] += 1
            accepted_bands[band] += 1
        except (FloatingPointError, KeyError, OSError, ValueError) as exc:
            record["reason"] = f"{type(exc).__name__}: {exc}"
        if report["accepted"] == report["requested"]:
            break
    report["coverage"] = coverage(candidates)
    report["approach_bands"] = {"accepted": accepted_bands, "attempted": attempted_bands}
    report["status"] = (
        "dataset_ready"
        if report["accepted"] == report["requested"]
        else "dataset_partial"
        if report["accepted"]
        else "failed"
    )
