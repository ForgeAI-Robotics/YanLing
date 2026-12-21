"""Bounded reconstruction repair with separate safety and alignment checks."""

import copy
import math
import time
from pathlib import Path

from .contracts import write_json


def diagnose(report, limits):
    contacts = report["contacts"]
    clearance = contacts.get("idle_arm_clearance", {})
    issues = []
    checks = (
        ("nonfinite_pose", not report["finite"]),
        ("joint_limits", report["max_joint_limit_violation_rad_or_m"] > 1e-4),
        ("penetration", report["max_penetration_m"] > limits["max_penetration_m"]),
        ("idle_arm_penetration", bool(clearance.get("penetrating_frames")
                                     or clearance.get("penetrating_midpoints"))),
        (
            "contact_alignment",
            contacts["max_contact_residual_m"] > limits.get("max_contact_residual_m", 0.03),
        ),
        ("contact_uncertainty", not contacts["contact_evidence_passed"]),
        (
            "pose_drift",
            report.get("max_body_joint_deviation_rad", 0)
            > limits.get("max_body_joint_deviation_rad", 0.6),
        ),
    )
    issues = [name for name, failed in checks if failed]
    quality = report.get("motion_quality", {})
    for name, default in (
        ("body_max_acceleration_rad_s2", 35.0),
        ("hand_max_acceleration_rad_s2", 60.0),
    ):
        if quality.get(name, 0.0) > limits.get(name, default):
            issues.append(name)
    score = (
        report["max_penetration_m"] / limits["max_penetration_m"]
        + contacts["max_contact_residual_m"] / limits.get("max_contact_residual_m", 0.03)
        + report["max_joint_limit_violation_rad_or_m"] / 1e-4
        + report.get("max_body_joint_deviation_rad", 0)
        / limits.get("max_body_joint_deviation_rad", 0.6)
        + 10 * (not contacts["contact_evidence_passed"])
        + 100 * (not report["finite"])
    )
    score += sum(
        quality.get(name, 0.0) / limits.get(name, default)
        for name, default in (
            ("body_max_acceleration_rad_s2", 35.0),
            ("hand_max_acceleration_rad_s2", 60.0),
        )
    )
    # Rank all observed hand phases equally. A long easy hold must not hide
    # a missing second hand. Physical acceptance remains a separate gate.
    hands = contacts.get("post_support_surface_audit", [])
    if hands:
        score += sum(
            1 - h["within_3mm_fraction"] + min(h["max_gap_m"] / 0.03, 3.0)
            for h in hands
        ) / len(hands)
    if not math.isfinite(score):
        score = 1e12
    report["strict_kinematic_quality_passed"] = not issues
    report["alignment_warnings"] = [code for code in issues if code in ("contact_alignment", "pose_drift")]
    report["kinematic_quality_passed"] = not set(issues).difference(report["alignment_warnings"])
    report["failure_codes"] = issues
    return {"failure_codes": issues, "score": float(score), "assessment": report}


def solve_loop(initial_scene, output, evaluate, revise, settings, limits, *, screen=None):
    """Callbacks isolate expensive perception from local scene/pose retries."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    maximum = int(settings.get("max_attempts", 4))
    wall = float(settings.get("max_wall_time_seconds", 900))
    if not 1 <= maximum <= 10 or not 1 <= wall <= 3600:
        raise ValueError("Invalid repair budget")
    started = time.monotonic()
    deadline = started + wall
    history = []
    best = None
    stale = 0
    reason = "attempt_budget_exhausted"
    release_shift = None
    placement = {}
    motor_adjustments = []
    hold_profile = {}
    profiles = [
        {"iterations": 30, "collision_weight": 2.0, "contact_weight": 1.0, "pose_weight": 0.2},
        {
            "iterations": 40,
            "collision_weight": 3.0,
            "contact_weight": 1.2,
            "pose_weight": 0.2,
            "source_wrist_weight": 0.8,
        },
        {
            "iterations": 45,
            "collision_weight": 4.0,
            "contact_weight": 1.4,
            "pose_weight": 0.25,
            "use_sole_targets": True,
            "use_grasp_surface_targets": True,
            "source_wrist_weight": 0.75,
        },
        {
            "iterations": 70,
            "collision_weight": 8.0,
            "contact_weight": 1.8,
            "pose_weight": 0.35,
            "use_sole_targets": True,
            "use_grasp_surface_targets": True,
            "source_wrist_weight": 1.2,
            "prefer_palm_support": True,
        },
    ]
    for i in range(maximum):
        if (
            i >= len(profiles) and release_shift is None and not placement
            and not motor_adjustments and settings.get("release_feedback_only_extra")
        ):
            break
        if time.monotonic() >= deadline:
            reason = "time_budget_exhausted"
            break
        folder = output / f"attempt_{i:02d}"
        folder.mkdir(exist_ok=True)
        evidence_failed = best and "contact_uncertainty" in best["diagnosis"]["failure_codes"]
        geometry_stalled = (
            i >= 3
            and best
            and settings.get("allow_geometry_revision")
            and bool(
                {"contact_alignment", "penetration", "physics_source_relative_object_orientation"}.intersection(
                    best["diagnosis"]["failure_codes"]
                )
            )
        )
        if i == 0:
            action = "initial"
        elif (placement or motor_adjustments) and not (evidence_failed and i > 2):
            action = "object_alignment"
        elif i % 2 == 1 and (not best or evidence_failed or geometry_stalled):
            action = "reobserve_and_rebuild"
        else:
            action = "pose_refinement"
        parent = best["attempt"] if best else None
        entry = {"attempt": i, "action": action, "parent_attempt": parent, "status": "running"}
        history.append(entry)
        write_json(output / "history.json", history)
        try:
            scene = Path(best["scene"]) if best else Path(initial_scene)
            if action == "reobserve_and_rebuild":
                scene = revise(
                    scene,
                    copy.deepcopy(best["diagnosis"])
                    if best
                    else {"failure_codes": ["initial_build_failed"]},
                    folder / "revision",
                    i,
                    deadline,
                )
            if time.monotonic() >= deadline:
                raise TimeoutError("Repair budget exhausted before evaluation")
            profile = dict(profiles[min(i, len(profiles) - 1)])
            if settings.get("release_pose_candidates"):
                clearance, recovery = [(0.07, 0.0), (0.10, 0.035), (0.07, 0.065)][min(i, 2)]
                profile.update(release_clearance_m=clearance, release_recovery_m=recovery)
            if placement and action != "reobserve_and_rebuild":
                profile["object_placement_xy_m"] = placement
                profile["align_swing_to_contact"] = i >= 2
            if action == "object_alignment" and motor_adjustments:
                profile["measured_motor_adjustments"] = motor_adjustments
            if release_shift is not None and profile.get("use_grasp_surface_targets"):
                profile["replay_release_shift"] = release_shift
                if i < len(profiles):
                    profile["prefer_palm_support"] = False
                else:
                    # Keep the preceding supported grasp and repair only the deposit.
                    profile.update({key: hold_profile[key] for key in
                                    ("prefer_palm_support", "iterations") if key in hold_profile})
            report = evaluate(scene, folder / "candidate", profile)
            diagnostic = diagnose(report, limits)
            candidate_passed = report["kinematic_quality_passed"]
            unsafe_to_screen = {"nonfinite_pose", "joint_limits"}.intersection(
                diagnostic["failure_codes"]
            )
            if screen is not None and not unsafe_to_screen and time.monotonic() < deadline:
                physical = screen(folder / "candidate", folder / "physics_screen")
                report["physical_screen"] = physical
                placement = physical.get("next_placement_xy_m", {})
                motor_adjustments = physical.get("next_motor_adjustments", [])
                release_shift = physical.get("replay_release_shift")
                if release_shift is not None:
                    hold_profile = profile.copy()
                candidate_passed = candidate_passed and physical["passed"]
                if not physical["passed"]:
                    fidelity_failures = physical.get("motion_fidelity_failures", [])
                    diagnostic["failure_codes"].extend(fidelity_failures)
                    diagnostic["failure_codes"].extend(
                        f"physics_{key.removesuffix('_passed')}"
                        for key, passed in physical.get("acceptance_checks", physical).items()
                        if key != "passed" and passed is False
                    )
                    diagnostic["score"] += 1.0 + len(fidelity_failures)
                    held_fraction = physical.get("held_contact_fraction")
                    if held_fraction is not None:
                        diagnostic["score"] += 2.0 * (1.0 - held_fraction)
            elif screen is not None:
                candidate_passed = False
            if screen is None:
                candidate_passed = report["strict_kinematic_quality_passed"]
            diagnostic["candidate_passed"] = candidate_passed
            write_json(folder / "candidate" / "assessment.json", report)
            write_json(folder / "diagnosis.json", diagnostic)
            entry.update(
                status="evaluated",
                scene=str(scene),
                profile=profile,
                score=diagnostic["score"],
                failure_codes=diagnostic["failure_codes"],
            )
            candidate = {
                "attempt": i,
                "scene": str(scene),
                "candidate": str(folder / "candidate"),
                "diagnosis": diagnostic,
            }
            def rank(item):
                physical = item["diagnosis"]["assessment"].get("physical_screen", {})
                legs = physical.get("leg_quality", {})
                return (item["diagnosis"]["candidate_passed"],
                        physical.get("free_base_balance", False),
                        physical.get("terminal_stance", True),
                        physical.get("stance_preserved", True),
                        -legs.get("longest_unplanned_lift_s", 0.0),
                        -(legs.get("executed_highpass_rms_deg") or 0.0),
                        physical.get("loaded_contact_count", 0),
                        physical.get("goal_passed", False), physical.get("holding_continuity_passed", physical.get("holding_passed", False)),
                        physical.get("measured_release_passed", physical.get("release_alignment_passed", False)),
                        physical.get("mechanism_passed", False),
                        physical.get("loaded_contact_coverage", 0.0), -item["diagnosis"]["score"])

            if best is None or rank(candidate) > rank(best):
                best = candidate
                stale = 0
            else:
                stale += 1
            # For motor replay, compare the bounded alternatives before choosing a pass.
            if candidate_passed and not report.get("physical_screen", {}).get("leg_quality"):
                best = candidate
                reason = "quality_passed"
                break
            if "nonfinite_pose" in diagnostic["failure_codes"]:
                reason = "invalid_pose"
                break
            if stale >= int(settings.get("stagnation_patience", 3)):
                reason = "no_improvement"
                break
        except Exception as error:  # noqa: BLE001 - retain diagnostics and the best valid candidate
            entry.update(status="error", error=f"{type(error).__name__}: {error}")
            write_json(folder / "error.json", entry)
            if (
                len(history) >= 2
                and history[-2].get("error") == entry["error"]
                and isinstance(error, (ValueError, KeyError, TypeError, FileNotFoundError))
            ):
                reason = "repeated_input_or_solver_error"
                break
            if isinstance(error, TimeoutError) and time.monotonic() >= deadline:
                reason = "time_budget_exhausted"
                break
        finally:
            write_json(output / "history.json", history)
    accepted = bool(best and best["diagnosis"]["candidate_passed"])
    if accepted:
        reason = "quality_passed"
    result = {
        "schema": "yanling.repair.v1",
        "status": "accepted" if accepted else "failed",
        "termination_reason": reason,
        "attempts": history,
        "selected_attempt": best["attempt"] if best else None,
        "selected_candidate": best["candidate"] if best else None,
        "selected_scene": best["scene"] if best else None,
        "quality_thresholds": limits,
        "requires_human_takeover": False,
        "remaining_failure_codes": (
            [] if accepted else best["diagnosis"]["failure_codes"] if best else ["no_valid_candidate"]
        ),
        "elapsed_seconds": time.monotonic() - started,
    }
    write_json(output / "repair_report.json", result)
    return result
