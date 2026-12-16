"""Unattended acceptance, failure, rollback and semantic repair checks."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_contact_process import process

from Video2Sim.repair import solve_loop
from Video2Sim.scene.revision import validate_revision

LIMITS = {"max_penetration_m": 0.01, "max_contact_residual_m": 0.03}


def assessment(depth=0.02, evidence=True):
    return {
        "finite": True,
        "max_joint_limit_violation_rad_or_m": 0.0,
        "max_penetration_m": depth,
        "contacts": {"max_contact_residual_m": 0.0, "contact_evidence_passed": evidence},
    }


class RepairLoopTests(unittest.TestCase):
    def test_initial_pass_does_not_call_director(self):
        with tempfile.TemporaryDirectory() as tmp:

            def revise(*args):
                raise AssertionError("Unnecessary repair")

            r = solve_loop(
                Path(tmp), Path(tmp) / "loop", lambda *a: assessment(0.0), revise, {}, LIMITS
            )
            self.assertEqual(r["status"], "accepted")
            self.assertEqual(len(r["attempts"]), 1)

    def test_failure_feedback_reaches_revision_then_succeeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seen = []

            def evaluate(scene, out, profile):
                return assessment(0.0, evidence=scene.name == "fixed")

            def revise(scene, feedback, out, attempt, deadline):
                seen.append(feedback["failure_codes"])
                return root / "fixed"

            r = solve_loop(root / "original", root / "loop", evaluate, revise, {}, LIMITS)
            self.assertEqual(seen, [["contact_uncertainty"]])
            self.assertEqual(r["selected_attempt"], 1)
            self.assertEqual(r["status"], "accepted")
            self.assertFalse(r["requires_human_takeover"])

    def test_physical_failure_triggers_another_local_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checked = []

            def screen(candidate, output):
                checked.append(candidate)
                return {"passed": len(checked) > 1, "holding_passed": len(checked) > 1}

            def no_director(*args):
                raise AssertionError("Physical failure should try local refinement first")

            result = solve_loop(
                root,
                root / "loop",
                lambda *a: assessment(0),
                no_director,
                {},
                LIMITS,
                screen=screen,
            )
            self.assertEqual(result["status"], "accepted")
            self.assertEqual(result["selected_attempt"], 1)
            self.assertEqual(result["attempts"][0]["failure_codes"], ["physics_holding"])

    def test_physics_screens_finite_candidate_without_waiving_kinematics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checked = []

            def screen(candidate, output):
                checked.append(candidate)
                return {"passed": True}

            result = solve_loop(
                root, root / "loop", lambda *args: assessment(depth=0.02), None,
                {"max_attempts": 1}, LIMITS, screen=screen,
            )
            self.assertEqual(len(checked), 1)
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["remaining_failure_codes"], ["penetration"])

    def test_safe_physical_result_accepts_alignment_diagnostic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def evaluate(*args):
                report = assessment(0)
                report["contacts"]["max_contact_residual_m"] = .04
                return report

            result = solve_loop(
                root, root / "loop", evaluate, None, {"max_attempts": 1}, LIMITS,
                screen=lambda *args: {"passed": True, "fidelity_warnings": ["hand_shape"]},
            )
            self.assertEqual(result["status"], "accepted")
            selected = Path(result["selected_candidate"]) / "assessment.json"
            self.assertEqual(json.loads(selected.read_text())["alignment_warnings"], ["contact_alignment"])

    def test_release_fidelity_failure_reruns_and_preserves_failure_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            reason = "executed_right_release_motion_disagrees_with_source"
            outcomes = iter(([reason], []))

            def screen(candidate, output):
                failures = next(outcomes)
                return {"passed": not failures, "motion_fidelity_failures": failures}

            result = solve_loop(Path(tmp), Path(tmp) / "loop", lambda *a: assessment(0),
                                None, {"max_attempts": 2}, LIMITS, screen=screen)
            self.assertEqual(result["selected_attempt"], 1)
            self.assertEqual(result["attempts"][0]["failure_codes"], [reason])
            self.assertEqual(result["status"], "accepted")

    def test_holding_coverage_ranks_rejected_replays_without_accepting_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fractions = iter((0.1, 0.7))

            def screen(candidate, output):
                return {"passed": False, "holding_passed": False, "held_contact_fraction": next(fractions)}

            result = solve_loop(
                root, root / "loop", lambda *args: assessment(depth=0), None,
                {"max_attempts": 2}, LIMITS, screen=screen,
            )
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["selected_attempt"], 1)
            self.assertEqual(result["remaining_failure_codes"], ["physics_holding"])

    def test_exhaustion_keeps_best_not_last(self):
        with tempfile.TemporaryDirectory() as tmp:
            reports = iter([assessment(0.02), assessment(0.015), assessment(0.04)])
            r = solve_loop(
                Path(tmp),
                Path(tmp) / "loop",
                lambda *a: next(reports),
                lambda s, *a: s,
                {"max_attempts": 3},
                LIMITS,
            )
            self.assertEqual(r["status"], "failed")
            self.assertEqual(r["selected_attempt"], 1)
            self.assertEqual(r["termination_reason"], "attempt_budget_exhausted")
            self.assertEqual(r["quality_thresholds"], LIMITS)

    def test_api_error_falls_back_to_local_refinement(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []

            def evaluate(scene, out, profile):
                calls.append(profile)
                return assessment(0.0, evidence=len(calls) > 1)

            def revise(*a):
                raise TimeoutError("Service timed out")

            r = solve_loop(
                Path(tmp), Path(tmp) / "loop", evaluate, revise, {"max_attempts": 3}, LIMITS
            )
            self.assertEqual(r["status"], "accepted")
            self.assertEqual(r["attempts"][1]["status"], "error")
            self.assertGreater(calls[1]["collision_weight"], calls[0]["collision_weight"])

    def test_all_builds_fail_without_human_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:

            def evaluate(*a):
                raise ValueError("Invalid mesh")

            r = solve_loop(
                Path(tmp),
                Path(tmp) / "loop",
                evaluate,
                lambda s, *a: s,
                {"max_attempts": 2},
                LIMITS,
            )
            self.assertIsNone(r["selected_candidate"])
            self.assertEqual(r["status"], "failed")
            self.assertTrue((Path(tmp) / "loop/repair_report.json").exists())

    def test_unknown_is_not_passed_by_low_geometric_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = solve_loop(
                Path(tmp),
                Path(tmp) / "loop",
                lambda *a: assessment(0.0, False),
                lambda s, *a: s,
                {"max_attempts": 1},
                LIMITS,
            )
            self.assertEqual(r["status"], "failed")
            self.assertIn("contact_uncertainty", r["remaining_failure_codes"])

    def test_deadline_stops_before_next_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("Video2Sim.repair.time.monotonic", side_effect=[0.0, 5.0, 6.0]):
                r = solve_loop(
                    Path(tmp),
                    Path(tmp) / "loop",
                    lambda *a: assessment(),
                    lambda s, *a: s,
                    {"max_wall_time_seconds": 1},
                    LIMITS,
                )
            self.assertEqual(r["termination_reason"], "time_budget_exhausted")
            self.assertEqual(r["attempts"], [])

    def test_contact_retraction_requires_frame_evidence(self):
        old = process("right_hand")
        new = process()
        with self.assertRaises(ValueError):
            validate_revision(new, old, ["frame.jpg"])
        new["revision_evidence"] = {
            key: {"reason": "New frame resolves the ambiguity", "frames": ["frame.jpg"]}
            for key in ("right_hand", "event_01")
        }
        validate_revision(new, old, ["frame.jpg"])
        with self.assertRaises(ValueError):
            validate_revision(new, old, ["different.jpg"])

    def test_original_assessment_not_mutated_by_failed_revision(self):
        with tempfile.TemporaryDirectory() as tmp:

            def revise(scene, feedback, *args):
                feedback["assessment"]["contacts"]["contact_evidence_passed"] = True
                raise ValueError("bad")

            r = solve_loop(
                Path(tmp),
                Path(tmp) / "loop",
                lambda *a: assessment(0.0, False),
                revise,
                {"max_attempts": 2},
                LIMITS,
            )
            self.assertEqual(r["status"], "failed")

    def test_real_mujoco_penetration_is_repaired(self):
        import mujoco
        import numpy as np

        from Video2Sim.replay import assess
        from Video2Sim.retargeting.contacts import refine

        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><geom type="plane" size="5 5 .1"/><body name="robot"><freejoint/><geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>'
        )
        calls = []

        def evaluate(scene, out, profile):
            calls.append(1)
            q = np.tile([0.0, 0.0, 0.04, 1.0, 0.0, 0.0, 0.0], (2, 1))
            times = np.array([0.0, 0.1])
            if len(calls) > 1:
                q, _ = refine(model, q, times, [], 7, **profile)
            report = assess(
                model,
                q,
                times,
                np.ones((2, 2), bool),
                {"max_contact_residual_m": 0.0, "contact_evidence_passed": True},
            )
            return report

        with tempfile.TemporaryDirectory() as tmp:
            r = solve_loop(Path(tmp), Path(tmp) / "loop", evaluate, lambda s, *a: s, {}, LIMITS)
            self.assertEqual(r["status"], "accepted")
            self.assertEqual(r["selected_attempt"], 1)
            self.assertIn("penetration", r["attempts"][0]["failure_codes"])

    def test_cli_boundary_writes_dependency_failure(self):
        from Video2Sim.pipeline import run

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("Video2Sim.pipeline._run", side_effect=FileNotFoundError("missing weight")),
            patch("Video2Sim.pipeline.ROOT", Path(tmp)),
        ):
            r = run("search", "missing.mp4")
            self.assertEqual(r["status"], "failed")
            self.assertFalse(r["requires_human_takeover"])
            self.assertEqual(
                json.loads((Path(r["work_directory"]) / "failure_report.json").read_text())[
                    "termination_reason"
                ],
                "execution_error",
            )


if __name__ == "__main__":
    unittest.main()
