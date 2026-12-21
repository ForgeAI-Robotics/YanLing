import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from Video2Sim.repair import solve_loop
from Video2Sim.simulation.leg_quality import LEG_NAMES, oscillation_deg, unsupported_intervals


class LegQualityTests(unittest.TestCase):
    def test_elevated_toe_swing_and_task_contact_are_not_lost_support(self):
        t = np.arange(100) / 50
        ref = np.zeros((100, 4))
        measured = ref.copy()
        measured[:, 2:] = 0.03
        measured[10:90] = 0.02
        ref[10:25] = 0.035
        excluded = t >= 1.3
        periods = unsupported_intervals(t, ref, measured, excluded)
        self.assertEqual(len(periods), 1)
        self.assertAlmostEqual(periods[0]["start_s"], 0.5)
        self.assertAlmostEqual(periods[0]["duration_s"], 0.78)

    def test_oscillation_ignores_slow_reference_motion(self):
        def joint(name):
            return SimpleNamespace(qposadr=[LEG_NAMES.index(name)])

        model = SimpleNamespace(joint=joint)
        t = np.arange(200) / 50
        a = np.tile(np.sin(2 * np.pi * t)[:, None], (1, len(LEG_NAMES)))
        slow = oscillation_deg(model, a, t)
        fast = oscillation_deg(model, a + 0.05 * np.sin(2 * np.pi * 6 * t[:, None]), t)
        self.assertGreater(fast, slow + 1)
        self.assertIsNone(oscillation_deg(model, a[:8], t[:8]))

    def test_search_prefers_quieter_feasible_motion(self):
        def evaluate(scene, folder, profile):
            folder.mkdir()
            return {
                "finite": True,
                "max_joint_limit_violation_rad_or_m": 0,
                "max_penetration_m": 0,
                "contacts": {"max_contact_residual_m": 0, "contact_evidence_passed": True},
            }

        trials = iter([(True, 0.9, 1.0), (True, 0.2, 0.95), (False, 0.1, 0.0)])

        def screen(candidate, output):
            passed, noise, coverage = next(trials)
            return {
                "passed": passed,
                "free_base_balance": True,
                "loaded_contact_coverage": coverage,
                "leg_quality": {"executed_highpass_rms_deg": noise},
            }

        with tempfile.TemporaryDirectory() as folder:
            result = solve_loop(
                Path(folder),
                Path(folder),
                evaluate,
                None,
                {"max_attempts": 3},
                {"max_penetration_m": 0.01},
                screen=screen,
            )
        self.assertEqual(result["status"], "accepted")
        self.assertEqual(result["selected_attempt"], 1)
