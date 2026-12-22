"""Reporting controls must retain failures and compare identical cases."""

import unittest

from scripts.paired_report import paired


def example(case, outcomes):
    return {
        "case": case,
        **{
            method + suffix: str(value)
            for method, value in zip(("yanling", "grail", "gmr"), outcomes)
            for suffix in ("_1", "_3", "_9", "_13", "")
        },
    }


class PairedTest(unittest.TestCase):
    def test_complementary_successes(self):
        result = paired([example("a", [1, 0, 1]), example("b", [0, 1, 0]), example("c", [0, 0, 0])])
        self.assertEqual(
            result["grail_3"], {"total": 3, "passed": 1, "only_method": 1, "only_yanling": 1}
        )
        self.assertEqual(result["gmr"]["only_yanling"], 0)

    def test_duplicate_or_missing_outcomes(self):
        row = example("a", [0, 0, 1])
        with self.assertRaises(ValueError):
            paired([row, row])
        with self.assertRaises(ValueError):
            paired([{**row, "gmr_1": ""}])
