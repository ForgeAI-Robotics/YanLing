"""Read a complete scalar replay panel. This check cannot certify a policy."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def quality(row):
    reasons = set(row["veto"])
    if row.get("reference_conditioned") is not False:
        reasons.add("external_reference")
    if (
        row.get("fall") is not False
        or type(row.get("steps")) is not int
        or row["steps"] <= 0
        or row.get("steps") != row.get("expected")
    ):
        reasons.add("incomplete")
        return reasons
    if row.get("stable") is not True:
        reasons.add("unstable")
    for key, limit in (
        ("error", 1e-7),
        ("peak_velocity", 8),
        ("peak_torso", 35),
        ("peak_slew", 0.25),
        ("tail_speed", 0.08),
    ):
        if not finite(row.get(key)) or not 0 <= row[key] < limit:
            reasons.add(
                {
                    "peak_velocity": "velocity",
                    "peak_torso": "torso",
                    "peak_slew": "slew",
                    "error": "physical_replay",
                }.get(key, key)
            )
    support = row.get("end_support_fraction")
    if not finite(support) or not 0.8 <= support <= 1:
        reasons.add("support")
    return reasons


def assess(rows):
    expected = {(i, False) for i in range(24)} | {(i, True) for i in range(12)}
    index = {}
    for row in rows:
        key = row["case"], row["fault"]
        if (
            type(key[0]) is not int
            or type(key[1]) is not bool
            or key not in expected
            or key in index
            or not isinstance(row["veto"], list)
        ):
            raise ValueError("Malformed or duplicate replay case")
        index[key] = row
    if set(index) != expected:
        raise ValueError("Incomplete 24 normal and 12 fault panel")
    for i in range(12):
        a, b = index[i, False], index[i, True]
        if a.get("stance") != b.get("stance"):
            raise ValueError(f"Unmatched stance for pair {i}")
        for name in ("roll", "pitch", "bias", "push_frame", "push"):
            if name not in a or name not in b or a[name] != b[name]:
                raise ValueError(f"Unmatched disturbance for pair {i}, {name}")
            values = a[name] if isinstance(a[name], list) else [a[name]]
            if len(values) != (3 if name in ("bias", "push") else 1) or not all(
                map(finite, values)
            ):
                raise ValueError("Invalid disturbance")
    reasons = {key: quality(row) for key, row in index.items()}
    ok = {
        key: not reasons[key] and row.get("passed") is True and row.get("goal") is True
        for key, row in index.items()
    }
    normal = sum(ok[i, False] for i in range(24))
    fault = sum(ok[i, True] for i in range(12))
    return {
        "normal": normal,
        "fault": fault,
        "both": sum(ok[i, False] and ok[i, True] for i in range(12)),
        "incomplete": sum("incomplete" in r for r in reasons.values()),
        "vetoed_trials": sum(bool(r) for r in reasons.values()),
        "reasons": dict(Counter(k for r in reasons.values() for k in sorted(r))),
        "panel_threshold_met": normal >= 22 and fault == 12 and not any(reasons.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels", type=Path, nargs="+")
    args = parser.parse_args()
    print(
        json.dumps(
            {str(p.resolve()): assess(json.loads(p.read_text())) for p in args.panels}, indent=2
        )
    )


if __name__ == "__main__":
    main()
