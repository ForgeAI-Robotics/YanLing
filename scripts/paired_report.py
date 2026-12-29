"""Recount paired solver outcomes from a matched CSV."""

import argparse
import csv
import json
from pathlib import Path


def paired(rows):
    names = [r["case"] for r in rows]
    if len(set(names)) != len(rows) or not rows:
        raise ValueError("Expected one record per unique source")
    results = {}
    for suffix in ("_1", "_3", "_9", "_13", ""):
        for method in ("yanling", "grail", "gmr"):
            key = method + suffix
            scores = [r[key] for r in rows]
            if set(scores) - {"0", "1"}:
                raise ValueError(f"Missing or invalid outcome in {key}")
            win = [v == "1" for v in scores]
            baseline = [r["yanling" + suffix] == "1" for r in rows]
            results[key] = {
                "total": len(rows),
                "passed": sum(win),
                "only_method": sum(a and not b for a, b in zip(win, baseline)),
                "only_yanling": sum(b and not a for a, b in zip(win, baseline)),
            }
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--matched", type=Path, required=True)
    args = p.parse_args()
    with args.matched.open() as f:
        comparison = paired(list(csv.DictReader(f)))
    print(json.dumps({"body": comparison}, indent=2))
