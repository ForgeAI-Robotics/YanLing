"""Recount three frozen physical trials per case from saved evaluation reports."""

import argparse
import json
from collections import Counter
from pathlib import Path

from Text2Video.artifacts import sha256, write_json

from .conditions import native_cases
from .course_review import counts
from .inputs import load
from .refine_review import verify_selection
from .repeated_course import REPEATS


def summarize(task, runs):
    names = (
        [f"reference_{i:04d}" for i in range(51)]
        if task == "pedal"
        else [c.name for c in native_cases()]
    )
    if len(runs) != REPEATS or any(
        len(set(ids)) != len(ids) or not set(ids) <= set(names) for ids in runs
    ):
        raise ValueError("Invalid repeated case IDs")
    hits = Counter(case for ids in runs for case in ids)

    def group(cases):
        repeats = [len(set(ids).intersection(cases)) for ids in runs]
        return {
            "passes": sum(repeats),
            "attempts": len(cases) * REPEATS,
            "repeats": repeats,
            "majority": sorted(case for case in cases if hits[case] >= 2),
            "consistent": sorted(case for case in cases if hits[case] == REPEATS),
        }

    result = {"all": group(names)}
    if task != "pedal":
        for key in sorted({name.split("-")[0] for name in names}):
            result[key] = group([name for name in names if name.startswith(key + "-")])
    return result


def recount(folder):
    summary = load(folder / "summary.json")
    job = folder.parent.parent
    task = summary["task"]
    comparison = folder.parent.name == "comparison"
    if comparison:
        selected = verify_selection(job, load(job / "summary.json"))
        if selected != summary["selected"]:
            raise ValueError("Frozen comparison disagrees with development selection")
        checkpoints = {str(v["iteration"]): v for v in selected.values()}
        keys = [f"repeat_{i + 1}" for i in range(REPEATS)]
        baseline = "0"
    elif folder.parent.name == "bound-review":
        original = verify_selection(job, load(job / "summary.json"))["last"]
        if summary["source"] != original or summary["scale"] != 0.25:
            raise ValueError("Unexpected bound diagnostic")
        checkpoints = {
            "quarter": {"iteration": original["iteration"], "sha256": sha256(folder / "quarter.pt")}
        }
        if checkpoints["quarter"] != summary["candidate"]:
            raise ValueError("Changed scaled checkpoint")
        keys = [str(i) for i in range(REPEATS)]
        baseline = None
    else:
        raise ValueError("Expected a comparison or bound-review directory")
    result = {"task": task, "source_sha256": sha256(folder / "summary.json"), "scores": {}}
    for role, ck in checkpoints.items():
        runs = []
        for key in keys:
            record = summary["reviews"][role][key]
            path = folder / role / key / "evaluation.json"
            raw = load(path)
            if sha256(path) != record["report_sha256"] or raw["iteration"] != ck["iteration"]:
                raise ValueError("Changed physical report")
            counts(task, raw, ck["sha256"], "full")
            if task == "pedal" and (
                sha256(Path(raw["checkpoint"])) != ck["sha256"]
                or any(raw[k] for k in ("blocked", "perturbed", "carry_reset_with_palm"))
            ):
                raise ValueError("Wrong disposal control")
            trials = raw["trials"]
            hits = [
                r["clip"] if task == "pedal" else r["name"]
                for r in trials
                if r["paper_deposit_success" if task == "pedal" else "passed"]
            ]
            if hits != record["passed"] or len(trials) != 51:
                raise ValueError("Unexpected physical outcomes")
            runs.append(hits)
        result["scores"][role] = summarize(task, runs)
    if baseline is None:
        return result
    for values in result["scores"].values():
        initial = set(result["scores"][baseline]["all"]["consistent"])
        current = set(values["all"]["consistent"])
        values["gained"] = sorted(current - initial)
        values["lost"] = sorted(initial - current)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder.resolve()
    report = recount(folder)
    write_json(folder / "repeat-report.json", report)
    print(json.dumps({k: v["all"]["repeats"] for k, v in report["scores"].items()}))
