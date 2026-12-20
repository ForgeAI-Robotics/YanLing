"""Calibrate one source before attempting progressively wider fixed scene changes."""

from dataclasses import asdict
from pathlib import Path

import numpy as np

from DataAugment.fixed_layout import Layout, nearest_seed
from Text2Video.artifacts import write_json
from Video2Sim.simulation.boneseed import WEIGHTS_SHA256

from .fixed import recover_fixed


def _eligible(result):
    audit = result.get("audit", {})
    return bool(
        result.get("passed")
        and result.get("export")
        and result.get("weights") == WEIGHTS_SHA256
        and audit.get("passed")
        and audit.get("stable")
        and audit.get("goal")
        and audit.get("error", np.inf) < 1e-7
        and not audit.get("veto")
        and audit.get("legs", {}).get("stance_preserved")
        and result.get("motor_sha256")
    )


def recover_series(
    model,
    reference,
    command,
    profile,
    policy,
    servo,
    layouts,
    output,
    *,
    physics,
    strategies=(),
    palm_paths=None,
    support="desk",
    seed=607,
    epochs=2,
):
    """Apply the same sequence of strategies to every request.

    The source command is a fitted motion proposal, not motor targets. A caller
    supplies the corresponding L2 report and an ordered easy/medium/hard panel.
    A failed source preflight blocks the entire series. Each physical rejection
    in the panel is retained, including initial collisions.
    """
    if (
        not physics.get("passed")
        or not physics.get("acceptance_checks")
        or not all(physics["acceptance_checks"].values())
    ):
        raise ValueError("Expected an accepted L2 source")
    layouts = list(layouts)
    order = ("easy", "medium", "hard")
    ranks = [order.index(l.band) for l in layouts]
    if (
        not layouts
        or len({(l.band, l.index) for l in layouts}) != len(layouts)
        or ranks != sorted(ranks)
    ):
        raise ValueError("Expected unique requests in increasing difficulty")
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=False)
    methods = [None, *strategies]
    report = {
        "requests": [asdict(l) for l in layouts],
        "seed": seed,
        "methods": [type(m).__name__ if m else "event" for m in methods],
        "epoch_budget_per_method": epochs,
        "status": "preflight",
        "completed": [],
        "requested": len(layouts),
        "accepted": 0,
    }
    manifest = folder / "series.json"
    write_json(manifest, report)
    previous = [[] for _ in methods]

    def attempt(request, case):
        for j, method in enumerate(methods):
            destination = folder / case / str(j)
            warm = nearest_seed(request, previous[j]) if case != "source" else None
            result = recover_fixed(
                model,
                reference,
                command,
                profile,
                policy,
                servo,
                request,
                destination,
                support=support,
                palm_paths=palm_paths if method is None else None,
                strategy=method,
                initial_params=warm,
                seed=seed + j,
                epochs=epochs,
            )
            if _eligible(result):
                if case != "source":
                    previous[j].append((request, result["params"]))
                return {
                    "passed": True,
                    "method": j,
                    "result": str((destination / "result.json").relative_to(folder)),
                }
            if result.get("reason") == "Initial penetration over 10 mm":
                break
        return {"passed": False, "attempts": j + 1}

    source = attempt(Layout("source", 0, 0.0, 0.0, 0.0), "source")
    report["source"] = source
    if not source["passed"]:
        report["status"] = "blocked"
        write_json(manifest, report)
        return report
    report["status"] = "running"
    for i, request in enumerate(layouts):
        row = attempt(request, f"layout_{i:04d}")
        report["completed"].append({"request_index": i, **row})
        report["accepted"] += int(row["passed"])
        write_json(manifest, report)
    report["status"] = "complete"
    write_json(manifest, report)
    return report
