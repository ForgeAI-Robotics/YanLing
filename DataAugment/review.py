"""Augment reviewed scene motions without publishing a physically verified dataset."""

import argparse
from pathlib import Path

import numpy as np

from Text2Video.artifacts import containing_run, index_run, sha256, task_run, write_json
from Video2Sim.retargeting.balance import audit
from Video2Sim.review import artifacts, load_reference, velocities

from .approach import fit
from .coverage import coverage, measure, primary_target
from .transforms import parameters
from .verification import verify_review


def generate(source, per_band=4, seed=42):
    source = Path(source).resolve()
    run = containing_run(source)
    if not 1 <= per_band <= 32 or run is None or seed < 0:
        raise ValueError("Expected a run, 1 to 32 samples per band and a nonnegative seed")
    route = source.parent.parent.name
    if source != run / "video-to-sim" / route / "results" / "result.json":
        raise ValueError("Unexpected source location")
    manifest, model, arrays, contacts = load_reference(source)
    ref, times, names = arrays["qpos"], arrays["time_s"], arrays["joint_names"]
    target = primary_target(contacts)
    if not target:
        raise ValueError("Missing interaction target")
    public = run / "data-augment" / route / "results"
    if public.exists() and any(public.iterdir()):
        raise ValueError("Refusing to overwrite an existing augmentation")
    _, work, public = task_run(
        run.parents[2],
        manifest["prompt"],
        "data-augment",
        route,
        name=run.parent.parent.name,
        run_directory=run,
    )
    records = []
    counts = dict.fromkeys(("near", "medium", "far"), 0)
    report = {
        "schema": "yanling.augmentation-review.v1",
        "source": str(source.relative_to(run)),
        "source_sha256": sha256(source),
        "scene": str((source.parent / "scene.xml").relative_to(run)),
        "files": {},
        "seed": seed,
        "requested_per_band": per_band,
        "samples": records,
        "counts": counts,
        "interaction_balance": audit(model, ref, times, contacts),
        "dynamic_execution_verified": False,
        "training_approved": False,
    }
    if not report["interaction_balance"]["passed"]:
        raise ValueError("Source support check failed. Run the reference fitting stage first.")
    for v in parameters(3 * per_band, seed, 5):
        band = v["approach_band"]
        if counts[band] >= per_band:
            continue
        proposal = {key: v[key] for key in ("setup_offset_m", "turn_deg", "width_delta_m")}
        try:
            q, t, events, n, checks = fit(model, ref, times, contacts, proposal)
            full_balance = audit(model, q, t, events)
            if not full_balance["passed"]:
                raise ValueError("Full interaction failed the support screen")
            start = measure(model, q[0], target)
            if not start["head_rgb_hits"]:
                raise ValueError("No initial camera evidence")
        except ValueError as error:
            records.append(
                {"accepted": False, "band": band, "proposal": proposal, "reason": str(error)}
            )
            continue
        counts[band] += 1
        name = f"{band}_{counts[band]:02d}"
        path = public / name
        path.mkdir()
        np.savez_compressed(
            path / "reference.npz",
            qpos=q,
            qvel=velocities(model, q, t),
            time_s=t,
            joint_names=names,
            fps=1 / (t[1] - t[0]),
            prefix_frames=n,
            source_frame=np.r_[np.full(n, -1), np.arange(len(ref))],
        )
        write_json(path / "contacts.json", events)
        report["files"].update(artifacts(public, [path / "reference.npz", path / "contacts.json"]))
        rec = {
            "name": name,
            "band": band,
            "proposal": proposal,
            "relative_start": start,
            "accepted": True,
            "prefix_frames": n,
            "checks": checks,
            "full_balance": full_balance,
            "reference_sha256": sha256(path / "reference.npz"),
        }
        records.append(rec)
        if min(counts.values()) >= per_band:
            break
    report.update(
        status="kinematic_review" if min(counts.values()) >= per_band else "incomplete",
        coverage=coverage(records),
    )
    verify_review(run, public / "result.json", report)
    write_json(public / "result.json", report)
    index_run(work, public, report["status"])
    return public, counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--per-band", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(generate(args.source, args.per_band, args.seed))
