"""Create a paired bank inside a video run. Only verified pairs may be indexed."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path

import numpy as np

from Policy.native.bank import response_frames, verify
from Policy.native.calibration import LAYOUTS, cross_entropy, layout, proposal, refine
from Text2Video.artifacts import containing_run, index_run, sha256, task_run, write_json
from Video2Sim.review import load_reference
from Video2Sim.simulation.boneseed import WEIGHTS_SHA256, Boneseed
from Video2Sim.simulation.g1 import JOINT_NAMES
from Video2Sim.simulation.o6 import PositionControl

from .encode import encode
from .reference import chair_intent, resample, withdraw
from .rollout import UnstableTrial, simulate


def initialize(source, profile, folder):
    global context
    _, m, arrays, _ = load_reference(source)
    cfg = json.loads(Path("config/video2sim.json").read_text())
    servo = cfg["replay"]["actuation"]["o6"]
    policy = Boneseed(cfg["boneseed_bundle"])
    policy.torch.set_num_threads(1)
    ref = resample(m, arrays["time_s"], arrays["qpos"])
    idx = np.r_[[m.joint(j).qposadr[0] for j in JOINT_NAMES], PositionControl(m, servo).addresses]
    if m.nu != 41 or m.opt.timestep != 0.002:
        raise ValueError("Expected a G1/O6 scene with 2ms steps")
    context = (m, ref, chair_intent(m, ref, profile), idx, policy, servo, profile, folder)


class RejectedPair(ValueError):
    """A physical failure that may be retried without changing acceptance criteria."""


def candidates(profile, case):
    """Prefer the calibrated layout, then try nearby fits. Never reuse motor targets."""
    layouts = profile["layouts"]
    nearest = sorted(
        layouts,
        key=lambda key: np.linalg.norm((LAYOUTS[case] - LAYOUTS[int(key)]) / [0.03, 0.03, 8.0]),
    )
    seen = set()
    for key in nearest:
        seed = layouts[key]
        signature = tuple(seed["params"] + seed["retreat"])
        if signature in seen:
            continue
        seen.add(signature)
        yield key, seed
        if len(seen) >= 4:
            break


def chair_score(audit):
    """Use measured contact, docking and stability to rank rejected trials only."""
    chair = audit["chair"]
    return (
        80 * audit["stable"]
        + 150 * audit["goal"]
        + 65 * chair["both_hands"]
        + 40 * chair["docked"]
        + 15 * chair["released"]
        - 120 * chair["position_error"]
        - 1.2 * audit["desk_angle_deg"]
        - 50 * min(audit["tail_speed"], 0.6)
        - 65 * max(0, audit["peak_velocity"] - 8)
        - 6 * max(0, audit["peak_torso"] - 35)
        - 30 * len(audit["veto"])
    )


def attempt(case, seed, export=False):
    """Score both conditions with one proposal. Never write a speculative trace."""
    template, ref, g, idx, policy, servo, profile, folder = context
    m = copy(template)
    off = LAYOUTS[case]
    shift = np.array(profile["shift"])
    base = m.body("desk").pos.copy()
    desk = base + np.r_[shift, 0.0]
    initial = layout("chair", m, ref[0], base, m.body("desk").quat.copy(), shift, off)
    command, slew = proposal("chair", m, g, np.arange(len(g)) / 50.0, idx, seed["params"])
    decision = profile["decision"]
    retreat = withdraw(command, idx, decision, seed["retreat"])
    result = {
        "case": case,
        "params": list(seed["params"]),
        "retreat": seed["retreat"],
        "screen": False,
        "rank": -1000.0,
        "audits": [],
    }
    accepted = []
    targets = []
    for fault in [False, True]:
        if fault:
            m.dof_frictionloss[57:59] = 250
        try:
            audit, trace = simulate(
                m, policy, servo, initial, command, slew, profile, ref, fault, retreat
            )
        except UnstableTrial as exc:
            return dict(result, reason=str(exc))
        q = trace["qpos"]
        blocked = np.linalg.norm(q[decision, 58:60] - q[0, 58:60]) < profile["min_travel"]
        result["audits"].append(audit)
        result["rank"] = (500 if fault else 0) + chair_score(audit)
        if bool(blocked) != fault or not audit["passed"]:
            return dict(result, reason="wrong response" if bool(blocked) != fault else "physics")
        accepted.append((fault, trace, audit))
        targets.append(trace["targets"][:, np.r_[policy.native, np.arange(29, 41)]])
    changed = response_frames("chair", *targets)
    if changed < 5:
        return dict(result, reason="missing motor reaction")
    result.update(screen=True, changed_motor_frames=changed)
    if not export:
        return result
    records = [
        encode("chair", m, policy, trace, desk, off[2], folder, case, fault, audit)
        for fault, trace, audit in accepted
    ]
    result.update(records=records, offset=off.tolist())
    return result


def initial_fit(case):
    """Try known parameter seeds first. An empty layout table starts at zero."""
    profile = context[-2]
    trials = []
    for key, seed in candidates(profile, case):
        row = attempt(case, seed)
        trials.append(dict(row, source=key))
        if row["screen"]:
            break
    if not trials:
        trials.append(attempt(case, {"params": [0.0] * 8, "retreat": [70, 0.25]}))
    return max(trials, key=lambda row: (row["screen"], row["rank"]))


def evaluate(job):
    case, params, retreat, export = job
    return attempt(case, {"params": params, "retreat": retreat}, export)


def tune_withdrawal(row, map_jobs, work):
    """Fit the blocked response separately, with both physical trials still mandatory."""
    i = row["case"]

    def wrap(r):
        return {
            "case": 0,
            "params": r["retreat"],
            "screen": r["screen"],
            "rank": r["rank"],
            "pair": r,
        }

    def batch(jobs):
        inputs = [(i, row["params"], list(x), export) for _, _, x, export in jobs]
        return [wrap(r) for r in map_jobs(evaluate, inputs)]

    def record(epoch, rows):
        write_json(work / f"withdraw_{i:02}_{epoch:02}.json", rows[0]["pair"])

    duration = row["retreat"][0]
    scale = [min(12.0, duration / 4), 0.07]
    result = cross_entropy([i], [wrap(row)], scale, batch, seed=462 + i, record=record)
    return result[0]["pair"]


def recover(map_jobs, work):
    """Run the frozen-controller calibration, then independently regenerate each pair."""
    initial = list(map_jobs(initial_fit, range(len(LAYOUTS))))
    write_json(work / "initial.json", initial)

    def batch(jobs):
        inputs = [(i, x, initial[i]["retreat"], export) for i, _, x, export in jobs]
        return list(map_jobs(evaluate, inputs))

    def record(epoch, rows):
        write_json(work / f"cem_{epoch:02}.json", rows)
        print("CEM", epoch, sum(r["screen"] for r in rows), "pairs passed", flush=True)

    final = refine("chair", initial, batch, record=record)
    # Preserve a successful push if only the obstructed withdrawal failed.
    for i, row in enumerate(final):
        if not row["screen"] and row["audits"] and row["audits"][0]["passed"]:
            final[i] = tune_withdrawal(row, map_jobs, work)
    write_json(work / "final.json", final)
    rejected = [r["case"] for r in final if not r["screen"]]
    if rejected:
        raise RejectedPair(f"Independent paired replay failed for layouts {rejected}")
    return final


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--profile", type=Path, default=Path("config/chair-calibration.json"))
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    source = a.source.resolve()
    manifest = json.loads(source.read_text())
    digest = sha256(a.video)
    if digest != (
        manifest["source"].get("pose_video_sha256") or manifest["source"]["source_sha256"]
    ):
        raise ValueError("Video and reference do not match")
    profile = json.loads(a.profile.read_text())
    if not 1 <= a.workers <= 32:
        p.error("Use 1 to 32 workers")
    if profile["task"] != "chair":
        raise ValueError("No calibrated adapter for this profile")
    run = containing_run(source)
    if run is None:
        raise ValueError("An active YanLing run is required")
    if manifest["schema"] == "yanling.reference-review.v1":
        from DataAugment.verification import verify_review

        review = run / "data-augment" / source.parents[1].name / "results/result.json"
        data = json.loads(review.read_text())
        if data["status"] != "kinematic_review" or data["source_sha256"] != sha256(source):
            raise ValueError("Approach review did not clear the reference")
        verify_review(run, review, data)
    _, work, public = task_run(
        run.parents[2],
        manifest["prompt"],
        "policy",
        "motor-chair",
        run.parent.parent.name,
        run_directory=run,
    )
    print(work, flush=True)
    folder = work / "staging"
    report = {
        "status": "failed",
        "work": str(work.relative_to(public.parent)),
        "video_sha256": digest,
        "reference_sha256": sha256(source),
        "profile_sha256": sha256(a.profile),
        "hardware_approved": False,
    }
    try:
        with ProcessPoolExecutor(
            max_workers=a.workers,
            mp_context=mp.get_context("spawn"),
            initializer=initialize,
            initargs=(source, profile, folder),
        ) as pool:
            cases = recover(pool.map, work)
        write_json(
            folder / "index.json",
            {"task": "chair", "weights": WEIGHTS_SHA256, "grasp_rule": False, "cases": cases},
        )
        _, records, _, bank_hash = verify(work, "chair")
        report.update(
            status="motor_bank_verified",
            bank_sha256=bank_hash,
            episodes=len(records),
            transitions=sum(len(r["native_action"]) for r in records),
        )
    finally:
        write_json(public / "result.json", report)
        index_run(work, public, report["status"])
    return work


if __name__ == "__main__":
    main()
