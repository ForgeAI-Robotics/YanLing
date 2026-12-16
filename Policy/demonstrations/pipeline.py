"""Create a paired bank inside a video run. Only verified pairs may be indexed."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path

import numpy as np

from Policy.native.bank import response_frames, verify
from Policy.native.calibration import LAYOUTS, layout, proposal
from Text2Video.artifacts import containing_run, index_run, sha256, task_run, write_json
from Video2Sim.review import load_reference
from Video2Sim.simulation.boneseed import WEIGHTS_SHA256, Boneseed
from Video2Sim.simulation.g1 import JOINT_NAMES
from Video2Sim.simulation.o6 import PositionControl

from .encode import encode
from .reference import chair_intent, resample, withdraw
from .rollout import simulate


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


def generate(case):
    profile, folder = context[-2:]
    attempts = []
    for key, seed in candidates(profile, case):
        try:
            row = attempt(case, seed)
        except RejectedPair as exc:
            attempts.append({"seed": key, "reason": str(exc)})
            continue
        if attempts:
            write_json(
                folder.parent / f"retry_{case:02}.json", {"failed": attempts, "selected": key}
            )
        return row
    write_json(folder.parent / f"retry_{case:02}.json", {"failed": attempts})
    raise RejectedPair(f"Layout {case} did not yield an admissible pair")


def attempt(case, seed):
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
    accepted = []
    targets = []
    for fault in [False, True]:
        if fault:
            m.dof_frictionloss[57:59] = 250
        audit, trace = simulate(
            m, policy, servo, initial, command, slew, profile, ref, fault, retreat
        )
        q = trace["qpos"]
        blocked = np.linalg.norm(q[decision, 58:60] - q[0, 58:60]) < profile["min_travel"]
        if bool(blocked) != fault or not audit["passed"]:
            raise RejectedPair(f"Case {case} blocked={blocked} fault={fault} failed {audit}")
        accepted.append((fault, trace, audit))
        targets.append(trace["targets"][:, np.r_[policy.native, np.arange(29, 41)]])
    changed = response_frames("chair", *targets)
    if changed < 5:
        raise RejectedPair("No observed motor reaction")
    records = [
        encode("chair", m, policy, trace, desk, off[2], folder, case, fault, audit)
        for fault, trace, audit in accepted
    ]
    print("verified", case, changed, flush=True)
    return {
        "case": case,
        "offset": off.tolist(),
        "records": records,
        "changed_motor_frames": changed,
    }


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
            cases = list(pool.map(generate, range(len(LAYOUTS))))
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
