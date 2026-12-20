"""Calibrate one free-base motor demonstration without publishing a training bank."""

from copy import copy
from pathlib import Path

import numpy as np

from Policy.native.calibration import cross_entropy, layout, proposal
from Text2Video.artifacts import sha256, write_json
from Video2Sim.simulation.boneseed import WEIGHTS_SHA256, Boneseed
from Video2Sim.simulation.g1 import JOINT_NAMES
from Video2Sim.simulation.o6 import PositionControl

from .carry import adjust, phase_events
from .reference import resample
from .rollout import UnstableTrial, simulate


def score(task, audit):
    """Rank near misses. Hard task and quality checks always take precedence."""
    value = (
        80 * audit["stable"]
        + 150 * audit["goal"]
        - 50 * min(audit["tail_speed"], 0.6)
        - 65 * max(0, audit["peak_velocity"] - 8)
        - 6 * max(0, audit["peak_torso"] - 35)
        - 30 * len(audit["veto"])
    )
    if task == "pedal":
        r = audit["release"]
        return (
            value
            + 10 * min(15, r["press_steps"])
            + 75 * r["inside"]
            - 200 * (r["palm_radius_m"] if r["event"] is not None else 0.5)
        )
    if task == "jug":
        g = audit["grasp"]
        return value + 3 * g["opposed_last20"] + 100 * min(0.35, g["lift_min_last15"])
    c = audit["carry"]
    coverage = min(r["loaded_contact_fraction"] for r in c["contact_points"])
    return (
        value
        + 100 * coverage
        + 80 * c["lift_fraction"]
        - 120 * c["goal_error_m"]
        - 10 * audit["legs"]["executed_highpass_rms_deg"]
    )


def recover_one(
    task,
    model,
    arrays,
    events,
    policy,
    servo,
    output,
    *,
    command=None,
    shift=(0.0, 0.0),
    epochs=5,
    seed=462,
):
    """Run CEM on a private scene copy. Only the repeated winner can write targets."""
    if task not in {"carry", "pedal", "jug"}:
        raise ValueError("Expected carry, pedal or jug")
    if not isinstance(policy, Boneseed):
        raise TypeError("Use a verified BONES-SEED tracker for motor recovery")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    times = np.asarray(arrays["time_s"], float)
    q = np.asarray(arrays["qpos"], float)
    if (
        times.ndim != 1
        or len(times) < 3
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
        or q.shape != (len(times), model.nq)
        or not np.isfinite(q).all()
        or np.shape(shift) != (2,)
        or not np.isfinite(shift).all()
    ):
        raise ValueError("Invalid contact reference or scene shift")
    ref = resample(model, times - times[0], q)
    base = ref if command is None else np.asarray(command, float)
    if (
        base.ndim != 2
        or base.shape[1] != model.nq
        or len(base) < max(16, len(ref))
        or not np.isfinite(base).all()
    ):
        raise ValueError("Invalid 50 Hz command seed")
    profile = {"task": task}
    if task == "carry":
        profile["events"] = phase_events(events, times, len(ref))
    idx = np.r_[
        [model.joint(j).qposadr[0] for j in JOINT_NAMES], PositionControl(model, servo).addresses
    ]
    clock = np.arange(len(base)) / 50.0
    scale = [
        0.025,
        0.018,
        0.035,
        0.025,
        0.035,
        0.025,
        2.0 if task == "pedal" else 0.07,
        0.014,
        0.015,
        0.015,
    ]

    def evaluate(x, export):
        m = copy(model)
        xy = np.asarray(shift) + x[8:]
        if task == "carry":
            initial = ref[0].copy()
            initial[58:60] += xy
            cmd, slew = adjust(m, base, profile["events"], x[:8])
        else:
            fixed = m.body("bin") if task == "pedal" else None
            initial = layout(
                task,
                m,
                ref[0],
                fixed.pos.copy() if fixed else None,
                fixed.quat.copy() if fixed else None,
                xy,
                np.zeros(3),
            )
            cmd, slew = proposal(task, m, base, clock, idx, x[:8])
        row = {"case": 0, "params": list(x), "shift_m": xy.tolist(), "slew_rad": slew}
        try:
            audit, trace = simulate(m, policy, servo, initial, cmd, slew, profile, ref, False)
        except UnstableTrial as exc:
            return dict(row, rank=-1.0e6, screen=False, reason=str(exc))
        row.update(audit=audit, rank=score(task, audit), screen=audit["passed"])
        if export and row["screen"]:
            path = out / "motors.npz"
            np.savez_compressed(path, **trace, step_s=0.02)
            row.update(motor_path=path.name, motor_sha256=sha256(path))
        return row

    def batch(jobs):
        return [evaluate(x, export) for _, _, x, export in jobs]

    def record(epoch, rows):
        write_json(out / f"cem_{epoch:02}.json", rows[0])

    initial = evaluate(np.zeros(len(scale)), False)
    write_json(out / "initial.json", initial)
    final = cross_entropy([task], [initial], scale, batch, epochs=epochs, seed=seed, record=record)[
        0
    ]
    final.update(
        task=task,
        weights=WEIGHTS_SHA256,
        seed=seed,
        epoch_budget=epochs,
        epochs_run=len(list(out.glob("cem_*.json"))),
        retention={"pedal": "pregrasped_paper", "jug": "opposed_digits", "carry": None}[task],
        hardware_approved=False,
        training_approved=False,
    )
    write_json(out / "result.json", final)
    return final
