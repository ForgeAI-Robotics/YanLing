"""Event-conditioned motor recovery in a fixed-layout G1/O6 scene."""

from copy import copy
from pathlib import Path

import mujoco as mj
import numpy as np

from DataAugment.fixed_layout import Layout
from Policy.native.calibration import cross_entropy
from Text2Video.artifacts import sha256, write_json
from Video2Sim.simulation.boneseed import WEIGHTS_SHA256, Boneseed, boneseed_motors
from Video2Sim.simulation.g1 import JOINT_NAMES
from Video2Sim.simulation.o6 import PositionControl

from .event_fit import SCALE, chair_score, event_command
from .palm import PalmResidual
from .rollout import UnstableTrial, screen_event, simulate
from .single import score
from .strategies import Backrest, Pickup


def prepare_layout(model, reference, command, layout, profile, *, support="desk"):
    """Freeze one free object, its destination and the complete robot start before fitting."""
    if not isinstance(layout, Layout) or model.nq != 65:
        raise ValueError("Expected a rigid-object G1/O6 layout")
    if profile["task"] not in ("pivot", "chair", "carry"):
        raise ValueError("Expected a rigid-object task")
    if np.shape(command) != np.shape(reference) or not np.allclose(
        command[0], reference[0], atol=1e-10, rtol=0
    ):
        raise ValueError("Command and reference must share start and clock")
    if not np.array_equal(command[:, 58:], reference[:, 58:]):
        raise ValueError("Command changed object intent")
    events = profile["events"]
    if not events or any(
        e["effector"] not in ("left_hand", "right_hand") or "point_local_m" not in e for e in events
    ):
        raise ValueError("A hand event needs a local anchor")
    effectors = {e["effector"] for e in events}
    if (profile["task"] == "pivot" and effectors != {"right_hand"}) or (
        profile["task"] == "chair" and len(effectors) != 2
    ):
        raise ValueError("Incorrect hand set for the chair task")
    for event in events:
        anchor = np.asarray(event["point_local_m"], float)
        stop = event.get("opening_frame", event["end_frame"])
        if (
            anchor.shape != (3,)
            or not np.isfinite(anchor).all()
            or not 0 < event["start_frame"] < stop <= event["end_frame"] < len(reference) - 1
        ):
            raise ValueError("Invalid hand anchor or event clock")
        body = model.body(event["target_body"])
        j = body.jntadr[0]
        if j < 0 or model.jnt_type[j] != mj.mjtJoint.mjJNT_FREE or model.jnt_qposadr[j] != 58:
            raise ValueError("Contact target must be the free task object")
    first = min(e["start_frame"] for e in events)
    ref = layout.reference(reference, first)
    cmd = layout.reference(command, first)
    cmd[0] = ref[0]
    m = copy(model)
    m.vis.global_.bvactive = 0
    if support is not None:
        fixed = m.body(support)
        if fixed.parentid[0] != 0 or fixed.jntnum[0] or fixed.mocapid[0] != -1:
            raise ValueError("Expected a static support in world coordinates")
        fixed.pos[:] = layout.points(fixed.pos, reference[0, 58:61])
        fixed.quat[:] = layout.frames(fixed.quat)
    data = mj.MjData(m)
    mj.mj_setConst(m, data)
    data.qpos[:] = ref[0]
    mj.mj_forward(m, data)
    if data.contact.dist.min(initial=0) < -0.01:
        raise UnstableTrial("Initial penetration over 10 mm")
    return m, ref, cmd


def search_scale(task, palm_paths):
    multiplier = {"chair": 1.0, "pivot": 0.84, "carry": 0.47}[task]
    return multiplier * np.array(
        [*SCALE, 0.027, 0.027] + ([0.004, 0.007, 0.004] if palm_paths else [])
    )


def event_proposal(model, policy, command, events, params, layout, pivot, *, palm_paths=None):
    """Return a new controller and command. The scene is immutable during search."""
    params = np.asarray(params, float)
    if params.shape != (12 + 3 * bool(palm_paths),) or not np.isfinite(params).all():
        raise ValueError("Invalid fixed-layout adjustment")
    cmd = event_command(model, command, events, params[:10])
    first = min(e["start_frame"] for e in events)
    w = np.minimum(np.arange(len(cmd)) / first, 1.0)
    cmd[:, :2] += (w * w * (3 - 2 * w))[:, None] * params[10:12]
    if palm_paths:
        paths = {}
        for side, (points, frame, weight) in palm_paths.items():
            axes = layout.rotation().as_matrix() @ frame
            target = layout.points(points, pivot)
            target += params[12] * axes[:, 0] + params[13] * axes[:, 2]
            target[:, 2] += params[14]
            paths[side] = (target, axes, weight)
        policy = PalmResidual(policy, model, paths)
    return policy, cmd


def recover_fixed(
    model,
    reference,
    command,
    profile,
    policy,
    servo,
    layout,
    output,
    *,
    support="desk",
    palm_paths=None,
    initial_params=None,
    strategy=None,
    seed=607,
    epochs=5,
):
    """Run the identical scene at every CEM step and export only a re-verified winner."""
    if not isinstance(policy, Boneseed):
        raise TypeError("Expected a verified frozen BONES-SEED policy")
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=False)
    task = profile["task"]
    if strategy is None:
        scale = search_scale(task, palm_paths)
        center = np.zeros(len(scale))
    else:
        if not isinstance(strategy, (Backrest, Pickup)) or palm_paths is not None:
            raise ValueError("Supply one contact strategy")
        center, scale = strategy.distribution()
    result = {
        "task": task,
        "layout": vars(layout),
        "weights": WEIGHTS_SHA256,
        "seed": seed,
        "strategy": type(strategy).__name__ if strategy else "event",
        "search_scale": scale.tolist(),
        "candidate_count": 0,
        "motor_profile": "boneseed"
        if np.array_equal(policy.kp, boneseed_motors()[0])
        else "custom",
        "torque_fraction": profile.get("torque_fraction"),
        "events": profile["events"],
        "epoch_budget": epochs,
        "hardware_approved": False,
        "training_approved": False,
    }
    try:
        m, ref, base = prepare_layout(model, reference, command, layout, profile, support=support)
    except UnstableTrial as exc:
        result.update(passed=False, reason=str(exc))
        write_json(folder / "result.json", result)
        return result

    def evaluate(x, export):
        x = np.asarray(x, float)
        if x.shape != scale.shape or not np.isfinite(x).all():
            raise ValueError("Expected finite parameters matching the strategy")
        result["candidate_count"] += 1
        row = {"case": 0, "params": x.tolist(), "export": export}
        try:
            if strategy is None:
                tracker, proposal = event_proposal(
                    m,
                    policy,
                    base,
                    profile["events"],
                    x,
                    layout,
                    reference[0, 58:61],
                    palm_paths=palm_paths,
                )
            else:
                motion = base
                if isinstance(strategy, Backrest) and strategy.fit_approach:
                    first = min(e["start_frame"] for e in profile["events"])
                    motion = layout.reference(command, round(first * np.clip(x[14], 0.4, 1.05)))
                motion[0] = ref[0]
                tracker, proposal = strategy.propose(
                    m, policy, motion, profile, layout, reference[0, 58:61], x
                )
            if not np.array_equal(proposal[:, 58:], ref[:, 58:]) or not np.array_equal(
                proposal[0], ref[0]
            ):
                raise ValueError("Correction changed the start state or object intent")
            if export:
                audit, trace = simulate(
                    m, tracker, servo, ref[0], proposal, 0.18, profile, ref, False
                )
                poses = trace["qpos"]
                valid = audit["passed"]
            else:
                audit, poses = screen_event(m, tracker, servo, proposal, 0.18, profile, ref)
                valid = audit["screen"]
        except UnstableTrial as exc:
            return dict(row, screen=False, rank=-1.0e6, reason=str(exc))
        rank = score(task, audit) if task == "carry" else chair_score(audit, poses, ref)
        if task == "pivot":
            rank -= 900 * audit["pivot"]["position_error"]
        if isinstance(strategy, Backrest):
            rank = strategy.rank(audit, rank, ref)
        row.update(rank=float(rank), audit=audit, screen=bool(valid))
        if export and valid:
            hand = PositionControl(m, servo)
            path = folder / "motors.npz"
            np.savez_compressed(
                path, **trace, step_s=0.02, motors=(*JOINT_NAMES, *hand.names), reference=ref
            )
            row.update(motor_path=path.name, motor_sha256=sha256(path))
        return row

    first = evaluate(center, False)
    write_json(folder / "initial.json", first)
    if not first["screen"] and initial_params is not None:
        warm = evaluate(initial_params, False)
        write_json(folder / "neighbor.json", warm)
        if warm["screen"] or warm["rank"] > first["rank"]:
            first = warm
    iteration = 0

    def batch(jobs):
        nonlocal iteration
        rows = [evaluate(x, export) for _, _, x, export in jobs]
        write_json(folder / f"evaluations_{iteration:02}.json", rows)
        iteration += 1
        return rows

    winner = cross_entropy([layout], [first], scale, batch, seed=seed, epochs=epochs)[0]
    result.update(winner, passed=bool(winner["screen"]))
    write_json(folder / "result.json", result)
    return result
