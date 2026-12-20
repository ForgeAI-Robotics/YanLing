"""Static layout and pre-rollout reference adjustments for the three G1 scenes."""

import numpy as np
from scipy.spatial.transform import Rotation


def layout(task, m, initial, base, quat, shift, off):
    """Apply a rigid layout change from the original scene before resetting the robot."""
    import mujoco as mj

    if task not in {"pedal", "chair", "jug"}:
        raise ValueError(task)
    fixed = None if task == "jug" else m.body("bin" if task == "pedal" else "desk")
    yaw = off[2]
    rot = Rotation.from_euler("z", yaw, degrees=True)

    def turn(q):
        return (
            q.copy()
            if yaw == 0
            else np.roll((rot * Rotation.from_quat(np.roll(q, -1))).as_quat(), 1)
        )

    q = initial.copy()
    if task != "pedal":
        q[58:60] += shift + off[:2]
        q[61:65] = turn(q[61:65])
    if fixed is not None:
        p = base.copy()
        if task == "chair":
            v = p - initial[58:61]
            p += rot.apply(v) - v
        fixed.pos[:2] = p[:2] + shift + off[:2]
        fixed.quat[:] = turn(quat)
        mj.mj_setConst(m, mj.MjData(m))
    return q


def proposal(task, m, g0, clock, idx, x):
    """Adjust targets, never the measured state. Timings assume the calibrated clips."""
    if len(x) != 8 or not np.isfinite(x).all() or len(clock) != len(g0) or len(idx) != 41:
        raise ValueError("Invalid calibration proposal")
    limit = float(np.clip((0.16 if task == "chair" else 0.245) + x[7], 0.09, 0.245))
    g = g0.copy()
    w = np.interp(
        clock,
        {
            "chair": [0.5, 2.1, 9.1, 10.3],
            "jug": [1.25, 3.55, 4.65, 6.1],
            "pedal": [0.51, 0.96, 1.37, 1.82],
        }[task],
        [0, 1, 1, 0],
    )

    def add(j, v, mask):
        a = m.joint(j + "_joint")
        k = a.qposadr[0]
        if v:
            g[:, k] = np.clip(g[:, k] + v * mask, *a.range)

    if task == "pedal":
        for name, v in zip(["hip_pitch", "hip_roll", "knee", "ankle_pitch"], x[:4]):
            add("right_" + name, v, w)
        w = np.interp(clock, [1.55, 2.3, 3, 3.65], [0, 1, 1, 0])
        add("right_shoulder_pitch", x[4], w)
        add("right_shoulder_roll", x[5], w)
        g[:, idx[-6:]] = g0[
            np.clip(np.arange(len(g)) - round(x[6]), 0, len(g) - 1)[:, None], idx[-6:]
        ]
    else:
        for side in ["right"] if task == "jug" else ["right", "left"]:
            for name, v in zip(["shoulder_pitch", "shoulder_roll", "elbow", "wrist_pitch"], x[:4]):
                add(side + "_" + name, v, w)
        add("waist_pitch", x[4], w)
        add("waist_roll", x[5], w)
        add("right_wrist_roll", x[6], w)
    return g, limit


LAYOUTS = np.array(
    [[0, 0, 0]]
    + [[s * d, 0, 0] for d in (0.01, 0.03) for s in (-1, 1)]
    + [[0, s * d, 0] for d in (0.01, 0.03) for s in (-1, 1)]
    + [[0, 0, a] for a in (-3, 3, -8, 8)]
)


def refine(task, initial, evaluate_batch, *, seed=462, epochs=5, record=None):
    """Search bounded corrections per failed layout. Re-run the winners for export."""
    cases = LAYOUTS.copy()
    best = list(initial)
    if task not in {"chair", "pedal", "jug"} or [r["case"] for r in best] != list(
        range(len(cases))
    ):
        raise ValueError("Expected ordered 13-layout calibration panel")
    std = np.array(
        [
            0.025,
            0.018,
            0.035,
            0.025,
            0.035,
            0.025,
            2 if task == "pedal" else 0.07,
            0.014,
        ]
    )
    return cross_entropy(cases, best, std, evaluate_batch, seed=seed, epochs=epochs, record=record)


def cross_entropy(cases, initial, scale, evaluate_batch, *, seed=462, epochs=5, record=None):
    """Fit corrections about the best measured seed. Only the final call may export."""
    best = list(initial)
    std = np.asarray(scale, float)
    centers = np.asarray([row["params"] for row in best], float)
    if (
        not best
        or [r["case"] for r in best] != list(range(len(cases)))
        or std.ndim != 1
        or not std.size
        or np.any(std <= 0)
        or centers.shape != (len(cases), len(std))
        or not np.isfinite(std).all()
        or not np.isfinite(centers).all()
        or epochs < 0
    ):
        raise ValueError("Invalid CEM panel, scale or initial parameters")
    rng = np.random.default_rng(seed)
    mus = centers.copy()
    sds = np.tile(std, (len(cases), 1))

    def evaluate(jobs):
        rows = list(evaluate_batch(jobs))
        if len(rows) != len(jobs) or any(
            row["case"] != job[0]
            or not np.array_equal(row["params"], job[2])
            or not np.isfinite(row["rank"])
            for job, row in zip(jobs, rows, strict=True)
        ):
            raise ValueError("Missing, reordered or invalid CEM evaluation")
        return rows

    for epoch in range(epochs):
        jobs = []
        for i, r in enumerate(best):
            if r["screen"]:
                continue
            pop = rng.normal(mus[i], sds[i], (12, len(std)))
            pop = np.clip(pop, centers[i] - 3 * std, centers[i] + 3 * std)
            jobs.extend((i, cases[i], x, False) for x in pop)
        if not jobs:
            break
        rows = evaluate(jobs)
        for i, r in enumerate(best):
            if r["screen"]:
                continue
            elite = sorted(
                [r] + [e for e in rows if e["case"] == i],
                key=lambda e: (e["screen"], e["rank"]),
                reverse=True,
            )[:4]
            best[i] = elite[0]
            params = np.asarray([e["params"] for e in elite])
            mus[i] = params.mean(0)
            sds[i] = 0.8 * params.std(0) + 0.2 * std
        if record is not None:
            record(epoch, best)
    return evaluate([(i, cases[i], r["params"], True) for i, r in enumerate(best)])
