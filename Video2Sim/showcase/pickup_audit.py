"""Independent contact timing, loaded fingers, support and visual surface checks."""

import mujoco as mj
import numpy as np

from .pickup import HEIGHT, LEAD, X, model, run, support
from .standing import payload


def measure(name, initial, ctrl, q):
    m = model(name)
    d = mj.MjData(m)
    d.qpos[:] = initial
    obj = m.geom("payload0").id
    legs = [m.geom(f"stand{i}").id for i in range(5)]
    force = np.zeros(6)
    forces = np.zeros((len(ctrl), 2, 6))
    table = np.zeros(len(ctrl))
    stray = 0.0
    kind = {}
    for i, body in enumerate(m.geom_bodyid):
        link = m.body(body).name
        if link.startswith(("left_o6", "right_o6")):
            for k, key in enumerate(["hand_base", "thumb", "index", "middle", "ring", "pinky"]):
                if key in link:
                    kind[i] = (int(link.startswith("right")), k)
    error = 0.0
    sample = {round(j / 0.06): j for j in range(len(q))}
    margin = 1.0
    for t, u in enumerate(ctrl):
        d.ctrl[:] = u
        mj.mj_step(m, d)
        if t in sample:
            error = max(error, float(abs(d.qpos - q[sample[t]]).max()))
        for j in np.flatnonzero((d.contact.geom >= obj).any(1)):
            i = min(d.contact.geom[j])
            mj.mj_contactForce(m, d, j, force)
            load = max(0, force[0])
            if i in legs:
                table[t] += load
            elif i in kind:
                side, k = kind[i]
                forces[t, side, k] += load
            else:
                stray = max(stray, load)
        for j in np.flatnonzero((d.contact.geom <= legs[-1]).any(1)):
            a, b = sorted(d.contact.geom[j])
            if a in legs and b < obj:
                mj.mj_contactForce(m, d, j, force)
                stray = max(stray, force[0])
        if t == round(LEAD / 0.06):
            for i in kind:
                for k in range(obj, m.ngeom):
                    margin = min(margin, mj.mj_geomDistance(m, d, i, k, 1.0, None))
    fingers = forces[:, :, 2:]
    digit = fingers.sum(axis=2)
    both = (forces.sum(2) > 0.1).all(1)
    take = np.flatnonzero(both)
    airborne = np.flatnonzero(q[:, -5] > HEIGHT[name] + 0.035)
    if not len(airborne) or not len(take):
        raise ValueError(name)
    a, b = airborne[[0, -1]]
    lift = slice(round(a / 0.06), round(b / 0.06) + 1)
    onset = round(LEAD / 0.06)
    angles = q[:, [32, 34, 36, 38, 50, 52, 54, 56]].reshape(-1, 2, 4)
    change = np.median(angles[airborne], axis=0) - angles[LEAD]
    mid = round(airborne[len(airborne) // 2] / 0.06)
    depart = np.flatnonzero(table[:mid] > 0.15)[-1]
    land = mid + np.flatnonzero(table[mid:] > 0.15)[0]
    hand_closed = np.flatnonzero((digit > 0.05).all(1))
    entire = slice(depart + 1, land)
    return (
        {
            "peak_four_finger_sum_N": float(digit.max()),
            "mass_kg": float(m.body_mass[-1]),
            "full_flight_finger_fraction": float((digit[entire] > 0.05).all(1).mean()),
            "departure_s": (float(depart) - onset) / 500,
            "landing_s": (float(land) - onset) / 500,
            "fingers_loaded_s": (float(hand_closed[0]) - onset) / 500,
            "last_finger_load_s": (float(hand_closed[-1]) - onset) / 500,
            "airborne_seconds": float(land - depart) / 500.0,
            "error": error,
            "initial_clearance_m": float(margin),
            "grasp_time": (float(take[0]) - onset) / 500,
            "off_time": (float(a) - LEAD) / 30,
            "down_time": (float(b) - LEAD) / 30,
            "open_time": (float(take[-1]) - onset) / 500,
            "start_table_N": float(table[onset : onset + 90].mean()),
            "end_table_N": float(table[-150:].mean()),
            "air_table_N": float(table[lift].max()),
            "loaded_fraction": float(both[lift].mean()),
            "digit_fraction": float((digit[lift] > 0.05).all(1).mean()),
            "two_finger_fraction": float(((fingers[lift] > 0.025).sum(2) >= 2).all(1).mean()),
            "finger_force_N": np.round(fingers[lift].mean(0), 3).tolist(),
            "other_force_N": float(stray),
            "final_hand_N": float(forces[-90:].max()),
            "closure_deg": np.round(np.rad2deg(change), 2).tolist(),
            "min_curl_deg": float(np.rad2deg(change.mean(1).min())),
            "final_curl_deg": float(np.rad2deg(angles[-1].max())),
            "peak_angular_change": float(abs(np.diff(q[LEAD:, 7:58], axis=0)).max()),
            "final_displacement_m": float(np.linalg.norm(q[-1, -7:-4] - [X, 0, HEIGHT[name]])),
        },
        forces,
        table,
    )


def inspect(job):
    s, q, _h, ctrl, ref, _load = run(job)
    v, _, _ = measure(job[0], ref[0], ctrl, q)
    return {**s, **v}


def surfaces(name, q):
    m = model(name)
    d = mj.MjData(m)
    visuals = []
    for i in np.flatnonzero((m.geom_group == 1) & (m.geom_rgba[:, 3] > 0)):
        k = m.geom_dataid[i]
        if k < 0:
            continue
        start = m.mesh_vertadr[k]
        v = m.mesh_vert[start : start + m.mesh_vertnum[k]]
        center = (v.min(0) + v.max(0)) / 2
        radius = np.linalg.norm(v - center, axis=1).max()
        visuals.append((i, v, center, radius))
    result = {}
    for category, boxes in [("payload", list(payload(name))), ("stand", list(support(name)))]:
        worst = 0.0
        link = None
        at = None
        for t, row in enumerate(q):
            d.qpos[:] = row
            mj.mj_fwdPosition(m, d)
            body = m.nbody - 1 if category == "payload" else 0
            rot = d.xmat[body].reshape(3, 3)
            x = (d.geom_xpos - d.xpos[body]) @ rot
            matrices = d.geom_xmat.reshape(-1, 3, 3).transpose(0, 2, 1) @ rot
            for size, pos, _ in boxes:
                offset = x - pos
                for i, v, c, radius in visuals:
                    if (abs(c @ matrices[i] + offset[i]) > np.array(size) + radius).any():
                        continue
                    depth = float(
                        np.max(np.min(np.array(size) - abs(v @ matrices[i] + offset[i]), axis=1))
                    )
                    if depth > worst:
                        worst = depth
                        link = m.body(m.geom_bodyid[i]).name
                        at = t
        result[category] = [round(worst * 1000, 4), link, at]
    return result


def qualified(r):
    return (
        r["peak_four_finger_sum_N"] < 42
        and r["full_flight_finger_fraction"] > 0.99
        and r["error"] < 1e-6
        and r["initial_clearance_m"] > 0.09
        and r["start_table_N"] > 1
        and r["end_table_N"] > 1
        and r["air_table_N"] < 0.01
        and 0 < r["fingers_loaded_s"] < r["departure_s"] < r["landing_s"] < r["last_finger_load_s"]
        and r["loaded_fraction"] > 0.995
        and r["digit_fraction"] > 0.995
        and r["two_finger_fraction"] > 0.9
        and r["min_curl_deg"] > 32
        and r["final_curl_deg"] < 9
        and r["final_hand_N"] < 0.02
        and r["other_force_N"] < 0.02
        and r["lift"] > 0.17
        and r["drift"] < 0.065
        and r["tilt"] < 6
        and r["min_z"] > 0.75
        and r["depth"] < 2.0
        and r["surfaces"]["payload"][0] < 1
        and r["surfaces"]["stand"][0] < 1
    )


def save(job):
    import json
    import os
    from pathlib import Path

    from .physical import bake

    name = job[0]
    root = Path(os.environ["T"])
    work = root / "calibrated"
    work.mkdir(exist_ok=True, parents=True)
    s, q, h, ctrl, ref, load = run(job)
    record, forces, table = measure(name, ref[0], ctrl, q)
    s.update(record)
    s["surfaces"] = surfaces(name, q)
    s["passed"] = qualified(s)
    print(
        name,
        s["passed"],
        [
            round(s[k], 3)
            for k in [
                "grasp_time",
                "fingers_loaded_s",
                "departure_s",
                "landing_s",
                "last_finger_load_s",
                "open_time",
                "min_curl_deg",
                "tilt",
                "drift",
            ]
        ],
        flush=True,
    )
    (work / f"{name}.json").write_text(json.dumps(s, indent=2))
    if not s["passed"]:
        raise ValueError(f"{name} failed contact timing or stability checks")
    np.savez_compressed(
        work / f"{name}.npz",
        initial=ref[0],
        qpos=q,
        ctrl=ctrl,
        metrics=h,
        reference=ref,
        closure=load,
        normal_forces=forces,
        table_normal_N=table,
    )
    os.environ["W"] = str(root)
    bake(name, model(name), q)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    from .pickup import PARAMETERS

    with ProcessPoolExecutor(len(PARAMETERS)) as pool:
        list(pool.map(save, ([n, *v] for n, v in PARAMETERS.items())))
