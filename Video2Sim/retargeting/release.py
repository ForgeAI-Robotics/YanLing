"""Keep observed release timing and solve arm clearance near the receiving opening."""

import mujoco
import numpy as np

from ..simulation.goals import box_container
from .contacts import EFFECTORS


def bind_visible(model, times, events, process):
    unbound = []
    for release in (process or {}).get("releases", []):
        key = release["grasp_event"]
        event = next((item for item in events if item["event_id"] == key), None)
        region = box_container(model, "object_" + release["destination"])
        end = int(np.searchsorted(times, release["time_s"]))
        if event is None or region is None or not event["start_frame"] + 1 < end < len(times):
            unbound.append(key)
            continue
        event["end_frame"] = end
        event["opening_frame"] = max(
            event["start_frame"] + 1, int(np.searchsorted(times, release["time_s"] - 0.12))
        )
        event["goal_region"] = region
    return unbound


def waypoints(model, qpos, times, events, *, clearance=0.07, recovery=0.0):
    """Aim above the opening, then withdraw horizontally before lowering the arm."""
    data = mujoco.MjData(model)
    data.qpos[:] = qpos[0]
    mujoco.mj_kinematics(model, data)
    pelvis = model.body("pelvis").id
    result = []
    for event in events:
        region = event.get("goal_region")
        frame = event["end_frame"]
        if not region or not 0 <= frame < len(times):
            continue
        hand = model.body(EFFECTORS[event["effector"]][0]).id
        data.qpos[:] = qpos[0]
        mujoco.mj_kinematics(model, data)
        rest = data.xmat[pelvis].reshape(3, 3).T @ (data.xpos[hand] - data.xpos[pelvis])
        rest[2] -= recovery
        data.qpos[:] = qpos[frame]
        mujoco.mj_kinematics(model, data)
        lo, hi = np.asarray(region["lower_m"]), np.asarray(region["upper_m"])
        local = (lo + hi) * 0.5
        local[2] = hi[2] + clearance
        destination = region["destination_body"]
        aim = data.xpos[destination] + data.xmat[destination].reshape(3, 3) @ local
        goals = {}
        for index in np.flatnonzero((times >= times[frame] - 0.22) & (times <= times[frame] + 0.7)):
            delta = times[index] - times[frame]
            weight = (
                np.clip((delta + 0.22) / 0.22, 0, 1)
                if delta <= 0
                else np.clip((0.7 - delta) / 0.22, 0, 1)
            )
            target = aim.copy()
            if delta > 0:
                data.qpos[:] = qpos[index]
                mujoco.mj_kinematics(model, data)
                side = data.xpos[pelvis] + data.xmat[pelvis].reshape(3, 3) @ rest
                fraction = np.clip(delta / 0.32, 0, 1)
                target[:2] += fraction**2 * (3 - 2 * fraction) * (side[:2] - aim[:2])
                fraction = np.clip((delta - 0.25) / 0.4, 0, 1)
                target[2] += fraction**2 * (3 - 2 * fraction) * (side[2] - aim[2])
            goals[int(index)] = (target, float(weight**2 * (3 - 2 * weight)))
        result.append((event["effector"].split("_")[0], hand, goals))
    return result


def audit(model, qpos, times, events, physics):
    data = mujoco.MjData(model)
    actual = {r["object"]: r["measured_detachment_frame"] for r in physics["release_alignment"]}
    checks = []
    for event in events:
        region = event.get("goal_region")
        if not region:
            continue
        obj = model.body(event["target_body"]).name
        release = actual.get(obj)
        palm_inside = False
        penetration = 0.0
        if release is not None:
            hand = model.body(EFFECTORS[event["effector"]][0]).id
            destination = region["destination_body"]
            lo, hi = np.asarray(region["lower_m"]), np.asarray(region["upper_m"])
            data.qpos[:] = qpos[release]
            mujoco.mj_kinematics(model, data)
            point = data.xmat[destination].reshape(3, 3).T @ (
                data.xpos[hand] - data.xpos[destination]
            )
            palm_inside = bool(
                np.all((lo[:2] <= point[:2]) & (point[:2] <= hi[:2])) and point[2] >= hi[2]
            )
            side = event["effector"].split("_")[0]
            arm = {
                i
                for i in range(model.nbody)
                if model.body(i).name.startswith(
                    tuple(side + "_" + part for part in ("shoulder", "elbow", "wrist", "o6"))
                )
            }
            first = np.searchsorted(times, times[release] - 0.15)
            last = np.searchsorted(times, times[release] + 0.65)
            for pose in qpos[first:last:2]:
                data.qpos[:] = pose
                mujoco.mj_fwdPosition(model, data)
                for contact in data.contact[: data.ncon]:
                    a, b = model.geom_bodyid[contact.geom]
                    if (a in arm or b in arm) and event["target_body"] not in (
                        model.body_rootid[a],
                        model.body_rootid[b],
                    ):
                        penetration = max(penetration, -float(contact.dist))
        checks.append(
            {
                "object": obj,
                "source_frame": event["end_frame"],
                "measured_frame": release,
                "palm_above_opening": palm_inside,
                "release_arm_penetration_m": penetration,
                "passed": palm_inside and penetration <= 0.006,
            }
        )
    return checks
