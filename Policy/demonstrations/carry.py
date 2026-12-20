"""Single free-object pickup, transport and set-down with measured hand contacts."""

import mujoco as mj
import numpy as np

from Video2Sim.simulation.contact_audit import ContactAudit


def phase_events(events, times, count):
    """Convert half-open source intervals to the 50 Hz control clock."""
    selected = []
    for e in events:
        if e.get("kind") != "grasp" or e["effector"] not in ("left_hand", "right_hand"):
            continue
        if not 0 <= e["start_frame"] < e["opening_frame"] <= e["end_frame"] <= len(times):
            raise ValueError("Invalid grasp interval")
        row = e.copy()
        for key in ("start_frame", "opening_frame", "end_frame"):
            i = e[key]
            row[key] = count if i == len(times) else round(50 * (times[i] - times[0]))
        if not 0 < row["start_frame"] < row["opening_frame"] < count:
            raise ValueError("Expected approach, grasp and release in the clip")
        selected.append(row)
    if not selected or len({e["target_body"] for e in selected}) != 1:
        raise ValueError("Expected a single lift target with annotated hand contacts")
    return selected


class CarryAudit:
    def __init__(self, model, events, ref):
        obj = events[0]["target_body"]
        joint = model.body(obj).jntadr[0]
        if (
            model.nq != 65
            or joint < 0
            or model.jnt_type[joint] != mj.mjtJoint.mjJNT_FREE
            or model.jnt_qposadr[joint] != 58
        ):
            raise ValueError("Expected a free object following the 58 G1/O6 coordinates")
        self.contacts = ContactAudit(model, events, len(ref))
        if len(self.contacts.entries) != len(events):
            raise ValueError("Every grasp needs a local contact point")
        self.ref = ref
        self.window = np.zeros(len(ref), bool)
        for e in events:
            self.window[e["start_frame"] : e["opening_frame"]] = True
        self.lift = float(np.max(ref[self.window, 60]) - ref[0, 60])
        if self.lift < 0.05 or abs(ref[-1, 60] - ref[0, 60]) > self.lift * 0.5:
            raise ValueError("Expected a lift followed by set-down near the initial height")
        self.max_depth = 0.0
        self.last_touch = -1
        self.hand = np.array(["_o6_" in model.body(b).name for b in model.geom_bodyid])
        self.object = model.body_rootid[model.geom_bodyid] == obj

    def sample(self, data, tick):
        self.contacts.sample(data, tick)
        for c in data.contact:
            if c.efc_address < 0 or c.dist > 0:
                continue
            self.max_depth = max(self.max_depth, -float(c.dist))
            a, b = c.geom
            if (self.hand[a] and self.object[b]) or (self.hand[b] and self.object[a]):
                self.last_touch = tick

    def report(self, states):
        rows = self.contacts.report()
        loaded = all(r["passed"] for r in rows)
        height = states[: len(self.ref), 60] - states[0, 60]
        raised = self.window & (self.ref[:, 60] - self.ref[0, 60] >= 0.7 * self.lift)
        fraction = float(np.mean(height[raised] >= 0.7 * self.lift))
        error = float(np.max(np.linalg.norm(states[-20:, 58:61] - self.ref[-1, 58:61], axis=1)))
        released = self.last_touch < len(states) - 21
        return {
            "loaded": loaded,
            "contact_points": rows,
            "lift_fraction": fraction,
            "peak_rise_m": float(height.max()),
            "goal_error_m": error,
            "released": released,
            "penetration_m": self.max_depth,
            "passed": loaded
            and fraction >= 0.75
            and error <= 0.05
            and released
            and self.max_depth <= 0.01,
        }


def adjust(m, ref, events, x):
    """Keep the grasp timing and stance. Shape reach around each hand's own grasp."""
    cmd = ref.copy()
    frames = np.arange(len(ref))
    body = np.zeros(len(ref))
    for side in ("left", "right"):
        masks = []
        for e in events:
            if e["effector"] != side + "_hand":
                continue
            a, b = e["start_frame"], e["opening_frame"]
            masks.append(
                np.clip(
                    np.minimum((frames - a + min(35, a)) / min(35, a), (b + 30 - frames) / 30), 0, 1
                )
            )
        if not masks:
            continue
        w = np.maximum.reduce(masks)
        w = w * w * (3 - 2 * w)
        body = np.maximum(body, w)
        for part, v in zip(
            ("shoulder_pitch", "shoulder_roll", "elbow", "wrist_pitch"), x[:4], strict=True
        ):
            j = m.joint(side + "_" + part + "_joint")
            k = j.qposadr[0]
            sign = -1 if side == "left" and part == "shoulder_roll" else 1
            cmd[:, k] = np.clip(ref[:, k] + v * w * sign, *j.range)
    for part, v in zip(
        ("waist_pitch", "hip_pitch", "knee", "ankle_pitch"),
        (x[4], x[5], x[6], -x[5] - x[6]),
        strict=True,
    ):
        for prefix in [""] if part == "waist_pitch" else ["left_", "right_"]:
            j = m.joint(prefix + part + "_joint")
            k = j.qposadr[0]
            cmd[:, k] = np.clip(ref[:, k] + v * body, *j.range)
    return cmd, float(np.clip(0.16 + x[7], 0.09, 0.245))
