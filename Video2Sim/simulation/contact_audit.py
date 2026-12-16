"""Measure loaded contacts in the annotated object-local neighborhood."""

import numpy as np

from ..retargeting.contacts import EFFECTORS


class ContactAudit:
    def __init__(self, model, events, frames, tolerance_m=0.06):
        self.model = model
        self.tolerance = tolerance_m
        self.entries = []
        parents = model.body_parentid
        descendants = [{i} for i in range(model.nbody)]
        for child in range(model.nbody - 1, 0, -1):
            descendants[parents[child]].update(descendants[child])
        for event in events:
            anchor = event.get("point_local_m")
            if anchor is None or event["effector"] not in EFFECTORS:
                continue
            part = event["target_body"]
            effector = model.body(EFFECTORS[event["effector"]][0]).id
            kind = event.get("kind", "touch")
            stop = (
                event.get("opening_frame", event["end_frame"])
                if kind == "grasp"
                else event["end_frame"]
            )
            begin, end = max(0, event["start_frame"]), min(frames, stop)
            if end <= begin:
                continue
            # The sole center is empty on G1. Test each planned collision sphere
            # against the ground using the same load, distance and coverage limits.
            if (
                part == 0
                and kind == "support"
                and event.get("source") == "stance_approach_foot_ik"
                and "sole_points_m" in event
            ):
                anchor = np.asarray(event["sole_points_m"], dtype=float)
                if (
                    anchor.ndim != 2
                    or anchor.shape[1] != 3
                    or not len(anchor)
                    or not np.isfinite(anchor).all()
                ):
                    raise ValueError("Invalid planned sole points")
            self.entries.append(
                (
                    event,
                    np.asarray(anchor),
                    descendants[effector],
                    descendants[part] if part else {0},
                    begin,
                    end,
                    np.zeros(end - begin, bool),
                    np.full(end - begin, np.inf),
                )
            )
        self.wrench = np.empty(6)

    def sample(self, data, frame):
        import mujoco

        active = [entry for entry in self.entries if entry[4] <= frame < entry[5]]
        if not active:
            return
        for i, contact in enumerate(data.contact[: data.ncon]):
            a, b = self.model.geom_bodyid[contact.geom]
            for event, anchor, effector, targets, start, _, hit, distance in active:
                if not (a in effector and b in targets or b in effector and a in targets):
                    continue
                part = event["target_body"]
                expected = (
                    data.xpos[part] + data.xmat[part].reshape(3, 3) @ anchor if part else anchor
                )
                gap = np.linalg.norm(contact.pos - expected, axis=-1).min()
                row = frame - start
                distance[row] = min(distance[row], gap)
                if gap <= self.tolerance:
                    mujoco.mj_contactForce(self.model, data, i, self.wrench)
                    minimum = 5.0 if event.get("kind") in ("press", "support") else 0.1
                    hit[row] |= self.wrench[0] >= minimum

    def report(self):
        reports = []
        for event, _, _, _, start, end, hit, distance in self.entries:
            kind = event.get("kind", "touch")
            coverage = float(hit.mean())
            required = 0.75 if kind == "grasp" else 0.5 if kind in ("support", "press") else 0.2
            reports.append(
                {
                    "event_id": event.get("event_id"),
                    "effector": event["effector"],
                    "kind": kind,
                    "frames": [start, end],
                    "point_local_m": event["point_local_m"],
                    **(
                        {"sole_points_m": event["sole_points_m"]}
                        if "sole_points_m" in event
                        else {}
                    ),
                    "target_body": self.model.body(event["target_body"]).name,
                    "tolerance_m": self.tolerance,
                    "loaded_contact_fraction": coverage,
                    "minimum_observed_error_m": float(distance.min())
                    if np.isfinite(distance).any()
                    else None,
                    "passed": coverage >= required,
                }
            )
        return reports
