"""Temporary task-space foot assistance for synthesizing a physical reference."""

import mujoco
import numpy as np

from .contacts import EFFECTORS


class PressAssistance:
    def __init__(self, model, times, presses, force_limit):
        self.model = model
        self.force_limit = float(force_limit)
        self.events = []
        self.pelvis = model.body("pelvis").id
        self.root_twist = model.jnt_dofadr[model.body_jntadr[self.pelvis]]
        self.peak_balance_force = 0.0
        self.peak_balance_moment = 0.0
        self.peak_force = 0.0
        self.impulse = 0.0
        self.jacobian = np.zeros((3, model.nv))
        self.wrench = np.empty(6)
        self.contact_stats = {}
        rest = mujoco.MjData(model)
        mujoco.mj_forward(model, rest)
        for event in presses:
            foot = model.body(EFFECTORS[event["effector"]][0]).id
            target = event["target_body"]
            boxes = np.flatnonzero(
                (model.geom_bodyid == target)
                & (model.geom_contype != 0)
                & (model.geom_type == mujoco.mjtGeom.mjGEOM_BOX)
            )
            pads = np.flatnonzero(
                (model.geom_bodyid == foot)
                & (model.geom_contype != 0)
                & (model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
            )
            if not len(boxes) or not len(pads) or event.get("point_local_m") is None:
                continue
            pads = pads[model.geom_pos[pads, 0] > model.geom_pos[pads, 0].max() - 0.025]
            anchor = rest.xpos[target] + rest.xmat[target].reshape(3, 3) @ event["point_local_m"]
            geom = min(boxes, key=lambda g: np.linalg.norm(rest.geom_xpos[g] - anchor))
            axes = rest.geom_xmat[geom].reshape(3, 3)
            local = axes.T @ (anchor - rest.geom_xpos[geom])
            bounds = np.maximum(0, model.geom_size[geom, :2] - 0.025)
            local[:2] = np.clip(local[:2], -bounds, bounds)
            local[2] = model.geom_size[geom, 2]
            center = rest.geom_xpos[geom] + axes @ local
            start = times[min(event["start_frame"], len(times) - 1)]
            end = times[min(event["end_frame"], len(times) - 1)]
            opposite = "left" if event["effector"].startswith("right") else "right"
            support = model.body(EFFECTORS[opposite + "_foot"][0]).id
            self.events.append((foot, pads, support, center, start, end))
            self.contact_stats[foot, target] = {
                "effector": event["effector"],
                "active_substeps": 0,
                "loaded_substeps": 0,
                "peak_normal_force_n": 0.0,
            }

    def apply(self, data, seconds):
        data.xfrc_applied[self.pelvis] = 0
        for foot, pads, support, center, start, end in self.events:
            data.xfrc_applied[foot, :3] = 0
            if not start - 0.58 < seconds < end + 0.16:
                continue
            point = data.geom_xpos[pads].mean(axis=0)
            point[2] -= self.model.geom_size[pads, 0].mean()
            aim = center.copy()
            # Keep the toe above the closed surface until it reaches the tread.
            approach = np.clip((start - seconds) / 0.25, 0, 1)
            remaining = np.linalg.norm(aim[:2] - point[:2])
            lift = max(approach, np.clip((remaining - 0.024) / 0.08, 0, 1))
            aim[2] += -0.098 + 0.175 * lift
            mujoco.mj_jac(self.model, data, self.jacobian, None, point, foot)
            velocity = self.jacobian @ data.qvel
            force = 1550 * (aim - point) - 58 * velocity
            ramp = np.clip(
                min((seconds - start + 0.58) / 0.18, (end + 0.16 - seconds) / 0.16), 0, 1
            )
            force *= ramp * min(1.0, self.force_limit / max(np.linalg.norm(force), 1e-9))
            applied = float(np.linalg.norm(force))
            self.peak_force = max(self.peak_force, applied)
            self.impulse += applied * self.model.opt.timestep
            data.xfrc_applied[foot, :3] = force
            support_xy = data.xpos[support, :2]
            weight = 0.5 * (1 - lift)
            balance_xy = support_xy + weight * (center[:2] - support_xy)
            root = self.root_twist
            com_xy = data.subtree_com[self.pelvis, :2]
            balance = 170 * (balance_xy - com_xy) - 48 * data.qvel[root : root + 2]
            level = np.cross(data.xmat[self.pelvis].reshape(3, 3)[:, 2], [0, 0, 1])
            moment = (
                155 * level
                - 12 * data.xmat[self.pelvis].reshape(3, 3) @ data.qvel[root + 3 : root + 6]
            )
            moment[2] = 0
            balance *= ramp * min(1.0, 32 / max(np.linalg.norm(balance), 1e-9))
            moment *= ramp * min(1.0, 46 / max(np.linalg.norm(moment), 1e-9))
            data.xfrc_applied[self.pelvis, :2] = balance
            data.xfrc_applied[self.pelvis, 3:] = moment
            self.peak_balance_force = max(self.peak_balance_force, float(np.linalg.norm(balance)))
            self.peak_balance_moment = max(self.peak_balance_moment, float(np.linalg.norm(moment)))

    def observe(self, data):
        """Measure actual normal forces independently of inferred contact-point error."""
        normal = dict.fromkeys(self.contact_stats, 0.0)
        for i, contact in enumerate(data.contact[: data.ncon]):
            a, b = self.model.geom_bodyid[contact.geom]
            pair = (a, b) if (a, b) in normal else (b, a)
            if pair not in normal:
                continue
            mujoco.mj_contactForce(self.model, data, i, self.wrench)
            normal[pair] += max(0.0, self.wrench[0])
        for key, row in self.contact_stats.items():
            if np.linalg.norm(data.xfrc_applied[key[0], :3]) <= 0:
                continue
            row["active_substeps"] += 1
            row["loaded_substeps"] += int(normal[key] >= 5.0)
            row["peak_normal_force_n"] = max(row["peak_normal_force_n"], float(normal[key]))

    def report(self):
        return {
            "mode": "foot_cartesian_force",
            "force_limit_n": self.force_limit,
            "peak_force_n": self.peak_force,
            "impulse_ns": self.impulse,
            "pedal_contacts": list(self.contact_stats.values()),
            "peak_balance_force_n": self.peak_balance_force,
            "peak_balance_moment_nm": self.peak_balance_moment,
        }
