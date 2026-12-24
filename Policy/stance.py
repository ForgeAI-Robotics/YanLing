"""G1 cold starts on a level floor. Reference motion and fixture poses stay immutable."""

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

SIDES = ("left", "right")
FIELDS = ("width_cm", "left_lead_cm", "pitch_delta_deg", "elbow_delta_deg", "knee_delta_deg")
LOW = np.array([19, -5, -4, -28, 0])
HIGH = np.array([30, 6, 4, 10, 12])


def request(seed, index, *, held_out=False):
    """Independent random streams. Keep the final audit independent of training seeds."""
    rng = np.random.default_rng(
        np.random.SeedSequence([int(held_out), 0 if held_out else seed, index])
    )
    return rng.uniform(LOW, HIGH)


def orientation(quat):
    return Rotation.from_quat(np.roll(quat, -1))


class StandingStart:
    """Solve both leg chains and root height while preserving both ankle frames."""

    def __init__(self, model, reference, *, carry_paper=False):
        self.model = m = model
        self.data = d = mj.MjData(m)
        self.q0 = np.array(reference, dtype=float, copy=True)
        if self.q0.shape != (m.nq,) or not np.isfinite(self.q0).all():
            raise ValueError("Invalid initial pose")
        root = m.body("pelvis").jntadr[0]
        if m.jnt_type[root] != mj.mjtJoint.mjJNT_FREE or m.jnt_qposadr[root] != 0:
            raise ValueError("Expected floating G1 pelvis first")
        parts = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
        legs = [m.joint(f"{s}_{p}_joint").id for s in SIDES for p in parts]
        arms = [m.joint(f"{s}_{p}_joint").id for s in SIDES for p in ("elbow", "shoulder_pitch")]
        self.legs, self.arms = m.jnt_qposadr[legs], m.jnt_qposadr[arms]
        self.bounds = m.jnt_range[legs].T
        self.arm_bounds = m.jnt_range[arms].T
        self.feet = [m.body(f"{s}_ankle_roll_link").id for s in SIDES]
        d.qpos[:] = self.q0
        mj.mj_forward(m, d)
        self.pos = d.xpos[self.feet].copy()
        self.rot = d.xmat[self.feet].reshape(2, 3, 3).copy()
        self.base = orientation(self.q0[3:7])
        yaw = np.arctan2(d.body("pelvis").xmat[3], d.body("pelvis").xmat[0])
        self.heading = Rotation.from_euler("z", yaw)
        lead, width, height = self.heading.inv().apply(self.pos[0] - self.pos[1])
        self.center = np.array([100 * width, 100 * lead, 0, 0, 0])
        self.eligible = (
            self.q0[2] > 0.65
            and abs(height) < 0.015
            and 0.12 < width < 0.40
            and self.grounded()
            and np.min(self.rot[:, 2, 2]) > 0.98
            and d.body("pelvis").xmat[8] > 0.96
        )
        self.paper = None
        if carry_paper:
            self.paper = int(m.jnt_qposadr[m.body("reference_paper").jntadr[0]])
            self.palm = m.body("right_o6_hand_base_link").id
            self.hand_pos = d.xpos[self.palm].copy()
            self.hand_rot = orientation(d.xquat[self.palm])
        self.contacts = self.deep_contacts()

    def grounded(self):
        """Require both G1 feet near the supporting plane before stance augmentation."""
        m, d = self.model, self.data
        planes = np.flatnonzero(m.geom_type == mj.mjtGeom.mjGEOM_PLANE)
        for foot in self.feet:
            pads = np.flatnonzero((m.geom_bodyid == foot) & (m.geom_contype != 0))
            gap = min(
                (
                    mj.mj_geomDistance(m, d, int(p), int(g), 0.05, None)
                    for p in planes
                    for g in pads
                ),
                default=np.inf,
            )
            if abs(gap) > 0.003:
                return False
        return True

    def deep_contacts(self):
        d, m = self.data, self.model
        robot = m.body("pelvis").id
        pairs = set()
        for contact in d.contact:
            if contact.dist < -0.001 and robot in m.body_rootid[m.geom_bodyid[contact.geom]]:
                pairs.add(tuple(sorted(contact.geom)))
        return pairs

    def solve(self, target, scale=1.0):
        if not self.eligible:
            return None
        width, lead, pitch, arm, knee = self.center + scale * (target - self.center)
        q = self.q0.copy()
        tilt = Rotation.from_rotvec(self.heading.apply([0, np.deg2rad(pitch), 0]))
        q[3:7] = np.roll((tilt * self.base).as_quat(), 1)
        q[self.arms] += np.deg2rad(arm) * np.array([1, 0.18, 1, 0.18])
        if np.any(q[self.arms] < self.arm_bounds[0]) or np.any(q[self.arms] > self.arm_bounds[1]):
            return None
        delta = self.heading.apply([lead - self.center[1], width - self.center[0], 0]) / 200
        goal = self.pos + np.array([delta, -delta])
        flex = np.mean(q[self.legs[[3, 9]]]) + np.deg2rad(knee)
        m, d = self.model, self.data

        def error(x):
            q[2], q[self.legs] = x[0], x[1:]
            d.qpos[:] = q
            mj.mj_kinematics(m, d)
            rot = d.xmat[self.feet].reshape(2, 3, 3)
            angle = Rotation.from_matrix(self.rot @ rot.transpose(0, 2, 1)).as_rotvec()
            return np.r_[
                10 * (d.xpos[self.feet] - goal).ravel(), angle.ravel(), (x[4] + x[10]) / 2 - flex
            ]

        lo, hi = self.bounds
        bounds = (np.r_[q[2] - 0.12, lo], np.r_[q[2] + 0.06, hi])
        fit = least_squares(
            error, np.clip(np.r_[q[2], q[self.legs]], *bounds), bounds=bounds, max_nfev=30
        )
        if not fit.success or np.max(np.abs(error(fit.x))) > 1e-4:
            return None
        if self.paper is not None:
            j = self.paper
            change = orientation(d.xquat[self.palm]) * self.hand_rot.inv()
            q[j : j + 3] = d.xpos[self.palm] + change.apply(q[j : j + 3] - self.hand_pos)
            q[j + 3 : j + 7] = np.roll((change * orientation(q[j + 3 : j + 7])).as_quat(), 1)
        d.qpos[:] = q
        mj.mj_forward(m, d)
        if not self.grounded() or self.deep_contacts() - self.contacts:
            return None
        return q

    def sample(self, seed, index, *, scale=1.0, held_out=False):
        target = request(seed, index, held_out=held_out)
        q = self.solve(target, scale)
        info = dict(
            zip(FIELDS, (self.center + scale * (target - self.center)).tolist(), strict=True)
        )
        return q, {"index": index, "requested": info, "applied": q is not None, "held_out": held_out}
