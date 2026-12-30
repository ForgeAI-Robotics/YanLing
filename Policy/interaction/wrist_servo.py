"""Reference-linearized palm registration, fitted by closed-loop physical rollouts."""

import mujoco
import numpy as np
import torch
from supermimic.kinematics.rotations import quat_apply, quat_apply_inverse

from .environment import BODY, HAND_END
from .reference_tracking import RIGHT_WRIST, palm_offset_in_wrist, palm_position


def damped_inverse(linear, angular, scale):
    """Map a displacement in metres to normalized joint actions, discouraging rotation."""
    jac = np.vstack((linear, angular * 0.13))
    gram = jac @ jac.T + 0.045**2 * np.eye(6)
    return np.linalg.solve(gram, jac).T[:, :3] / scale[:, None]


def linearize(cmd, frames, offset):
    model = cmd._env.sim.mj_model
    data = mujoco.MjData(model)
    wrist = model.body("robot/" + RIGHT_WRIST).id
    root = model.body("robot/pelvis").jntadr[0]
    if model.jnt_type[root] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("Missing floating base")
    start = model.jnt_qposadr[root]
    joints = [model.joint("robot/" + name) for name in BODY]
    slots = [j.qposadr[0] for j in joints]
    arm = [
        i
        for i, name in enumerate(BODY)
        if name.startswith(("right_elbow", "right_shoulder", "right_wrist"))
    ]
    columns = [joints[i].dofadr[0] for i in arm]
    action = cmd._env.action_manager.get_term("joint_pos")
    scale = action._scale[0, arm].cpu().numpy()
    if len(arm) != 7 or np.any(scale <= 0):
        raise ValueError("Unexpected arm actuator configuration")
    ref = cmd.library.ref(frames)
    states = torch.cat((ref.root_pos_w, ref.root_quat_w, ref.joint_pos), -1).cpu().numpy()
    centers = np.empty((len(frames), 3))
    inverse = np.zeros((len(frames), len(BODY), 3))
    linear = np.empty((3, model.nv))
    angular = np.empty_like(linear)
    for i, state in enumerate(states):
        data.qpos[start : start + 7] = state[:7]
        data.qpos[slots] = state[7:]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        centers[i] = data.xpos[wrist] + data.xmat[wrist].reshape(3, 3) @ offset
        mujoco.mj_jac(model, data, linear, angular, centers[i], wrist)
        inverse[i, arm] = damped_inverse(linear[:, columns], angular[:, columns], scale)
    return cmd.hand.new_tensor(centers), cmd.hand.new_tensor(inverse)


class WristServo:
    def __init__(self, cmd, active, approach=False):
        self.disposal = hasattr(cmd, "release_age")
        self.button = getattr(cmd.cfg, "task", None) == "panel"
        lib = cmd.library
        frames = torch.arange(len(active), device=cmd.device)
        first = torch.full_like(lib.clip_start, len(active))
        first.scatter_reduce_(
            0, lib.frame_clip, torch.where(active, frames, len(active)), reduce="amin"
        )
        age = frames - first[lib.frame_clip]
        # Ramp in before pickup and fade after the grasp has settled.
        self.weight = ((age + 40) / 30).clamp(0, 1) * ((100 - age) / 50).clamp(0, 1)
        if self.disposal:
            # For an object already in hand, register the palm to the receiving
            # fixture before release. Use only the demonstration's phase clock.
            age = cmd.release_age
            self.weight = ((age + 42) / 26).clamp(0, 1) * ((16 - age) / 14).clamp(0, 1)
        if approach:
            self.age = age
            self.weight = ((age + 160) / 30).clamp(0, 1) * ((100 - age) / 50).clamp(0, 1)
            if self.disposal:
                self.weight *= ((10 - age) / 10).clamp(0, 1)
        previous = torch.maximum(frames - 1, lib.clip_start[lib.frame_clip])
        used, self.lookup = torch.unique(
            torch.where(self.weight > 0, previous, 0), return_inverse=True
        )
        offset = palm_offset_in_wrist(cmd._env.sim.mj_model)
        self.offset = cmd.hand.new_tensor(offset)
        self.center, self.inverse = linearize(cmd, used, offset)
        if self.disposal:
            ref = cmd.poses[lib.frame_clip[used]]
            self.payload = cmd.paper[used, :3]
        elif self.button:
            ref = cmd.origins[lib.frame_clip[used]]
        else:
            traj = cmd.paper if hasattr(cmd, "paper") else cmd.traj
            ref = traj[used, :7]
        self.local = quat_apply_inverse(ref[:, 3:7], self.center - ref[:, :3])

    def __call__(self, params, state, frame, wrist):
        idx = self.lookup[frame]
        pose = (
            state[:, 71:78] if self.button or self.disposal else state[:, HAND_END : HAND_END + 7]
        )
        target = pose[:, :3] + quat_apply(pose[:, 3:7], self.local[idx])
        error = target - palm_position(wrist, self.offset)
        displacement = target - self.center[idx]
        if self.disposal:
            displacement = displacement + self.payload[idx] - state[:, HAND_END : HAND_END + 3]
        drive = (
            params[..., :3] * 0.012
            + params[..., 3:6] * error.clamp(-0.025, 0.025) * 1.6
            + params[..., 6:9] * displacement.clamp(-0.015, 0.015) * 1.5
        )
        correction = (self.inverse[idx] @ drive.clamp(-0.024, 0.024).unsqueeze(-1)).squeeze(-1)
        return correction * self.weight[frame, None]


class ApproachServo(WristServo):
    """Fit the nominal-to-successful palm offset on training rollouts only."""

    def __init__(self, cmd, active):
        super().__init__(cmd, active, approach=True)
        self.recording = None

    def fit(self, success):
        if not self.recording or not success.any():
            raise ValueError("No successful calibration examples")
        indices, values, valid = (torch.stack(items) for items in zip(*self.recording, strict=True))
        self.recording = None
        mask = valid & success[None, :]
        shift = values.new_zeros(261, 3)
        shift.index_add_(0, indices[mask], values[mask])
        n = torch.bincount(indices[mask], minlength=261)
        return shift / n[:, None].clamp_min(1)

    def adjust(self, params, template, state, frame, wrist):
        idx = self.lookup[frame]
        sample = (self.age[frame] + 160).clamp(0, 260).long()
        pose = (
            state[:, 71:78] if self.button or self.disposal else state[:, HAND_END : HAND_END + 7]
        )
        pos = palm_position(wrist, self.offset)
        deviation = quat_apply_inverse(pose[:, 3:7], pos - pose[:, :3]) - self.local[idx]
        if self.recording is not None:
            self.recording.append((sample, deviation, self.weight[frame] > 0))
        successful = quat_apply(pose[:, 3:7], template[sample] - deviation)
        reference = quat_apply(pose[:, 3:7], -deviation)
        early = ((-self.age[frame, None] - 15) / 45).clamp(0, 1)
        drive = early * (
            params[..., :3] * successful.clamp(-0.025, 0.025) * 3
            + params[..., 6:9] * reference.clamp(-0.08, 0.08)
        )
        drive += (1 - early) * (
            params[..., 3:6] * successful.clamp(-0.025, 0.025) * 3 + params[..., 9:] * 0.018
        )
        delta = (self.inverse[idx] @ drive.clamp(-0.075, 0.075).unsqueeze(-1)).squeeze(-1)
        return delta * self.weight[frame, None]
