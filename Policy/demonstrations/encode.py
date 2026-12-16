"""Convert independently replayed measured states to the native BONES convention."""

import numpy as np
from scipy.spatial.transform import Rotation

from Text2Video.artifacts import sha256


def encode(task, m, policy, trace, desk, angle, folder, case, fault, audit):
    q = trace["qpos"].copy()
    v = trace["qvel"].copy()
    if task == "chair":
        rot = Rotation.from_euler("z", -angle, degrees=True)
        for k, l in ((0, 0), (58, 57)):
            q[:, k : k + 3] = desk + rot.apply(q[:, k : k + 3] - m.body("desk").pos)
            orientation = Rotation.from_quat(np.roll(q[:, k + 3 : k + 7], -1, axis=-1))
            q[:, k + 3 : k + 7] = np.roll((rot * orientation).as_quat(), 1, axis=-1)
            v[:, l : l + 3] = rot.apply(v[:, l : l + 3])
    if task == "pedal":
        obj = np.broadcast_to(
            np.r_[m.body("bin").pos, m.body("bin").quat, np.zeros(6)], (len(q), 13)
        )
        extra = np.c_[q[:, [59, 58, 60, 61, 62]], v[:, [58, 57, 59, 60, 61]]]
    else:
        obj = np.c_[q[:, 58:65], v[:, 57:63]]
        extra = np.c_[q[:, 65], v[:, 63]] if task == "chair" else np.empty((len(q), 0))
    fingers = np.array([j for j in range(m.njnt) if "_o6_" in m.joint(j).name])
    order = np.r_[policy.native, np.arange(29, 41)]
    idx = trace["addresses"][order]
    body = idx[:29]
    physical = np.c_[
        q[:, :7],
        q[:, body],
        v[:, :6],
        v[:, body - 1],
        q[:, m.jnt_qposadr[fingers]],
        v[:, m.jnt_dofadr[fingers]],
        obj,
        extra,
    ]
    off = np.r_[policy.controller.offset.numpy().ravel(), np.zeros(12)]
    scale = np.r_[policy.controller.scale.numpy().ravel(), np.ones(12)]
    role = "recovery_only" if fault else "normal"
    dest = folder / f"{case:02}"
    dest.mkdir(exist_ok=True, parents=True)
    motor = dest / (role + "_motors.npz")
    file = dest / (role + ".npz")
    np.savez_compressed(motor, **trace)
    np.savez_compressed(
        file,
        physical=physical,
        native_action=(trace["targets"][:, order] - off) / scale,
        flags=trace["contacts"],
        fault=fault,
        step_s=0.02,
        joint_addresses=idx,
        finger_addresses=m.jnt_qposadr[fingers],
        limits=m.jnt_range[m.dof_jntid[idx - 1]],
        action_offset=off,
        action_scale=scale,
        desk=desk,
    )
    return {
        "file": str(file.relative_to(folder)),
        "sha256": sha256(file),
        "motor_path": str(motor.relative_to(folder)),
        "motor_sha256": sha256(motor),
        "role": role,
        "audit": dict(audit, case=case),
    }
