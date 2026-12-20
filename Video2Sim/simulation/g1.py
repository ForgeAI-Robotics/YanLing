"""SONIC G1 controller and bounded torque actuation for free-base replay."""

import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

JOINT_NAMES = tuple(
    f"{side}_{joint}_joint" if side else f"{joint}_joint"
    for side, joint in (
        ("left", "hip_pitch"),
        ("right", "hip_pitch"),
        ("", "waist_yaw"),
        ("left", "hip_roll"),
        ("right", "hip_roll"),
        ("", "waist_roll"),
        ("left", "hip_yaw"),
        ("right", "hip_yaw"),
        ("", "waist_pitch"),
        ("left", "knee"),
        ("right", "knee"),
        ("left", "shoulder_pitch"),
        ("right", "shoulder_pitch"),
        ("left", "ankle_pitch"),
        ("right", "ankle_pitch"),
        ("left", "shoulder_roll"),
        ("right", "shoulder_roll"),
        ("left", "ankle_roll"),
        ("right", "ankle_roll"),
        ("left", "shoulder_yaw"),
        ("right", "shoulder_yaw"),
        ("left", "elbow"),
        ("right", "elbow"),
        ("left", "wrist_roll"),
        ("right", "wrist_roll"),
        ("left", "wrist_pitch"),
        ("right", "wrist_pitch"),
        ("left", "wrist_yaw"),
        ("right", "wrist_yaw"),
    )
)
WEIGHTS = {
    "encoder_batched.onnx": "6071c943492cb6c91e99b392200a288e829f5fea9491b530b34451fcf9e8d02a",
    "decoder_batched.onnx": "de629511bc3a110a26827a54389e82d35a722ab9b7cc4232aab865b8451d2a18",
}
CONTROL_HZ = 50


def body_motors():
    default, kp, kd, effort = (np.zeros(29) for _ in range(4))
    omega = 20 * np.pi
    for i, name in enumerate(JOINT_NAMES):
        if any(x in name for x in ("hip_pitch", "hip_roll", "knee")):
            armature, limit = 0.025101925, 139
        elif "hip_yaw" in name or name == "waist_yaw_joint":
            armature, limit = 0.010177520, 88
        elif "ankle" in name or name in ("waist_roll_joint", "waist_pitch_joint"):
            armature, limit = 0.00721945, 50
        elif "wrist_pitch" in name or "wrist_yaw" in name:
            armature, limit = 0.00425, 5
        else:
            armature, limit = 0.003609725, 25
        kp[i], kd[i], effort[i] = armature * omega**2, 4 * armature * omega, limit
        for key, value in (
            ("hip_pitch", -0.312),
            ("knee", 0.669),
            ("ankle_pitch", -0.363),
            ("elbow", 0.60),
            ("shoulder_pitch", 0.20),
        ):
            if key in name:
                default[i] = value
        if "shoulder_roll" in name:
            default[i] = 0.2 if name.startswith("left") else -0.2
    return default, kp, kd, effort


def rotation(wxyz):
    return Rotation.from_quat(np.asarray(wxyz)[..., [1, 2, 3, 0]])


def six_dimensions(rot):
    return rot.as_matrix()[..., :2].reshape(-1)


class Sonic:
    def __init__(self, policy_dir):
        import onnxruntime as ort

        self.default, self.kp, self.kd, self.effort = body_motors()
        self.scale = 0.25 * self.effort / self.kp
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        sessions = []
        for name, expected in WEIGHTS.items():
            path = Path(policy_dir) / name
            with path.open("rb") as source:
                digest = hashlib.sha256()
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f"Unexpected SONIC weight hash: {path}")
            sessions.append(ort.InferenceSession(str(path), options, ["CPUExecutionProvider"]))
        self.encoder, self.decoder = sessions
        self.encoder_input = self.encoder.get_inputs()[0].name
        self.decoder_input = self.decoder.get_inputs()[0].name

    def g1_tokens(self, joints, quaternions):
        future = np.minimum(np.arange(len(joints))[:, None] + 5 * np.arange(10), len(joints) - 1)
        speed = np.zeros_like(joints)
        speed[:-1] = np.diff(joints, axis=0) * CONTROL_HZ
        reference = np.zeros((len(joints), 1762), np.float32)
        reference[:, 4:294] = joints[future].reshape(-1, 290)
        reference[:, 294:584] = speed[future].reshape(-1, 290)
        orientations = rotation(quaternions)
        relative = (
            orientations[future.ravel()] * orientations.inv()[np.repeat(np.arange(len(joints)), 10)]
        )
        reference[:, 601:661] = six_dimensions(relative).reshape(-1, 60)
        return self.encoder.run(None, {self.encoder_input: reference})[0]

    def target(self, token, root, omega, position, speed, previous, history, first):
        gravity = root.inv().apply([0, 0, -1])
        observation = np.r_[omega, position - self.default, speed, previous, gravity]
        if first:
            history[:] = observation
        else:
            history[:-1] = history[1:]
            history[-1] = observation
        packed = np.concatenate(
            [
                token,
                *(
                    history[:, i:j].ravel()
                    for i, j in ((0, 3), (3, 32), (32, 61), (61, 90), (90, 93))
                ),
            ]
        ).astype(np.float32)
        action = self.decoder.run(None, {self.decoder_input: packed[None]})[0][0]
        return self.default + self.scale * action, action


def validate_retention(model, task):
    """Allow only the inactive right-hand retention weld for the requested task."""
    import mujoco

    name, body = {
        "pedal": ("right_o6_pregrasped_paper", "reference_paper"),
        "jug": ("o6_jug_no_slip", "task_water_jug"),
    }[task]
    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, name)
    if (
        i < 0
        or model.eq_type[i] != mujoco.mjtEq.mjEQ_WELD
        or model.eq_active0[i]
        or model.eq_obj1id[i] != model.body("right_o6_hand_base_link").id
        or model.eq_obj2id[i] != model.body(body).id
        or model.body(body).jntnum[0] != 1
        or model.jnt_type[model.body(body).jntadr[0]] != mujoco.mjtJoint.mjJNT_FREE
    ):
        raise ValueError(f"Expected an inactive right O6 weld to the free {body}")
    return i


class MotorReplay:
    """Observe the floating base and replay 29 body plus 12 O6 actuators."""

    def __init__(
        self, model, policy, qpos, times, servo, *, human=None, clearance=None, retention=None
    ):
        import mujoco

        joints = np.asarray([model.joint(name).id for name in JOINT_NAMES])
        self.actuators = np.array([model.actuator(name).id for name in JOINT_NAMES])
        expected = np.r_[self.actuators, servo.motors]
        equality_joints = model.eq_type == mujoco.mjtEq.mjEQ_JOINT
        allowed = equality_joints.copy()
        if retention is not None:
            allowed[validate_retention(model, retention)] = True
        follower = model.eq_obj1id[equality_joints]
        driver = model.eq_obj2id[equality_joints]
        if (
            len(np.unique(expected)) != 41
            or len(expected) != model.nu
            or model.nmocap
            or np.any(model.body_gravcomp)
            or not np.all(allowed)
            or np.any(follower < 0)
            or np.any(driver < 0)
            or np.any(model.jnt_type[follower] != mujoco.mjtJoint.mjJNT_HINGE)
            or np.any(model.jnt_type[driver] != mujoco.mjtJoint.mjJNT_HINGE)
            or np.intersect1d(model.actuator_trnid[:, 0], follower).size
            or np.any(model.actuator_trnid[self.actuators, 0] != joints)
            or not np.allclose(model.actuator_gear[self.actuators], [1, 0, 0, 0, 0, 0])
            or np.any(model.actuator_gaintype[self.actuators])
            or np.any(model.actuator_biastype[self.actuators])
            or np.any(model.actuator_dyntype[self.actuators])
            or not np.allclose(model.actuator_gainprm[self.actuators, 0], 1)
        ):
            raise ValueError(
                "Expected a free G1 with 41 torque motors and passive two-hinge couplings"
            )
        root = model.body("pelvis").jntadr[0]
        if model.jnt_type[root] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("G1 pelvis must be a floating joint")
        self.root, self.twist = model.jnt_qposadr[root], model.jnt_dofadr[root]
        self.q, self.v = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        self.ranges = model.jnt_range[joints]
        self.policy = policy
        from scipy.spatial.transform import Slerp

        horizon = np.minimum(
            times[0]
            + np.arange(int(np.ceil((times[-1] - times[0]) * CONTROL_HZ)) + 1) / CONTROL_HZ,
            times[-1],
        )
        self.human = human
        self.clearance = clearance
        self.tracker = None
        if human is None and hasattr(policy, "create_tracking"):
            self.tracker = policy.create_tracking(qpos, times, horizon, self.root, self.q, self.v)
            self.tokens = range(len(horizon))
        elif human is None:
            reference_joints = np.stack(
                [np.interp(horizon, times, qpos[:, j]) for j in self.q], axis=1
            )
            reference_rotation = Slerp(times, rotation(qpos[:, self.root + 3 : self.root + 7]))(
                horizon
            )
            self.tokens = policy.g1_tokens(
                reference_joints, reference_rotation.as_quat()[:, [3, 0, 1, 2]]
            )
        else:
            self.orientation = rotation(human["orientation"])
            future = np.minimum(
                np.arange(len(human["joints"]))[:, None] + np.arange(10), len(human["joints"]) - 1
            )
            self.future = future
            self.tokens = np.zeros((len(future), 1762), np.float32)
            self.tokens[:, 0] = 2
            self.tokens[:, 922:1642] = human["joints"][future].reshape(-1, 720)
            self.tokens[:, 1702:1762] = human["wrists"][future].reshape(-1, 60)
        self.history = np.empty((10, 93))
        self.previous = np.zeros(29)
        self.step = -1
        self.reference = np.zeros(29)
        self.effort = policy.effort.copy()
        for i, actuator in enumerate(self.actuators):
            if model.actuator_ctrllimited[actuator]:
                self.effort[i] = min(self.effort[i], *np.abs(model.actuator_ctrlrange[actuator]))

    def apply(self, data):
        frame = min(int(np.floor((data.time + 1e-8) * CONTROL_HZ)), len(self.tokens) - 1)
        if frame != self.step:
            orientation = rotation(data.qpos[self.root + 3 : self.root + 7])
            token = self.tokens[frame]
            if self.human is not None:
                token[1642:1702] = six_dimensions(
                    orientation.inv() * self.orientation[self.future[frame]]
                )
                token = self.policy.encoder.run(None, {self.policy.encoder_input: token[None]})[0][
                    0
                ]
            if self.tracker is not None:
                target = self.tracker(frame, data, self.twist)
            else:
                target, self.previous = self.policy.target(
                    token,
                    orientation,
                    data.qvel[self.twist + 3 : self.twist + 6],
                    data.qpos[self.q],
                    data.qvel[self.v],
                    self.previous,
                    self.history,
                    self.step < 0,
                )
            if not np.isfinite(target).all():
                raise FloatingPointError("Nonfinite G1 motor targets")
            if self.clearance is not None:
                target = target + self.clearance[frame]
            self.reference = np.clip(target, *self.ranges.T)
            self.step = frame
        torque = (
            self.policy.kp * (self.reference - data.qpos[self.q])
            - self.policy.kd * data.qvel[self.v]
        )
        data.ctrl[self.actuators] = np.clip(torque, -self.effort, self.effort)
