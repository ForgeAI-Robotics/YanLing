"""SuperMimic dynamics for a 41-channel G1/O6 and one passive portable object."""

import torch
from supermimic.kinematics.rotations import (
    heading_quat,
    quat_apply,
    quat_apply_inverse,
    quat_from_rotvec,
    quat_mul,
    quat_normalize,
    rot6d_from_quat,
    rotvec_from_quat,
)
from supermimic.world_model.dynamics import DynamicsMLP
from supermimic.world_model.state_spec import (
    StateSpec,
    StateSpecCfg,
    quat_apply_inverse_quat,
)
from torch import nn


class PortableDynamics(nn.Module):
    """Append O6 and free-object state while preserving native G1 integration."""

    def __init__(self, object_joints, device, hidden):
        super().__init__()
        self.object_joints = object_joints
        self.o6_joints = 22
        self.body = StateSpec(StateSpecCfg(), device)
        self.feature_dim = 71 + 2 * self.o6_joints + 15 + 2 * object_joints
        self.delta_dim = 70 + 2 * self.o6_joints + 12 + 2 * object_joints
        self.dynamics = DynamicsMLP(
            feat_dim=self.feature_dim, act_dim=41, out_dim=self.delta_dim, hidden=hidden
        ).to(device)

    def components(self, state):
        fingers = 71 + 2 * self.o6_joints
        return state[..., :71], state[..., 71:fingers], state[..., fingers:]

    def features(self, state):
        g1, hands, obj = self.components(state)
        heading = heading_quat(g1[..., 3:7])
        local_q = quat_mul(quat_apply_inverse_quat(heading), obj[..., 3:7])
        relative = quat_apply_inverse(heading, obj[..., :3] - g1[..., :3])
        v = quat_apply_inverse(heading, obj[..., 7:10] - g1[..., 36:39])
        angles, speeds = obj[..., 13:].chunk(2, dim=-1)
        hand_q, hand_v = hands.chunk(2, dim=-1)
        return torch.cat(
            [
                self.body.canonical(g1),
                hand_q,
                hand_v / 5,
                relative,
                rot6d_from_quat(local_q),
                v,
                obj[..., 10:13] / 5,
                angles,
                speeds / 5,
            ],
            dim=-1,
        )

    def forward(self, state, action, domain):
        g1, hands, obj = self.components(state)
        inputs = self.features(state)
        if getattr(self, "blind_dynamics", False):
            # Mask the learned delta model only. Integration and losses stay paired.
            inputs = inputs.clone()
            inputs[..., 71 + 2 * self.o6_joints :] = 0
        delta = self.dynamics(inputs, action, self.body.normalize_xi(domain))
        body = self.body.integrate(g1, delta[..., :70])
        fingers = 70 + 2 * self.o6_joints
        q, v = hands.chunk(2, dim=-1)
        dq, dv = delta[..., 70:fingers].chunk(2, dim=-1)
        hand_v = v + 2 * dv
        hand_q = q + self.body.dt * hand_v + 0.025 * dq
        dp, dr, dv, dw = delta[..., fingers : fingers + 12].chunk(4, dim=-1)
        v = obj[..., 7:10] + quat_apply(heading_quat(g1[..., 3:7]), 0.4 * dv)
        w = obj[..., 10:13] + dw
        p = obj[..., :3] + self.body.dt * v + quat_apply(heading_quat(g1[..., 3:7]), 0.015 * dp)
        orientation = quat_normalize(
            quat_mul(obj[..., 3:7], quat_from_rotvec(self.body.dt * w + 0.04 * dr))
        )
        angle, speed = obj[..., 13:].chunk(2, dim=-1)
        angle_delta, speed_delta = delta[..., fingers + 12 :].chunk(2, dim=-1)
        speed = speed + 2 * speed_delta
        angle = angle + self.body.dt * speed + 0.025 * angle_delta
        return torch.cat([body, hand_q, hand_v, p, orientation, v, w, angle, speed], dim=-1)

    def error(self, predicted, target):
        robot, hands, obj = self.components(predicted)
        ref_robot, ref_hands, ref_obj = self.components(target)
        local = quat_mul(quat_apply_inverse_quat(ref_obj[..., 3:7]), obj[..., 3:7])
        diff = obj - ref_obj
        angles, speeds = diff[..., 13:].chunk(2, dim=-1)
        hand_q, hand_speed = (hands - ref_hands).chunk(2, dim=-1)
        return torch.cat(
            [
                self.body.error_vector(robot, ref_robot),
                hand_q / 0.15,
                hand_speed / 3,
                diff[..., :3] / 0.05,
                rotvec_from_quat(local) / 0.2,
                diff[..., 7:10] / 0.6,
                diff[..., 10:13] / 6,
                angles / 0.25,
                speeds / 4,
            ],
            dim=-1,
        )

    def initialize(self, native):
        """Transfer native weights with exact zero padding for the additional channels."""
        target = self.dynamics.state_dict()
        native = {
            key.removeprefix("dynamics."): value
            for key, value in native.items()
            if key.startswith("dynamics.")
        }
        if set(native) != set(target):
            raise ValueError("BONES-SEED native dynamics layer names do not match")
        with torch.no_grad():
            for name, dest in target.items():
                source = native[name]
                if dest.shape == source.shape:
                    dest.copy_(source)
                elif name == "mlp.net.0.weight" and source.shape[1] == 133:
                    dest.zero_()
                    dest[:, :71] = source[:, :71]
                    dest[:, self.feature_dim : self.feature_dim + 29] = source[:, 71:100]
                    dest[:, self.feature_dim + 41 :] = source[:, 100:]
                elif dest.shape[0] == self.delta_dim and source.shape[0] == 70:
                    dest.zero_()
                    dest[:70] = source
                else:
                    raise ValueError(f"Incompatible native dynamics layer {name}")
        self.dynamics.load_state_dict(target)


def native_world(task, checkpoint, device):
    """Load only the pinned BONES-SEED release before extending the dynamics."""
    from Text2Video.artifacts import sha256
    from Video2Sim.simulation.boneseed import WEIGHTS_SHA256

    if sha256(checkpoint) != WEIGHTS_SHA256:
        raise ValueError("Unexpected BONES-SEED 100K checkpoint")
    native = torch.load(checkpoint, map_location="cpu", weights_only=False)["wm"]
    model = PortableDynamics({"pedal": 5, "jug": 0, "chair": 1}[task], device, (2048,) * 3)
    model.initialize(native)
    return model
