"""Generate motor targets for opposed hands without adding forces to a free object."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


class PalmResidual:
    """Add an event-local impedance residual upstream of the torque and slew limits.

    Each path is (world palm points, local-to-world hand frame, activation).
    They are frozen before rollout. The only online measurements are robot state.
    """

    def __init__(
        self,
        policy,
        model,
        paths,
        *,
        stiffness=310.0,
        angular_gain=3.0,
        offset_m=0.078,
        feedforward=None,
        blend=0.0,
        tracking_gain=0.65,
    ):
        self.policy = policy
        self.model = model
        self.kp, self.kd, self.effort = policy.kp, policy.kd, policy.effort
        if (
            not np.isfinite([stiffness, angular_gain, offset_m]).all()
            or min(stiffness, angular_gain, offset_m) <= 0
        ):
            raise ValueError("Expected positive finite gains and palm offset")
        self.stiffness = stiffness
        self.angular_gain = angular_gain
        self.offset_m = offset_m
        if not 0 <= blend <= 1 or not 0 <= tracking_gain <= 1:
            raise ValueError("Invalid blending gain")
        self.blend = blend
        self.tracking_gain = tracking_gain
        self.prior = None
        if feedforward is not None:
            source, targets, order = (np.array(x) for x in feedforward)
            if (
                targets.ndim != 2
                or targets.shape[1] != 41
                or source.shape != (len(targets) + 1, model.nq)
                or order.shape != (41,)
                or not np.issubdtype(order.dtype, np.integer)
                or not np.isfinite(source).all()
                or not np.isfinite(targets).all()
            ):
                raise ValueError("Expected a measured 41-motor prior")
            self.prior = source, targets, order
        self.paths = {}
        if not paths or not set(paths).issubset({"left", "right"}):
            raise ValueError("Supply left or right palm paths")
        for side, path in paths.items():
            points, frame, weight = (np.array(x, dtype=float) for x in path)
            if (
                weight.ndim != 1
                or len(weight) < 3
                or points.shape != (len(weight), 3)
                or frame.shape not in ((3, 3), (len(weight), 3, 3))
                or not np.isfinite(points).all()
                or not np.isfinite(weight).all()
                or not np.isfinite(frame).all()
                or not np.allclose(frame.swapaxes(-1, -2) @ frame, np.eye(3), atol=1e-6)
                or np.any(np.linalg.det(frame) < 0)
                or weight.min() < 0
                or weight.max() > 1
                or weight[0] != 0
                or weight[-1] != 0
            ):
                raise ValueError("Expected a smooth gated path with a proper rotation")
            self.paths[side] = points, frame, weight

    def create_tracking(self, qpos, times, clock, root, addresses, velocities):
        nominal = self.policy.create_tracking(qpos, times, clock, root, addresses, velocities)
        if (
            len(times) != len(qpos)
            or not np.allclose(np.diff(times), 0.02)
            or not np.isclose(times[0], 0)
        ):
            raise ValueError("Palm commands must share the 50 Hz clock")
        if self.prior is not None:
            source, targets, order = self.prior
            if not np.array_equal(order[:29], addresses) or len(qpos) != len(source):
                raise ValueError("Motor prior order or clock mismatch")
        model = self.model
        jac = np.empty((3, model.nv))
        angular = np.empty_like(jac)
        hands = []
        for side, (points, frame, weight) in self.paths.items():
            if len(points) > len(qpos):
                raise ValueError("Palm trajectory exceeds the command horizon")
            body = model.body(side + "_o6_hand_base_link").id
            arm = [
                side + "_" + name + "_joint"
                for name in (
                    "shoulder_pitch",
                    "shoulder_roll",
                    "shoulder_yaw",
                    "elbow",
                    "wrist_roll",
                    "wrist_pitch",
                    "wrist_yaw",
                )
            ]
            indices = np.flatnonzero(
                np.isin(addresses, [model.joint(name).qposadr[0] for name in arm])
            )
            if len(indices) != 7:
                raise ValueError("Expected the complete G1 arm")
            hands.append((body, points, frame, weight, indices, velocities[indices]))

        def target(tick, data, twist):
            desired = nominal(tick, data, twist)
            for body, points, frame, weight, indices, dof in hands:
                if tick >= len(weight) or not weight[tick]:
                    continue
                rotation = data.xmat[body].reshape(3, 3)
                palm = data.xpos[body] + self.offset_m * rotation[:, 2]
                mj.mj_jac(model, data, jac, angular, palm, body)
                frame_i = frame if frame.ndim == 2 else frame[tick]
                rotation_error = Rotation.from_matrix(frame_i @ rotation.T).as_rotvec()
                force = np.clip(self.stiffness * (points[tick] - palm), -14, 14)
                moment = np.clip(self.angular_gain * rotation_error, -2, 2)
                joints = addresses[indices]
                if self.prior is not None:
                    torque = jac[:, dof].T @ force
                    torque += angular[:, dof].T @ moment
                    delta = data.qpos[joints] - source[tick, joints]
                    prior = (
                        targets[tick, indices]
                        + self.tracking_gain * delta
                        + torque / self.kp[indices]
                    )
                    correction = (1 - self.blend) * (
                        prior - desired[indices]
                    ) + self.blend * torque / self.kp[indices]
                else:
                    torque = (
                        data.qfrc_bias[dof] + jac[:, dof].T @ force + angular[:, dof].T @ moment
                    )
                    torque += 1.1 * (qpos[tick, joints] - data.qpos[joints])
                    command = data.qpos[joints] + torque / self.kp[indices]
                    correction = command - desired[indices]
                desired[indices] += weight[tick] * correction
            return desired

        return target
