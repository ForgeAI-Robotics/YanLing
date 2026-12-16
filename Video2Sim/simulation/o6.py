"""Bounded position control for simulation-only O6 replay diagnostics."""

import numpy as np

O6_MOTORS = (
    "thumb_cmc_yaw", "thumb_cmc_pitch", "index_mcp_pitch",
    "middle_mcp_pitch", "ring_mcp_pitch", "pinky_mcp_pitch",
)


def motor_names(profile):
    if profile is None:
        return ()
    if not isinstance(profile, dict):
        raise TypeError("O6 motor probe must be a configuration object")
    sides = profile.get("sides")
    if (not isinstance(sides, list) or not sides or not all(s in ("left", "right") for s in sides)
            or len(set(sides)) != len(sides)):
        raise ValueError("Set the O6 motor probe sides to left, right, or both")
    values = [profile.get(key) for key in ("kp", "kd", "effort_limit_nm")]
    if (not all(isinstance(value, (float, int)) and np.isfinite(value) for value in values)
            or values[0] <= 0 or values[1] < 0 or values[2] <= 0):
        raise ValueError("O6 motor probe requires finite stiffness, damping and effort limits")
    wrench_gain = profile.get("wrench_gain", 0.)
    if not isinstance(wrench_gain, (int, float)) or not 0. <= wrench_gain <= 1.:
        raise ValueError("O6 wrench gain must be between zero and one")
    release = profile.get("release_pd")
    if release is not None and (
        not isinstance(release, dict)
        or not all(isinstance(release.get(key), (float, int)) and np.isfinite(release[key])
                   for key in ("kp", "kd"))
        or release["kp"] <= 0 or release["kd"] < 0
    ):
        raise ValueError("O6 release PD requires finite positive stiffness and nonnegative damping")
    return tuple(f"{side}_o6_{motor}" for side in sides for motor in O6_MOTORS)


class PositionControl:
    """Drive only independent actuators and preserve the XML follower couplings."""

    def __init__(self, model, profile):
        import mujoco

        self.names = motor_names(profile)
        joints = np.asarray([model.joint(name).id for name in self.names])
        self.motors = np.asarray([model.actuator(name).id for name in self.names])
        if (
            np.any(model.actuator_trnid[self.motors, 0] != joints)
            or np.any(model.actuator_trntype[self.motors] != mujoco.mjtTrn.mjTRN_JOINT)
            or np.any(model.actuator_dyntype[self.motors] != mujoco.mjtDyn.mjDYN_NONE)
            or np.any(model.actuator_biastype[self.motors] != mujoco.mjtBias.mjBIAS_NONE)
            or np.any(model.actuator_gaintype[self.motors] != mujoco.mjtGain.mjGAIN_FIXED)
        ):
            raise ValueError("O6 probe expects direct torque motors for the specified joints")
        self.addresses = model.jnt_qposadr[joints]
        self.dofs = model.jnt_dofadr[joints]
        self.gain = model.actuator_gear[self.motors, 0] * model.actuator_gainprm[self.motors, 0]
        if np.any(np.abs(self.gain) < 1e-8):
            raise ValueError("O6 motor transmission has zero gain")
        self.kp = profile["kp"]
        self.kd = profile["kd"]
        self.wrench_gain = profile.get("wrench_gain", 0.)
        self.release_pd = profile.get("release_pd")
        self.sides = tuple(name.split("_", 1)[0] for name in self.names)
        limit = profile["effort_limit_nm"] / np.abs(self.gain)
        self.lower = np.maximum(-limit, np.where(model.actuator_ctrllimited[self.motors],
                                                model.actuator_ctrlrange[self.motors, 0], -np.inf))
        self.upper = np.minimum(limit, np.where(model.actuator_ctrllimited[self.motors],
                                               model.actuator_ctrlrange[self.motors, 1], np.inf))
        if np.any(self.lower > self.upper):
            raise ValueError("O6 effort cap is incompatible with the actuator control range")
        self.clipped = 0
        self.commands = 0
        self.peaks = np.zeros(len(self.names))
        self.wrench_frames = 0
        self.wrench_applied_frames = 0
        self.model = model
        self.followers = [
            (int(model.jnt_dofadr[model.eq_obj1id[i]]), index, model.eq_data[i, :5].copy())
            for i in range(model.neq)
            if model.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT
            for index, joint in enumerate(joints)
            if model.eq_obj2id[i] == joint
        ]

    def support_effort(self, data, obj, side, load, length):
        """Map feasible object contact forces back to the O6 motor coordinates."""
        import mujoco

        from Text2Video.interaction.grasp_load import friction_wrenches

        from ..retargeting.wrench import fit_load, grasp_manifold

        self.wrench_frames += 1
        points, normals, friction, links, world_points = grasp_manifold(self.model, data, obj, side)
        matrix = friction_wrenches(points, normals, .7 * friction)
        if len(set(links)) < 2:
            return np.zeros(len(self.names))
        deficit, weights = fit_load(matrix, np.asarray([load]), length)[0]
        if deficit > .15:
            return np.zeros(len(self.names))
        directions = matrix[:3].T.reshape(len(links), -1, 3)
        forces = np.einsum("ce,cei->ci", weights.reshape(len(links), -1), directions)
        forces = forces @ data.xmat[obj].reshape(3, 3).T
        generalized = np.zeros(self.model.nv)
        jac = np.zeros((3, self.model.nv))
        for link, point, force in zip(links, world_points, forces, strict=True):
            mujoco.mj_jac(self.model, data, jac, None, point, link)
            generalized += jac.T @ force
        effort = generalized[self.dofs].copy()
        for follower, index, poly in self.followers:
            driver = data.qpos[self.addresses[index]] - self.model.qpos0[self.addresses[index]]
            effort[index] += generalized[follower] * np.polynomial.polynomial.polyval(
                driver, np.polynomial.polynomial.polyder(poly),
            )
        self.wrench_applied_frames += 1
        return self.wrench_gain * effort

    def apply(self, data, target, feedforward=0., releasing=(), target_velocity=None):
        kp, kd = self.kp, self.kd
        desired_velocity = 0.
        if self.release_pd and releasing:
            release_mask = [side in releasing for side in self.sides]
            kp = np.where(release_mask, self.release_pd["kp"], kp)
            kd = np.where(release_mask, self.release_pd["kd"], kd)
            if target_velocity is not None:
                desired_velocity = np.where(release_mask, target_velocity[self.addresses], 0.)
        torque = kp * (target[self.addresses] - data.qpos[self.addresses])
        torque += kd * (desired_velocity - data.qvel[self.dofs])
        torque += feedforward
        command = torque / self.gain
        bounded = np.clip(command, self.lower, self.upper)
        data.ctrl[self.motors] = bounded
        self.clipped += int(np.count_nonzero(command != bounded))
        self.commands += len(command)
        self.peaks = np.maximum(self.peaks, np.abs(bounded * self.gain))

    def report(self, profile):
        return {
            "mode": "bounded_joint_pd_with_wrench_feedforward" if self.wrench_gain else "bounded_joint_pd_on_asset_motors",
            "profile": profile,
            "hardware_calibrated": False,
            "saturated_command_fraction": self.clipped / max(1, self.commands),
            "wrench_frames": self.wrench_frames,
            "wrench_applied_frames": self.wrench_applied_frames,
            "peak_commanded_joint_effort_nm": dict(zip(self.names, self.peaks.tolist(), strict=True)),
        }
