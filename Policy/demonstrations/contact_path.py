"""Transfer wrist motion from one measured rollout while the scene stays fixed."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np

from .palm import PalmResidual
from .reference import ease


@dataclass
class WristPrior:
    """World-space FK of a verified demonstration, sampled at 50 Hz."""

    points: dict
    frames: dict
    motors: tuple
    offset_m: float

    @classmethod
    def from_trace(cls, model, trace, sides, offset_m=0.071):
        if not sides or not set(sides).issubset({"left", "right"}):
            raise ValueError("Expected at least one G1 palm")
        poses, targets, order = (trace[k] for k in ("qpos", "targets", "addresses"))
        if poses.shape != (len(targets) + 1, model.nq) or targets.shape != (len(poses) - 1, 41):
            raise ValueError("Motor samples must cover the complete pose history")
        data = mj.MjData(model)
        bodies = [model.body(s + "_o6_hand_base_link").id for s in sides]
        xyz = np.empty((len(poses), len(bodies), 3))
        frames = np.empty((len(poses), len(bodies), 3, 3))
        for i, pose in enumerate(poses):
            data.qpos[:] = pose
            mj.mj_kinematics(model, data)
            frames[i] = data.xmat[bodies].reshape(-1, 3, 3)
            xyz[i] = data.xpos[bodies] + frames[i, :, :, 2] * offset_m
        return cls(
            {s: xyz[:, i] for i, s in enumerate(sides)},
            {s: frames[:, i] for i, s in enumerate(sides)},
            (poses, targets, order),
            offset_m,
        )

    def controller(
        self,
        model,
        policy,
        layout,
        windows,
        corrections,
        *,
        stiffness=295.0,
        blend=0.25,
        tracking_gain=0.65,
        frame_turn=0.0,
    ):
        """Each window specifies rise start/end and fall start/end, in control ticks."""
        pivot = self.motors[0][0, 58:61]
        paths = {}
        for side, (a, b, c, d) in windows.items():
            t = np.arange(len(self.points[side]))
            if not 0 <= a < b <= c < d < len(t) or not 0 <= frame_turn <= 1:
                raise ValueError("Invalid wrist event window or frame blend")
            weight = ease((t - a) / (b - a)) * ease((d - t) / (d - c))
            delta = np.asarray(corrections[side])
            if delta.shape != (len(t), 3) or not np.isfinite(delta).all():
                raise ValueError("Expected one palm offset per state")
            points = layout.points(self.points[side], pivot) + layout.rotation().apply(delta)
            frames = self.frames[side]
            if frame_turn:
                from scipy.spatial.transform import Rotation

                frames = (
                    Rotation.from_euler("z", layout.yaw_deg * frame_turn, degrees=True).as_matrix()
                    @ frames
                )
            paths[side] = (points, frames, weight)
        return PalmResidual(
            policy,
            model,
            paths,
            offset_m=self.offset_m,
            stiffness=stiffness,
            angular_gain=2.0,
            feedforward=self.motors,
            blend=blend,
            tracking_gain=tracking_gain,
        )
