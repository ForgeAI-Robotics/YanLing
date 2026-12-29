"""Differentiable O6 distal-link centres in each wrist frame."""

import numpy as np
import torch


class FingerGeometry:
    """Use MuJoCo joint axes at qpos0, then rotate from leaf to root."""

    def __init__(self, model, names, sides, like, prefix="robot/"):
        import mujoco as mj

        d = mj.MjData(model)
        mj.mj_kinematics(model, d)
        centres, axes, anchors, indices, offsets = [], [], [], [], []
        for side in sides:
            wrist = model.body(f"{prefix}{side}_wrist_yaw_link").id
            rot = d.xmat[wrist].reshape(3, 3)
            origin = d.xpos[wrist]
            for digit in ("thumb", "index", "middle", "ring", "pinky"):
                distal = model.body(f"{prefix}{side}_o6_{digit}_distal").id
                body = distal
                centre = d.xpos[body] + d.xmat[body].reshape(3, 3) @ model.body_ipos[body]
                centres.append((centre - origin) @ rot)
                chain = []
                while body != wrist:
                    if body == 0:
                        raise ValueError("Distal link is outside the wrist subtree")
                    for j in reversed(
                        range(
                            model.body_jntadr[body],
                            model.body_jntadr[body] + model.body_jntnum[body],
                        )
                    ):
                        if model.jnt_type[j] != mj.mjtJoint.mjJNT_HINGE:
                            raise ValueError("Expected O6 hinge")
                        chain.append(j)
                    body = int(model.body_parentid[body])
                if len(chain) not in (2, 3):
                    raise ValueError("Unexpected O6 finger chain")
                for j in chain:
                    indices.append(names.index(model.joint(j).name.removeprefix(prefix)))
                    offsets.append(model.qpos0[model.jnt_qposadr[j]])
                    axes.append(d.xaxis[j] @ rot)
                    anchors.append((d.xanchor[j] - origin) @ rot)
                if len(chain) == 2:
                    indices.append(0)
                    offsets.append(0)
                    axes.append(np.zeros(3))
                    anchors.append(np.zeros(3))
        self.count = len(sides)
        self.centres = like.new_tensor(np.array(centres))
        self.indices = torch.tensor(indices, device=like.device)
        self.offsets = like.new_tensor(offsets)
        self.axes = like.new_tensor(np.array(axes)).reshape(-1, 3, 3).unbind(1)
        self.anchors = like.new_tensor(np.array(anchors)).reshape(-1, 3, 3).unbind(1)

    def __call__(self, q):
        theta = (q.index_select(-1, self.indices) - self.offsets).reshape(-1, self.count * 5, 3)
        sin, cos = theta.sin(), theta.cos()
        pts = self.centres.expand(len(q), -1, -1)
        for i, (axis, anchor) in enumerate(zip(self.axes, self.anchors, strict=True)):
            axis = axis.expand_as(pts)
            cross = torch.linalg.cross(axis, pts - anchor)
            pts = (
                pts
                + sin[..., i : i + 1] * cross
                + (1 - cos[..., i : i + 1]) * torch.linalg.cross(axis, cross)
            )
        return pts.reshape(len(q), self.count, 5, 3)


def rotate(q, v):
    """Quaternion in wxyz order, allowing leading singleton dimensions."""
    axis = q[..., 1:].expand_as(v)
    a = 2 * torch.linalg.cross(axis, v)
    return v + q[..., :1] * a + torch.linalg.cross(axis, a)


def in_object(fingers, wrists, obj):
    local = rotate(wrists[..., None, 3:7], fingers) + wrists[..., None, :3] - obj[:, None, None, :3]
    return rotate(-obj[:, None, None, 3:7] * obj.new_tensor([-1, 1, 1, 1]), local)
