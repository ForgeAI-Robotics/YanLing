"""Bin inner bounds and the physical paper surface used for evaluation."""

import mujoco
import numpy as np
from scipy.spatial import ConvexHull


def inner_bounds(model):
    wall = {name: model.geom(f"bin/bin_{name}") for name in ("left", "right", "front", "back")}
    low = [
        wall["left"].pos[0] + wall["left"].size[0],
        wall["front"].pos[1] + wall["front"].size[1],
        -0.003,
    ]
    high = [
        wall["right"].pos[0] - wall["right"].size[0],
        wall["back"].pos[1] - wall["back"].size[1],
        2 * wall["left"].size[2],
    ]
    return low, high


def paper_surface(model):
    paper = model.body("paper/reference_paper").id
    vertices = []
    for geom in np.flatnonzero((model.geom_bodyid == paper) & (model.geom_contype != 0)):
        mesh = model.geom_dataid[geom]
        first, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
        points = model.mesh_vert[first : first + count] @ rotation.reshape(3, 3).T
        vertices.append(points + model.geom_pos[geom])
    points = np.concatenate(vertices)
    return points[ConvexHull(points).vertices].astype(np.float32)
