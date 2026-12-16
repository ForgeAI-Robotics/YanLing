"""Object wrench demand and contact support for O6 grasp candidates."""

import numpy as np
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation

from Text2Video.interaction.grasp_load import friction_wrenches, required_wrenches


def object_load(model, body, poses, times):
    """Express the load at the asset COM in moving object coordinates."""
    mass = float(model.body_mass[body])
    orientation = Rotation.from_quat(model.body_iquat[body], scalar_first=True).as_matrix()
    inertia = (orientation * model.body_inertia[body]) @ orientation.T
    rotations = Rotation.from_quat(poses[:, 3:7], scalar_first=True).as_matrix()
    gravity = np.asarray(model.opt.gravity)
    scale = max(float(np.sqrt(np.trace(inertia) / (2. * mass))), .005)
    if len(times) < 5:
        return np.column_stack(((-mass * gravity) @ rotations, np.zeros((len(times), 3)))), scale
    fps = 1. / float(np.median(np.diff(times)))
    loads = required_wrenches(poses[:, :3], rotations, fps, mass, inertia, gravity,
                             model.body_ipos[body])
    return loads, scale


def grasp_manifold(model, data, body, side):
    """Read narrow-phase points and the O6 bodies that transmit their forces."""
    rotation = data.xmat[body].reshape(3, 3)
    center = data.xipos[body]
    points, normals, friction, links, world_points = [], [], [], [], []
    for contact in data.contact[:data.ncon]:
        a, b = model.geom_bodyid[contact.geom]
        if b == body and model.body(a).name.startswith(side + "_o6_"):
            outward = -contact.frame[:3]
            link = a
        elif a == body and model.body(b).name.startswith(side + "_o6_"):
            outward = contact.frame[:3]
            link = b
        else:
            continue
        points.append((contact.pos - center) @ rotation)
        normals.append(outward @ rotation)
        friction.append(float(min(contact.friction[:2])))
        links.append(link)
        world_points.append(contact.pos.copy())
    return points, normals, np.asarray(friction), links, world_points


def load_support(points, normals, coefficients, loads, length):
    """Fit required forces and moments, retaining a normalized unmet load."""
    matrix = friction_wrenches(points, normals, coefficients)
    return [(deficit, float(np.sum(weights)))
            for deficit, weights in fit_load(matrix, loads, length)]


def fit_load(matrix, loads, length):
    transform = np.r_[np.ones(3), np.full(3, 1. / length)]
    matrix = transform[:, None] * matrix
    # Deficit variables keep the problem solvable when a grasp loses wrench
    # directions. Compression regularization avoids degenerate large forces.
    n = matrix.shape[1]
    objective = np.r_[np.full(n, .001), np.ones(12)]
    equality = np.column_stack((matrix, np.eye(6), -np.eye(6)))
    result = []
    for load in loads * transform:
        fit = linprog(objective, A_eq=equality, b_eq=load, bounds=(0, None), method="highs")
        if not fit.success:
            result.append((1., np.zeros(n)))
            continue
        deficit = float(np.sum(fit.x[n:])) / max(float(np.linalg.norm(load, 1)), 1e-6)
        result.append((deficit, fit.x[:n]))
    return result
