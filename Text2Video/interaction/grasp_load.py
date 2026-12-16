"""Rigid-object load feasibility under declared contact and friction assumptions."""

import numpy as np
from scipy.optimize import linprog
from scipy.signal import savgol_filter
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def friction_wrenches(points, normals, friction):
    """Wrench columns for unit compression along the edges of each contact cone."""
    columns = []
    coefficients = np.broadcast_to(friction, (len(points),))
    for point, normal, coefficient in zip(points, normals, coefficients, strict=True):
        horizontal = np.eye(3)[np.abs(normal).argmin()]
        tangent = np.cross(normal, horizontal)
        tangent /= np.linalg.norm(tangent)
        side = np.cross(normal, tangent)
        for angle in np.arange(8) * (np.pi / 4):
            direction = -normal + coefficient * (np.cos(angle) * tangent + np.sin(angle) * side)
            columns.append(np.r_[direction, np.cross(point, direction)])
    return np.asarray(columns).reshape(-1, 6).T


def minimum_normal_force(points, normals, force, torque, friction):
    """Minimum total normal loading over an inscribed Coulomb friction pyramid."""
    matrix = friction_wrenches(points, normals, friction)
    if not matrix.shape[1]:
        return None
    fit = linprog(np.ones(matrix.shape[1]), A_eq=matrix, b_eq=np.r_[force, torque],
                  bounds=(0, None), method="highs")
    return float(fit.fun) if fit.success else None


def required_wrenches(positions, rotations, fps, mass, inertia, gravity, com=None):
    """Inverse rigid-body dynamics at the center of mass, in object coordinates."""
    com = np.zeros(3) if com is None else np.asarray(com)
    base = positions + rotations @ com
    window = min((len(base) - 1) // 2 * 2 + 1, 9)
    if window < 5:
        raise ValueError("At least five held frames are needed for load screening")
    acceleration = savgol_filter(base, window, 3, deriv=2, delta=1 / fps, axis=0)
    delta = Rotation.from_matrix(rotations[:-1].transpose(0, 2, 1) @ rotations[1:]).as_rotvec() * fps
    omega = np.vstack((delta, delta[-1]))
    alpha = savgol_filter(omega, window, 3, deriv=1, delta=1 / fps, axis=0)
    force = np.einsum("tij,ti->tj", rotations, mass * (acceleration - gravity))
    angular = alpha @ inertia.T + np.cross(omega, omega @ inertia.T)
    return np.column_stack((force, angular))


def load_audit(proxy, local_hand, patches, positions, rotations, frames, fps, mass, inertia,
               friction, com=None):
    """Compare required object wrenches with those supported by actual surface contact."""
    from threadpoolctl import threadpool_limits

    hull = ConvexHull(proxy)
    planes = hull.equations
    com = np.zeros(3) if com is None else np.asarray(com)
    wrenches = required_wrenches(positions, rotations, fps, mass, inertia, [0., 0., -9.81], com)
    results = []
    with threadpool_limits(limits=1):
        for frame, hand, ids in zip(frames, local_hand, patches, strict=True):
            residual = hand @ planes[:, :3].T + planes[:, 3]
            facet = residual.argmax(1)
            depth = residual[np.arange(len(hand)), facet]
            contacts = []
            for patch in ids:
                close = np.asarray(patch)[np.abs(depth[patch]) <= .005]
                for contact in close[np.argsort(np.abs(depth[close]))[:4]]:
                    if int(contact) not in contacts:
                        contacts.append(int(contact))
            normals = planes[facet[contacts], :3]
            contact_points = hand[contacts] - depth[contacts, None] * normals - com
            force, torque = np.split(wrenches[frame], 2)
            grip = minimum_normal_force(contact_points, normals, force, torque, friction)
            lower = minimum_normal_force(contact_points, normals, force, torque, .7 * friction)
            results.append({
                "frame": int(frame), "contact_samples": len(contacts),
                "minimum_compression_n": grip, "minimum_compression_low_friction_n": lower,
            })
    return {
        "model": "rigid-body inverse wrench and inscribed friction cones",
        "mass_kg": mass, "friction": friction, "low_friction": .7 * friction,
        "parameters_calibrated": False,
        "feasible": all(item["minimum_compression_n"] is not None for item in results),
        "low_friction_feasible": all(item["minimum_compression_low_friction_n"] is not None for item in results),
        "frames": results,
    }
