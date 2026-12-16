"""Fit a cylindrical object to a coordinated hand pose in the palm frame."""

import numpy as np
from scipy.spatial.transform import Rotation

from .grasp_quality import (
    accepts_palm_wrap,
    body_contact_metrics,
    enclosure_metrics,
    palm_wrap_metrics,
)


def parallel_finger_pose(flex_axis, coupling, mcp=1.15, distal_scale=2.35, pip_fraction=.59, thumb_factor=1.):
    """Close the four long fingers around the same axis."""
    # The O6 follower arc is represented by two separate human phalanges.
    # This anatomical calibration defines the template before object fitting.
    mcp = np.broadcast_to(np.asarray(mcp), (4,))
    distal = distal_scale * mcp * np.mean(coupling)
    pose = np.empty((5, 3, 3), dtype=np.float32)
    pose[:4] = np.stack((mcp, pip_fraction * distal, (1 - pip_fraction) * distal), axis=1)[..., None] * flex_axis
    # Fixed opposing thumb in the SMPL-X right-hand joint frame.
    pose[4] = thumb_factor * np.asarray([[1.40, 0.0, 0.60], [-0.25, 0, 0.18], [0.30, 0.06, 0.07]])
    return pose.reshape(45)


def palmar_patch(vertices, chain, digit_weights, normal):
    """Find finger skin on the palmar side of its articulated centerline."""
    segments = np.diff(chain, axis=0)
    offsets = vertices[:, None] - chain[:-1]
    u = np.clip((offsets * segments).sum(-1) / (segments**2).sum(-1), 0, 1)
    closest = offsets - u[..., None] * segments
    nearest = closest[np.arange(len(vertices)), (closest**2).sum(-1).argmin(1)]
    return np.flatnonzero((digit_weights > 0.65) & ((nearest @ normal) > 0.0005))


def fit_parallel_grasp(hand, proxy, band, coupling, initial_wrist, iterations=480, *, axial_search=False,
                       mcp=1.15, distal_scale=2.35, pip_fraction=.59, thumb_factor=1.):
    import torch
    from pytorch3d.transforms import axis_angle_to_matrix
    from smplx.vertex_ids import vertex_ids

    device = hand.device
    contacts = torch.zeros(1, 5, dtype=torch.long, device=device)
    pads = [getattr(hand, name + "_contact_indices")
            for name in ("thumb", "index", "middle", "ring", "pinky")]
    tips = [vertex_ids["mano"][name] for name in ("thumb", "index", "middle", "ring", "pinky")]
    joint_ids = [[13, 14, 15], [1, 2, 3], [4, 5, 6], [10, 11, 12], [7, 8, 9]]
    pose = torch.zeros(1, 51, device=device)
    with torch.no_grad():
        hand.set_parameters(pose, contacts)
        neutral = hand.keypoints[0, joint_ids].cpu().numpy()
        palm_lateral = neutral[4, 0] - neutral[1, 0]
        palm_lateral /= np.linalg.norm(palm_lateral)
        # Select the flexion sign using the skin pads in the neutral hand.
        forward = (neutral[1:, -1] - neutral[1:, 0]).mean(0)
        normal = np.cross(forward, palm_lateral)
        pad_side = (np.stack([hand.vertices[0, ids].mean(0).cpu().numpy() for ids in pads[1:]])
                    - neutral[1:].mean(1)).mean(0)
        flex_axis = -palm_lateral if pad_side @ normal >= 0 else palm_lateral
        if pad_side @ normal < 0:
            normal = -normal
        normal /= np.linalg.norm(normal)
        neutral_vertices = hand.vertices[0].cpu().numpy()
        neutral_chains = np.concatenate((neutral, neutral_vertices[tips, None]), axis=1)
        skin_weights = hand.sbj_m.lbs_weights[hand.rhand_verts].cpu().numpy()
        wrist = hand.keypoints[0, 0].cpu().numpy()
        knuckles = neutral[1:, 0].mean(0)
        palm_forward = knuckles - wrist
        length = np.linalg.norm(palm_forward)
        along = (neutral_vertices - wrist) @ (palm_forward / length) / length
        across = np.abs((neutral_vertices - knuckles) @ palm_lateral)
        palm_band = ((along >= .22) & (along <= .93)
                     & (across <= .48 * np.linalg.norm(neutral[4, 0] - neutral[1, 0]))
                     & (skin_weights[:, 21] >= .30))
        depth = neutral_vertices @ normal
        palm_ids = np.flatnonzero(palm_band & (depth >= np.quantile(depth[palm_band], .58)))
        if len(palm_ids) < 3:
            raise ValueError("Unable to locate the palmar skin patch")
        for digit in range(1, 5):
            weighted = skin_weights[:, np.asarray(joint_ids[digit]) + 39].sum(1)
            patch = palmar_patch(neutral_vertices, neutral_chains[digit], weighted, normal)
            if len(patch) >= 3:
                pads[digit] = torch.as_tensor(patch, device=device)
        finger_pose = parallel_finger_pose(flex_axis, coupling, mcp, distal_scale, pip_fraction, thumb_factor)
        pose[0, 6:] = torch.as_tensor(finger_pose, device=device)
        hand.set_parameters(pose, contacts)
    vertices = hand.vertices.detach()[0]
    patch_ids = [ids.cpu().numpy() for ids in pads]
    chains = torch.cat((hand.keypoints[:, joint_ids], hand.vertices[:, tips, None]), dim=2)[0]
    chains = chains.cpu().numpy()
    centers = torch.stack([vertices[ids].mean(0) for ids in pads]).cpu().numpy()
    axis, low, high = band
    # Generate rigid registrations around the sidewall in both axis directions.
    seed_rotations = [initial_wrist.T]
    previous = seed_rotations[0] @ axis
    forward /= np.linalg.norm(forward)
    normal /= np.linalg.norm(normal)
    for vector in (palm_lateral, forward, normal, palm_lateral + forward, palm_lateral - forward):
        for sign in (-1, 1):
            direction = sign * vector / np.linalg.norm(vector)
            change, _ = Rotation.align_vectors(direction, previous)
            seed_rotations.append(change.as_matrix() @ seed_rotations[0])
    palm_center = vertices[palm_ids].mean(0).cpu().numpy()
    middle = .5 * (palm_center + centers[1:].mean(0))
    axial = proxy.vertices @ axis
    radius = np.linalg.norm(proxy.vertices - axial[:, None] * axis, axis=1).max()
    tangent_center = palm_center + (radius - .001) * normal
    initial = []
    for rotation in seed_rotations:
        direction = rotation @ axis
        axial_origin = direction * (low + high) / 2
        for offset in (-.018, 0., .018):
            center = tangent_center if axial_search else middle
            center = center - axial_origin + offset * palm_lateral
            axial_offsets = (-.020, 0., .020) if axial_search else (0.,)
            for along in axial_offsets:
                initial.append(np.r_[center + along * direction, Rotation.from_matrix(rotation).as_rotvec()])
    initial = torch.as_tensor(np.asarray(initial), device=device, dtype=torch.float32)
    position = torch.nn.Parameter(initial[:, :3].clone())
    orientation = torch.nn.Parameter(initial[:, 3:].clone())
    optimizer = torch.optim.Adam([{"params": position, "lr": 0.0015},
                                  {"params": orientation, "lr": 0.014}])
    normals = torch.as_tensor(proxy.face_normals.copy(), device=device, dtype=torch.float32)
    planes = torch.as_tensor(proxy.triangles[:, 0].copy(), device=device, dtype=torch.float32)
    bias = -(normals * planes).sum(-1)
    axis_tensor = torch.as_tensor(axis, device=device, dtype=torch.float32)
    palm_patch = torch.as_tensor(palm_ids, device=device)
    best = None
    for step in range(iterations + 1):
        rotation = axis_angle_to_matrix(orientation)
        local = (vertices[None] - position[:, None]) @ rotation
        sdf = (local @ normals.T + bias).amax(-1)
        height = local @ axis_tensor
        margin = min(0.004, 0.1 * (high - low)) if axial_search else 0.
        axial_error = (low + margin - height).relu() + (height - high + margin).relu()
        sidewall = torch.stack([
            (sdf[:, ids].square() + axial_error[:, ids].square()).clamp_min(1e-12).sqrt()
            .topk(3, largest=False).values.mean(-1)
            for ids in pads
        ], dim=-1)
        fit = .02 * (sidewall[:, 0] - .006).relu().square()
        palm_error = (sdf[:, palm_patch].square() + axial_error[:, palm_patch].square()).topk(
            5 if len(palm_ids) >= 5 else 3, largest=False,
        ).values.mean(-1)
        fit += 4 * palm_error
        axial_center = height[:, palm_patch].mean(1)
        fit += .9 * (axial_center - (low + high) / 2).square()
        fit += .30 * sidewall[:, 1:].square().sum(-1)
        # Select several skin vertices for each opposing support patch.
        radial = local - height[..., None] * axis_tensor
        radial = torch.nn.functional.normalize(radial, dim=-1)
        palm_weights = torch.exp(-(sdf[:, palm_patch].square() + axial_error[:, palm_patch].square())
                                 / .004**2)
        palm_support = torch.nn.functional.normalize(
            (palm_weights[..., None] * radial[:, palm_patch]).sum(1), dim=-1,
        )
        opposition = (radial * palm_support[:, None]).sum(-1)
        vertex_cost = ((sdf.abs() - .001).relu().square() + axial_error.square()
                       + .0003 * (opposition + .40).relu().square())
        digit_costs = torch.stack([vertex_cost[:, ids].topk(3, largest=False).values.mean(1)
                                   for ids in pads[1:]], dim=1)
        fit += 4 * digit_costs.topk(2, largest=False).values.sum(1)
        penetration = (-sdf - 0.0016).relu()
        depth_cost = penetration.square().sum(-1)
        excessive_depth = (-sdf.amin(-1) - .0028).relu().square()
        depth_cost += 40 * excessive_depth
        loss = fit + (.08 + 5 * (step / iterations) ** 2) * depth_cost
        if step % 10 == 0 or step == iterations:
            transforms = torch.cat((position, orientation), dim=1).detach().cpu().numpy()
            points_array, distances_array = local.detach().cpu().numpy(), sdf.detach().cpu().numpy()
            for i, value in enumerate((fit + 8 * depth_cost).detach().cpu().tolist()):
                points = points_array[i]
                distances = distances_array[i]
                gaps = [np.sort(np.abs(distances[ids]))[:3].mean() for ids in patch_ids]
                enclosure = enclosure_metrics(chains, gaps, max(0.0, -float(distances.min())))
                side = body_contact_metrics([points[ids] for ids in patch_ids],
                                            [distances[ids] for ids in patch_ids], band)
                wrap_patches = [palm_ids, *patch_ids[1:]]
                wrap = palm_wrap_metrics([points[ids] for ids in wrap_patches],
                                         [distances[ids] for ids in wrap_patches], band)
                enclosure["palm_wrap"] = wrap
                enclosure["accepted"] = accepts_palm_wrap(enclosure, wrap)
                key = (not enclosure["accepted"], -min(wrap["opposed_long_finger_count"], 2), value)
                if best is None or key < best[0]:
                    best = (key, transforms[i], enclosure, side, i)
        if step < iterations:
            optimizer.zero_grad()
            loss.sum().backward()
            optimizer.step()
    _, placement, enclosure, side, index = best
    inverse = Rotation.from_rotvec(placement[3:]).inv()
    enclosure.update(
        bottle_body_contact=side, digit_surface_indices=[ids.cpu().tolist() for ids in pads],
        palm_surface_indices=palm_ids.tolist(), palm_normal_in_wrist=normal.tolist(),
        method="fixed parallel finger template with object-only rigid registration",
        fixed_finger_articulation=True, optimized_parameters=["object_translation", "object_rotation"],
        long_finger_flexion_rad=np.broadcast_to(np.asarray(mcp), (4,)).tolist(),
        shared_distal_flexion_scale=distal_scale, proximal_fraction=pip_fraction, thumb_flexion_scale=thumb_factor,
        object_position_in_wrist_m=placement[:3].tolist(),
        object_rotation_in_wrist_axis_angle=placement[3:].tolist(),
        objective=best[0][-1], selected_pose_seed=index, pose_seeds=len(initial),
        iterations=iterations,
        fixed_digit_pad_centers_in_wrist_m=centers.tolist(),
    )
    return np.r_[-inverse.apply(placement[:3]), inverse.as_rotvec(), finger_pose], enclosure
