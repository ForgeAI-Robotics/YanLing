"""Select a synchronized opening with clearance for the falling object."""

import numpy as np

from .motion_constraints import minimum_jerk_phase


def opening_templates(grip, rest, frames, fps):
    """The four long fingers share the timing of each joint family."""
    t = np.arange(frames) / fps
    profiles = ([0, 0, 0], [.04, 0, 0], [.08, 0, 0], [0, .04, .07],
                [0, .08, .10], [.03, .01, 0], [.09, .09, .09], [.13, .13, .13],
                [.12, .07, .04], [.04, .11, .08])
    poses = []
    for profile in profiles:
        phase = np.stack([minimum_jerk_phase(t, onset, onset + .22) for onset in profile], axis=1)
        fingers = np.concatenate([np.tile(phase, (1, 4)), minimum_jerk_phase(t, 0, .18)[:, None].repeat(3, 1)], axis=1)
        poses.append((grip[None] + fingers[..., None] * (rest - grip)[None]).astype(np.float32))
    return np.asarray(poses)


def convex_planes(grasp):
    from scipy.spatial import ConvexHull

    with np.load(grasp / "collision_proxy.npz") as collision:
        return ConvexHull(collision["vertices"]).equations


def penetration_depths(points, planes):
    return (-(points @ planes[:, :3].T + planes[:, 3]).amax(-1)).clamp_min(0)


def opening_settle(times, start, detachment, offset):
    """Allow the loosening grip to settle slightly before the free fall."""
    return minimum_jerk_phase(times, start, detachment)[:, None] * np.asarray(offset)[None]


def choose_opening(body, params, body_angles, grasp, hand_ids, rotation, wrist_offset,
                   grip, rest, start, fps, preferred_offset=None):
    import torch

    from .runtime import array

    count = min(len(body_angles) - start, round(.54 * fps) + 1)
    candidates = opening_templates(grip, rest, count, fps)
    aa = np.tile(body_angles[start:start + count], (len(candidates), 1, 1))
    trans = np.tile(params["transl"][start:start + count], (len(candidates), 1))
    fingers = np.zeros((len(aa), 90), dtype=np.float32)
    fingers[:, 45:] = candidates.reshape(len(aa), 45)
    mesh, wrists = [], []
    beta = torch.as_tensor(params["betas"], device="cuda")
    with torch.no_grad():
        for lo in range(0, len(aa), 40):
            sl = slice(lo, lo + 40)
            values = torch.as_tensor(aa[sl], device="cuda")
            out = body(root_orient=values[:, 0], pose_body=values[:, 1:].reshape(-1, 63),
                       pose_hand=torch.as_tensor(fingers[sl], device="cuda"),
                       trans=torch.as_tensor(trans[sl], device="cuda"),
                       betas=beta.expand(len(values), -1))
            mesh.append(out.v[:, hand_ids])
            wrists.append(out.Jtr[:, 21])
    mesh = torch.cat(mesh).reshape(len(candidates), count, -1, 3)
    wrists = torch.cat(wrists)[:count]
    rot = torch.as_tensor(rotation[start:start + count], dtype=wrists.dtype, device="cuda")
    wrist_p = torch.as_tensor(wrist_offset, dtype=wrists.dtype, device="cuda")
    centers = wrists - rot @ wrist_p
    planes = torch.as_tensor(convex_planes(grasp), dtype=mesh.dtype, device="cuda")
    best = None
    times = np.arange(count) / fps
    offsets = [np.zeros(3)]
    for shift in (.008, .016):
        offsets.extend(shift * direction for direction in (*np.eye(3), *-np.eye(3)))
    if preferred_offset is not None:
        offsets.insert(0, np.asarray(preferred_offset))
    for offset_index, offset in enumerate(offsets):
        if best is not None and not best[0][0] and np.linalg.norm(offset) > best[0][1] + 1e-8:
            break
        for detachment in range(1, min(count, int(.30 * fps) + 1)):
            if 1.875 * np.linalg.norm(offset) * fps / detachment > .115:
                continue
            placement = centers.clone()
            placement[detachment:] = centers[detachment]
            dt = torch.arange(count - detachment, device="cuda") / fps
            placement[detachment:, 2] -= 4.905 * dt.square()
            settle = opening_settle(times, 0, detachment / fps, offset)
            placement += torch.as_tensor(settle, device="cuda", dtype=placement.dtype)
            attitude = torch.cat((rot[:detachment], rot[detachment:detachment + 1].expand(count - detachment, -1, -1)))
            points = (mesh - placement[None, :, None]) @ attitude
            depths = penetration_depths(points, planes)
            peaks = array(depths.amax(dim=(1, 2)))
            for i, depth in enumerate(peaks):
                valid = depth <= .0027
                key = (not valid, float(np.linalg.norm(offset) if valid else depth), abs(detachment / fps - .20), i)
                if best is None or key < best[0]:
                    best = key, i, detachment, float(depth), offset
        if preferred_offset is not None and offset_index == 0 and best is not None and not best[0][0]:
            break
    _, index, frame, depth, offset = best
    return candidates[index], start + frame, {
        "profile": index, "peak_hand_bottle_penetration_m": depth,
        "settling_offset_world_m": offset.tolist(),
    }
