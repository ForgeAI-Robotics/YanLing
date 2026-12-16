"""Geometry-based enclosure checks; surface proximity alone is not a grasp."""

import numpy as np

from ..settings import ROOT


def bottle_body_band(vertices):
    """Find the broad sidewall between the base and the narrower shoulder/neck."""
    from .planning import insertion_geometry

    axis, _ = insertion_geometry(vertices)
    if axis is None:
        raise ValueError("Bottle geometry has no identifiable longitudinal axis")
    height = vertices @ axis
    radius = np.linalg.norm(vertices - height[:, None] * axis, axis=-1)
    # Trim the end faces even on straight-sided containers with no neck.
    trim = 0.12 * np.ptp(height)
    wide = height[radius >= 0.8 * radius.max()]
    lower = max(wide.min(), height.min() + trim)
    upper = min(wide.max(), height.max() - trim)
    if lower >= upper:
        raise ValueError("Bottle geometry has no broad sidewall within its ends")
    return axis, float(lower), float(upper)


def body_contact_metrics(pads, signed_distances, band):
    """Check the actual thumb and finger surface patches in the object frame."""
    axis, lower, upper = band
    gaps = []
    for points, distances in zip(pads, signed_distances, strict=True):
        height = points @ axis
        inside = (height >= lower) & (height <= upper)
        near = np.sort(np.abs(distances[inside]))[:3]
        gaps.append(float(near.mean()) if len(near) == 3 else None)
    touches = [gap is not None and gap <= 0.005 for gap in gaps]
    return {"sidewall_digit_gaps_m": gaps, "thumb_on_sidewall": touches[0],
            "long_fingers_on_sidewall": sum(touches[1:]),
            "accepted": touches[0] and sum(touches[1:]) >= 2}


def palm_wrap_metrics(pads, distances, band):
    """Require a supporting palm patch and opposing long-digit contact."""
    axis, low, high = band
    directions, gaps = [], []
    for points, signed in zip(pads, distances, strict=True):
        height = points @ axis
        on_wall = np.flatnonzero((height >= low) & (height <= high))
        near = np.abs(signed[on_wall])
        gaps.append(float(np.sort(near)[:3].mean()) if len(near) >= 3 else None)
        close = on_wall[near <= .005]
        radial = points[close] - height[close, None] * axis
        radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-8)
        directions.append((radial, np.exp(-np.square(signed[close] / .004))))
    palm, weights = directions[0]
    palm_normal = (weights[:, None] * palm).sum(0)
    palm_normal /= max(np.linalg.norm(palm_normal), 1e-8)
    cosines = []
    for radial, weights in directions[1:]:
        # Score the side actually supported by the skin. Multiple nearby
        # vertices must contribute to an opposing patch.
        if len(radial) < 3:
            cosines.append(0.)
            continue
        alignment = radial @ palm_normal
        opposing = np.argsort(alignment + (1 - weights))[:3]
        cosines.append(float(np.average(alignment[opposing], weights=weights[opposing] + 1e-12)))
    supports = sorted(
        cosine for gap, cosine in zip(gaps[1:], cosines, strict=True)
        if gap is not None and gap <= .005 and cosine < 0
    )
    opposed = len(supports) >= 2 and supports[0] <= -.4 and sum(supports[:2]) / 2 <= -.25
    return {
        "palm_sidewall_gap_m": gaps[0],
        "long_finger_sidewall_gaps_m": gaps[1:],
        "long_finger_palm_radial_cosines": cosines,
        "opposed_long_finger_count": len(supports),
        "accepted": len(palm) >= 3 and opposed,
    }


def accepts_palm_wrap(enclosure, wrap):
    # The broad cylinder opens the hand more than a compact-object grasp.
    # Opposing sidewall support is the closure criterion.
    return (
        wrap["accepted"] and enclosure["max_penetration_m"] <= .003
        and enclosure["max_four_finger_extension_ratio"] <= .90
    )


def o6_flexion_coupling(robot_xml=None):
    """Read the four long-finger bend couplings in SMPL-X pose order."""
    import json
    from xml.etree import ElementTree as ET

    if robot_xml is None:
        robot_xml = ROOT / json.loads((ROOT / "config/video2sim.json").read_text())["robot"]
    equalities = ET.parse(robot_xml).findall("equality/joint")
    by_follower = {pair.get("joint1"): pair for pair in equalities}
    coefficients = []
    for digit in ("index", "middle", "pinky", "ring"):
        prefix = f"right_o6_{digit}"
        pair = by_follower[prefix + "_dip"]
        curve = np.fromstring(pair.get("polycoef"), sep=" ")
        if (pair.get("joint2") != prefix + "_mcp_pitch" or len(curve) != 5
                or not np.isclose(curve[[0, 2, 3, 4]], 0).all() or curve[1] <= 0):
            raise ValueError(f"Expected linear O6 flexion follower for {digit}")
        coefficients.append(float(curve[1]))
    return coefficients


def enclosure_metrics(chains, surface_gaps, penetration):
    """Five MCP/PIP/DIP/tip chains, ordered thumb/index/middle/ring/little."""
    chains = np.asarray(chains)
    length = np.linalg.norm(np.diff(chains, axis=-2), axis=-1).sum(-1)
    chord = np.linalg.norm(chains[..., -1, :] - chains[..., 0, :], axis=-1)
    ratios = chord / np.maximum(length, 1e-8)
    gaps = np.asarray(surface_gaps)
    # A compact power grasp wraps all four fingers and opposes the thumb.
    return {
        "finger_extension_ratio": ratios.tolist(),
        "max_four_finger_extension_ratio": float(ratios[..., 1:].max()),
        "digit_surface_gap_m": gaps.tolist(),
        "contact_digits_within_5mm": int((gaps <= 0.005).sum()),
        "thumb_contact": bool(gaps[0] <= 0.005),
        "max_penetration_m": float(penetration),
        "accepted": bool(
            ratios[1:].max() <= 0.72
            and gaps[0] <= 0.005
            and (gaps <= 0.005).sum() >= 3
            and penetration <= 0.003
        ),
    }


def refine_enclosure(hand, pose, proxy, iterations=1200):
    """Refine one HOIfHLI proposal using wrap, multi-digit contact and nonpenetration."""
    import torch
    from smplx.vertex_ids import vertex_ids

    device = hand.device
    original = torch.as_tensor(pose, device=device, dtype=torch.float32).reshape(1, 51)
    parameter = torch.nn.Parameter(original.clone())
    optimizer = torch.optim.Adam([parameter], lr=0.008)
    normals = torch.tensor(proxy.face_normals.copy(), device=device, dtype=torch.float32)
    planes = torch.tensor(proxy.triangles[:, 0].copy(), device=device, dtype=torch.float32)
    bias = -(normals * planes).sum(-1)
    tips = [vertex_ids["mano"][name] for name in ("thumb", "index", "middle", "ring", "pinky")]
    joint_ids = [[13, 14, 15], [1, 2, 3], [4, 5, 6], [10, 11, 12], [7, 8, 9]]
    pads = [
        getattr(hand, name + "_contact_indices")
        for name in ("thumb", "index", "middle", "ring", "pinky")
    ]
    contacts = torch.zeros(1, 5, dtype=torch.long, device=device)
    best = None
    for step in range(iterations + 1):
        hand.set_parameters(parameter, contacts)
        chains = torch.cat((hand.keypoints[:, joint_ids], hand.vertices[:, tips, None]), dim=2)
        length = (chains[:, :, 1:] - chains[:, :, :-1]).norm(dim=-1).sum(-1)
        ratio = (chains[:, :, -1] - chains[:, :, 0]).norm(dim=-1) / length.clamp_min(1e-8)
        sdf = (hand.vertices @ normals.T + bias).amax(-1)
        gaps = torch.stack(
            [sdf[:, ids].abs().topk(3, largest=False).values.mean(-1) for ids in pads], -1
        )
        penetration = (-sdf).clamp_min(0)
        loss = (
            8000 * gaps.square().mean()
            + 40000 * (penetration - 0.0005).clamp_min(0).square().sum()
            + 30 * (ratio[:, 1:] - 0.55).clamp_min(0).square().mean()
            + 0.01 * (parameter[:, 6:] - original[:, 6:]).square().mean()
            + 3 * (parameter[:, :3] - original[:, :3]).square().sum()
        )
        score = float(loss.detach())
        if best is None or score < best[0]:
            best = (score, parameter.detach().clone())
        if step == iterations:
            break
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            parameter[:, 3:6] = original[:, 3:6]
            parameter[:, :3].clamp_(original[:, :3] - 0.08, original[:, :3] + 0.08)
            parameter[:, 6:].clamp_(-2.2, 2.2)
    hand.set_parameters(best[1], contacts)
    chains = torch.cat((hand.keypoints[:, joint_ids], hand.vertices[:, tips, None]), dim=2)
    sdf = (hand.vertices @ normals.T + bias).amax(-1)
    gaps = torch.stack(
        [sdf[:, ids].abs().topk(3, largest=False).values.mean(-1) for ids in pads], -1
    )
    report = enclosure_metrics(
        chains[0].detach().cpu().numpy(),
        gaps[0].detach().cpu().numpy(),
        float((-sdf).clamp_min(0).max()),
    )
    report["digit_surface_indices"] = [ids.cpu().tolist() for ids in pads]
    report.update(
        method="multi-digit enclosure refinement of HOIfHLI proposal",
        iterations=iterations,
        objective=best[0],
    )
    return best[1][0].detach().cpu().numpy(), report


def fit_carried_mesh(local_vertices, proxy_vertices, proxy_faces):
    """Remove pose-dependent skin overlap with a bounded object-frame translation."""
    import torch
    import trimesh
    from scipy.ndimage import gaussian_filter1d

    proxy = trimesh.Trimesh(proxy_vertices, proxy_faces, process=False)
    normals = torch.as_tensor(proxy.face_normals.copy(), device="cuda", dtype=torch.float32)
    plane_points = torch.as_tensor(proxy.triangles[:, 0].copy(), device="cuda", dtype=torch.float32)
    bias = -(normals * plane_points).sum(-1)
    offsets = []
    with torch.no_grad():
        for vertices in np.array_split(local_vertices, max(1, (len(local_vertices) + 11) // 12)):
            points = torch.as_tensor(vertices, device="cuda", dtype=torch.float32)
            shift = torch.zeros_like(points[:, 0])
            rows = torch.arange(len(points), device=points.device)
            for _ in range(8):
                signed, face = ((points - shift[:, None]) @ normals.T + bias).max(-1)
                closest = signed.argmin(-1)
                excess = (-signed[rows, closest] - 0.0018).clamp(0, 0.0025)
                shift -= normals[face[rows, closest]] * excess[:, None]
                scale = (0.0035 / shift.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp(max=1)
                shift *= scale
            offsets.append(shift.cpu().numpy())
    return gaussian_filter1d(np.concatenate(offsets), sigma=0.7, axis=0, mode="nearest")
