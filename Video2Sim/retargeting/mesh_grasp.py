"""Contact-conditioned O6 calibration for observed tabletop pick-and-return motions."""

import itertools

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .contact_regions import collision_ids, pad_distances, surface_id
from .grasp import DIGITS


def resolve_profile(settings):
    """Default to automatic placement, retaining numeric overrides from older runs."""
    profile = settings.get("upright_mesh_grasp", True)
    if profile is False or profile is None:
        return None
    if profile is True:
        profile = {}
    if not isinstance(profile, dict):
        raise TypeError("upright_mesh_grasp requires a boolean or calibration settings")
    return {"yaw_rad": -0.06, "pitch_rad": None, **profile}


def _motors(m, side):
    names = ["thumb_cmc_yaw", "thumb_cmc_pitch"] + [f"{digit}_mcp_pitch" for digit in DIGITS[1:]]
    return np.array([m.joint(f"{side}_o6_{name}").id for name in names])


def _couple(m, q, motors, values):
    import mujoco as mj

    q[..., m.jnt_qposadr[motors]] = values
    for i in range(m.neq):
        driver = m.eq_obj2id[i]
        if m.eq_type[i] == mj.mjtEq.mjEQ_JOINT and driver in motors:
            q[..., m.jnt_qposadr[m.eq_obj1id[i]]] = np.polynomial.polynomial.polyval(
                q[..., m.jnt_qposadr[driver]], m.eq_data[i, :5]
            )


def _grip(m, pose, side, geom, addr, nominal, preload, pitch):
    """Fit opposing pads on the collision hull in the wrist frame, in metres."""
    import mujoco as mj

    d = mj.MjData(m)
    motors = _motors(m, side)
    hand = m.body(side + "_o6_hand_base_link").id
    d.qpos[:] = pose
    mj.mj_forward(m, d)
    palm = d.xpos[hand].copy()
    axes = d.xmat[hand].reshape(3, 3).copy()
    basis = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    if side == "right":
        mirror = np.diag([1, -1, 1])
        basis = mirror @ basis @ mirror
    basis = Rotation.from_euler("y", pitch).as_matrix() @ basis
    d.qpos[addr + 3 : addr + 7] = Rotation.from_matrix(axes @ basis.T).as_quat(scalar_first=True)
    groups = [m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)]
    fingers = [
        g for g, name in enumerate(groups) if name.startswith(side + "_o6_") and m.geom_contype[g]
    ]
    pads = [
        next(i for i, g in enumerate(fingers) if groups[g].endswith(digit + "_distal"))
        for digit in DIGITS
    ]
    palm_geom = next(i for i, g in enumerate(fingers) if m.geom_bodyid[g] == hand)
    # Warm start in O6 motor order followed by the object center in palm space.
    seed = np.r_[1.21, 0.21, 1.00, 1.04, 0.98, 0.85, 0.039, 0.0, 0.084]

    parts = collision_ids(m, m.geom_bodyid[geom])

    def residual(x):
        _couple(m, d.qpos, motors, x[:6])
        d.qpos[addr : addr + 3] = palm + axes @ x[6:]
        mj.mj_fwdPosition(m, d)
        gaps = pad_distances(m, d, fingers, parts, 0.08)
        for ct in d.contact:
            if ct.geom1 in parts or ct.geom2 in parts:
                other = ct.geom1 if ct.geom2 in parts else ct.geom2
                if other in fingers:
                    j = fingers.index(other)
                    gaps[j] = min(gaps[j], ct.dist)
        return np.r_[
            gaps[pads] + preload,
            gaps[palm_geom] + 0.5 * preload,
            3 * np.minimum(0.0, gaps + preload * 1.2),
            0.001 * (x[:6] - nominal),
            0.08 * (x[6:] - seed[6:]),
            0.002 * (x[0] - seed[0]),
        ]

    bounds = m.jnt_range[motors]
    fit = least_squares(
        residual,
        seed,
        bounds=(np.r_[bounds[:, 0], 0.03, -0.009, 0.07], np.r_[bounds[:, 1], 0.06, 0.009, 0.106]),
        diff_step=0.0003,
        max_nfev=55,
    )
    return fit.x, basis, residual(fit.x)


def _mesh_offsets(m, pose, geom):
    """Express mesh vertices relative to the geom centre along world axes."""
    import mujoco as mj

    d = mj.MjData(m)
    d.qpos[:] = pose
    mj.mj_fwdPosition(m, d)
    mesh = m.geom_dataid[geom]
    start = m.mesh_vertadr[mesh]
    vertices = m.mesh_vert[start : start + m.mesh_vertnum[mesh]]
    return vertices @ d.geom_xmat[geom].reshape(3, 3).T


def _overhand_shape(m, pose, geom):
    x, y, z = np.ptp(_mesh_offsets(m, pose, geom), axis=0)
    return bool(0.025 <= x <= 0.045 and 0.065 <= y <= 0.105 and 0.04 <= z <= 0.065)


def _flat_mesh(m, pose, geom):
    """Estimate the horizontal long axis of a low resting mesh in world coordinates."""
    xyz = _mesh_offsets(m, pose, geom)
    if not 0.022 <= np.ptp(xyz[:, 2]) <= 0.038:
        return None
    axes = np.linalg.eigh(np.cov(xyz[:, :2].T))[1]
    width, length = np.ptp(xyz[:, :2] @ axes, axis=0)
    if not (0.025 <= width <= 0.06 and 0.073 <= length <= 0.185):
        return None
    angle = np.arctan2(axes[1, 1], axes[0, 1])
    return float((angle + np.pi / 2) % np.pi - np.pi / 2), float(length)


def _settle(m, pose, addr, support):
    """Find a stable initial support pose before planning a pinch on a tapered hull."""
    from copy import copy

    import mujoco as mj

    from ..simulation.tabletop import configure_support

    model = copy(m)
    configure_support(model, support)
    model.opt.timestep = 1 / 1200
    d = mj.MjData(model)
    initial = pose.copy()
    # Keep the robot away from the tabletop during this object-only preparation.
    root = model.body_jntadr[model.body("pelvis").id]
    if root < 0 or model.jnt_type[root] != mj.mjtJoint.mjJNT_FREE:
        raise ValueError("Expected a floating G1 pelvis")
    initial[model.jnt_qposadr[root]] -= 3.0
    joint = int(np.flatnonzero(model.jnt_qposadr == addr)[0])
    dof = model.jnt_dofadr[joint]
    d.qpos[:] = initial
    for _ in range(600):
        mj.mj_step(model, d)
        d.qpos[:addr] = initial[:addr]
        d.qvel[:dof] = 0
    state = d.qpos[addr : addr + 7].copy()
    if np.linalg.norm(state[:3] - pose[addr : addr + 3]) > 0.01:
        raise ValueError("No nearby stable support pose for the mesh")
    # Offset most of the 50 micrometre seating correction for this pre-settled pose.
    state[2] += 0.000045
    return state


def _pinch(m, pose, side, geom, addr, rotation, *, offset=None, preload=0.0018):
    """Register the mesh between opposing distal pads and fit the coupled O6 joints."""
    import mujoco as mj

    fingers = [m.body(f"{side}_o6_{digit}_distal").id for digit in DIGITS]
    pads = [int(np.flatnonzero((m.geom_bodyid == b) & (m.geom_contype != 0))[0]) for b in fingers]
    d = mj.MjData(m)
    d.qpos[:] = pose
    mj.mj_fwdPosition(m, d)
    xy = 0.5 * (d.geom_xpos[pads[0], :2] + d.geom_xpos[pads[1:], :2].mean(axis=0))
    hand = m.body(side + "_o6_hand_base_link").id
    motors = _motors(m, side)
    # O6 nominal horizontal reach and vertical clearance in the approach frame.
    if offset is None:
        offset = rotation.T @ np.array([0.102, 0, -0.079])
    axes = d.xmat[hand].reshape(3, 3)
    d.qpos[addr : addr + 3] = d.xpos[hand] + axes @ offset
    obj = Rotation.from_quat(pose[addr + 3 : addr + 7], scalar_first=True)
    orientation = Rotation.from_matrix(axes @ rotation.T) * obj
    d.qpos[addr + 3 : addr + 7] = orientation.as_quat(scalar_first=True)
    seed = np.array([1.26, 0.32, 0.59, 0.57, 0.50, 0.43])

    parts = collision_ids(m, m.geom_bodyid[geom])

    def residual(values):
        _couple(m, d.qpos, motors, values)
        mj.mj_fwdPosition(m, d)
        gaps = pad_distances(m, d, pads, parts, 0.05)
        for ct in d.contact:
            if ct.geom1 in parts or ct.geom2 in parts:
                other = ct.geom1 if ct.geom2 in parts else ct.geom2
                if other in pads:
                    j = pads.index(other)
                    gaps[j] = min(gaps[j], ct.dist)
        return np.r_[gaps + preload, 0.02 * (values[0] - seed[0]), 0.001 * (values - seed)]

    fit = least_squares(residual, seed, bounds=m.jnt_range[motors].T, diff_step=1e-4, max_nfev=32)
    errors = residual(fit.x)[:5]
    if np.max(np.abs(errors)) > 0.001:
        raise ValueError("Unable to fit opposing O6 pads to the transverse mesh")
    return xy, np.r_[fit.x, offset], errors


def _follow(m, q, side, positions, rotations):
    """Damped whole-chain IK, preserving the UMR prior in the null space."""
    import mujoco as mj

    d = mj.MjData(m)
    hand = m.body(side + "_o6_hand_base_link").id
    joints = [
        j
        for j in range(m.njnt)
        if m.joint(j).name.startswith(
            ("waist_", side + "_shoulder_", side + "_elbow_", side + "_wrist_")
        )
    ]
    adr = m.jnt_qposadr[joints]
    dofs = m.jnt_dofadr[joints]
    low, high = m.jnt_range[joints].T
    prior = q[:, adr].copy()
    jac = np.zeros((6, m.nv))
    scale = np.where(np.array([m.joint(j).name.startswith("waist_") for j in joints]), 0.16, 1.0)
    scale[-3:] = [0.74, 0.36, 0.82]
    for sweep in range(3):
        if sweep:
            q[:, adr] = gaussian_filter1d(q[:, adr], 2.5, axis=0)
        for i, row in enumerate(q):
            d.qpos[:] = row
            seed = row[adr].copy() if sweep else prior[i]
            if not sweep and i:
                seed = 0.87 * q[i - 1, adr] + 0.13 * prior[i]
                d.qpos[adr] = seed
            for _ in range(16 if not sweep else 6):
                mj.mj_kinematics(m, d)
                mj.mj_comPos(m, d)
                err = np.r_[
                    positions[i] - d.xpos[hand],
                    0.16
                    * Rotation.from_matrix(rotations[i] @ d.xmat[hand].reshape(3, 3).T).as_rotvec(),
                ]
                if np.linalg.norm(err) < 1e-5:
                    break
                mj.mj_jacBody(m, d, jac[:3], jac[3:], hand)
                J = jac[:, dofs] * scale
                J[3:] *= 0.16
                delta = (seed - d.qpos[adr]) / scale
                free = (d.qpos[adr] > low + 1e-5) & (d.qpos[adr] < high - 1e-5)
                for k in range(2):
                    step = delta + J.T @ np.linalg.solve(
                        J @ J.T + 0.000008 * np.eye(6), err - J @ delta
                    )
                    if k or np.all(free):
                        break
                    J[
                        :,
                        ((step > 0) & (d.qpos[adr] >= high - 1e-5))
                        | ((step < 0) & (d.qpos[adr] <= low + 1e-5)),
                    ] = 0
                d.qpos[adr] = np.clip(d.qpos[adr] + np.clip(step * scale, -0.2, 0.2), low, high)
            row[adr] = d.qpos[adr]
    q[:, adr] = gaussian_filter1d(q[:, adr], 1.0, axis=0)


def _ramp(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def _hand_path(m, q, side="left"):
    """Estimate the grasp centre from the retargeted O6 wrist, before contact IK."""
    import mujoco as mj

    hand = m.body(side + "_o6_hand_base_link").id
    data = mj.MjData(m)
    points = []
    for row in q:
        data.qpos[:] = row
        mj.mj_kinematics(m, data)
        points.append(data.xpos[hand] + data.xmat[hand].reshape(3, 3) @ [0.04, 0, 0.084])
    return np.array(points)


def _excursion(points, times, event):
    """Remove linear drift between pickup and return on the observed clock."""
    window = slice(event["start_frame"], event["end_frame"])
    t = times[window]
    phase = (t - t[0]) / (t[-1] - t[0])
    z = points[window, 2]
    return phase, z - (z[0] + phase * (z[-1] - z[0]))


def _placement(m, q, events, points, addr, settings, pinch_xy=None):
    """Register once within the standing arm workspace. Check actual table contact."""
    import mujoco as mj

    start = events[0]["start_frame"]
    target = q[0, addr : addr + 3].copy()
    if "shift_x_m" in settings:
        target[0] += float(settings["shift_x_m"])
    elif pinch_xy is not None:
        target[:2] = pinch_xy
    else:
        pelvis = q[start, :2]
        sign = 1 if events[0]["effector"] == "left_hand" else -1
        direction = np.array([1, sign])
        delta = (points[start, :2] - pelvis) * direction
        target[:2] = pelvis + direction * np.clip(delta, [0.345, 0.12], [0.42, 0.235])
    if not np.isfinite(target).all() or (
        "shift_x_m" in settings and np.linalg.norm(target[:2] - q[0, addr : addr + 2]) > 0.18
    ):
        raise ValueError("Tabletop placement exceeds local search range")
    # Seat the mesh by 50 micrometres to resolve round-off at a tangent surface.
    target[2] -= 0.00005
    data = mj.MjData(m)
    data.qpos[:] = q[0]
    data.qpos[addr : addr + 3] = target
    mj.mj_forward(m, data)
    obj = events[0]["target_body"]
    support = events[-1].get("tabletop_support")
    if support is None:
        support = events[-1]["tabletop_release"]["destination"]
    table = m.body("object_" + support).id
    for ct in data.contact:
        a, b = m.geom_bodyid[ct.geom]
        if (
            obj in (a, b)
            and m.body_rootid[b if a == obj else a] == table
            and -0.001 <= ct.dist <= 0
            and abs(ct.frame[2]) > 0.95
        ):
            return target
    raise ValueError("No shallow tabletop support at the proposed grasp")


def _solve(m, source, times, events, settings, supports):
    """Plan the hand from RGB event timing, wrist motion and first-frame geometry."""
    q = source.copy()
    start = events[0]["start_frame"]
    stop = events[-1]["end_frame"] - 1
    side = events[0]["effector"].split("_")[0]
    body = events[0]["target_body"]
    addr = m.jnt_qposadr[m.body_jntadr[m.body_weldid[body]]]
    # Discard the proposed object's later poses before fitting even the stance.
    q[:, addr : addr + 7] = source[0, addr : addr + 7]
    try:
        q = _stance(m, q.copy(), supports)
        extra_flexion = 0.0
    except ValueError:
        # A near-straight knee may prevent a level sole. Retry once with a
        # 12 mm lower pelvis, preserving the original ankle and hand evidence.
        extra_flexion = 0.012
        q[:, 2] -= extra_flexion
        q = _stance(m, q, supports)
    points = _hand_path(m, q, side)
    geom = surface_id(m, body)
    # A flatter wrist and higher grasp keep the little finger clear on short meshes.
    pinch = events[-1].get("overhand_pinch", False)
    approach = settings.get("approach", "observed")
    if approach not in ("observed", "overhand", "lateral"):
        raise ValueError("Invalid mesh approach")
    preload = float(settings.get("preload", 0.002))
    if not 0 < preload <= 0.003:
        raise ValueError("Invalid mesh preload")
    patch = None
    region = settings.get("region")
    if region is not None:
        from .contact_regions import align_pair, proposals

        initial, vertices, pairs = proposals(
            m, q[0], geom, addr, events[0], alternative=settings.get("alternative", False)
        )
        if type(region) is not int or region < 0 or region >= len(pairs):
            raise ValueError("No opposing surface pair for this region")
        pair = pairs[region]
        q[:, addr : addr + 7], vertices, offset = align_pair(
            initial, vertices, pair, settings.get("reverse", False)
        )
        count = settings.get("finger_count", 2)
        if type(count) is not int or not 1 <= count <= 4:
            raise ValueError("Invalid number of opposing fingers")
        patch = (offset, pair["width"], count)
        pinch = True
    elif approach in ("overhand", "lateral"):
        from .contact_search import register

        q[:, addr : addr + 7], vertices = register(
            m, q[0], geom, addr, settings.get("reverse", False), settings.get("alternative", False)
        )
        pinch = approach == "overhand"
    flat = _flat_mesh(m, q[0], geom) if pinch and approach == "observed" else None
    short = not pinch and m.geom_size[geom, 2] < 0.045
    yaw = float(settings["yaw_rad"])
    pitch = settings["pitch_rad"]
    default_pitch = 0.30 if pinch else (0.05 if short else 0.25)
    if flat:
        default_pitch = 0.27
    elif side == "right" and not pinch and m.geom_size[geom, 2] > 0.055:
        default_pitch = 0.28
    pitch = default_pitch if pitch is None else float(pitch)
    if not (abs(yaw) <= 0.55 and 0 <= pitch <= 0.5):
        raise ValueError("Tabletop wrist angles exceed the supported range")
    motors = _motors(m, side)
    if side == "right":
        yaw = -yaw
    obs = q[:, m.jnt_qposadr[motors]]
    pinch_xy = None
    if approach == "overhand":
        from .contact_search import fit_pinch

        yaw = 0.0
        fit, rotation, residual = fit_pinch(
            m,
            q[start],
            side,
            geom,
            addr,
            vertices,
            pitch,
            preload,
            deep=settings.get("deep", False),
            balanced=settings.get("balanced", False),
            patch=patch,
        )
    elif flat:
        angle, length = flat
        long = length > 0.12
        if long:
            rest = _settle(m, source[0], addr, events[-1]["tabletop_support"])
            q[:, addr + 2 : addr + 7] = rest[2:]
        yaw = 0.0 if long else (-np.pi / 2 if side == "left" else np.pi / 2)
        turn = Rotation.from_euler("z", yaw - angle + np.pi / 2 + (np.pi if side == "left" else 0))
        obj = Rotation.from_quat(q[0, addr + 3 : addr + 7], scalar_first=True)
        q[:, addr + 3 : addr + 7] = (turn * obj).as_quat(scalar_first=True)
        wrist = Rotation.from_euler("y", np.pi / 2 + pitch)
        rotation = (Rotation.from_euler("z", yaw) * wrist).as_matrix()
        depth = 0.080 if long else 0.087
        offset = wrist.inv().apply([0.102, 0, -depth])
        pinch_xy, fit, residual = _pinch(
            m, q[start], side, geom, addr, rotation, offset=offset, preload=0.002
        )
        direction = np.array([1, 1 if side == "left" else -1])
        delta = (pinch_xy - q[start, :2]) * direction
        pinch_xy = q[start, :2] + direction * np.clip(delta, [0.32, 0.125], [0.425, 0.24])
    elif pinch:
        yaw = 0.0
        rotation = Rotation.from_euler("y", np.pi / 2 + pitch).as_matrix()
        pinch_xy, fit, residual = _pinch(m, q[start], side, geom, addr, rotation)
        if side == "right":
            pinch_xy = np.minimum(pinch_xy, q[start, :2] + [0.425, -0.13])
    else:
        fit, basis, residual = _grip(
            m, q[start], side, geom, addr, np.median(obs[start:stop], axis=0), preload, pitch
        )
        rotation = Rotation.from_euler("z", yaw).as_matrix() @ basis
    center = _placement(m, q, events, points, addr, settings, pinch_xy)
    pos = np.tile(center - rotation @ fit[6:], (len(q), 1))
    rise = np.zeros(len(q))
    for event in events:
        u, dz = _excursion(points, times, event)
        peak = np.clip(u[dz.argmax()], 0.4, 0.6)
        # Allow the pads to load before rising and the base to settle before opening.
        envelope = _ramp(np.minimum((u - 0.08) / (peak - 0.08), (0.9 - u) / (0.9 - peak)))
        height = np.clip(dz.max(), 0.055, 0.175)
        if side == "right":
            height = np.minimum(height, 0.14)
        if flat:
            envelope = _ramp(np.minimum((u - 0.06) / (peak - 0.06), (0.91 - u) / (0.91 - peak)))
            height = np.clip(dz.max(), 0.045, 0.10 if side == "left" else 0.075)
        if settings.get("deep"):
            height = min(height, 0.068)
            if settings.get("balanced"):
                height = min(height, 0.049)
                envelope = _ramp(np.minimum((u - 0.09) / (peak - 0.09), (0.84 - u) / (0.84 - peak)))
        rise[event["start_frame"] : event["end_frame"]] = height * envelope
    pos[:, 2] += rise
    if short and approach == "observed":
        pos[:, 2] += 0.009 - 0.003 * _ramp((times - times[stop] + 0.21) / 0.18)
    phase = np.minimum(times - times[start], times[stop] - times)
    closed = _ramp(1 + phase / 0.23)
    if settings.get("deep"):
        closed = _ramp(1 + (phase + 0.025) / 0.22)
        pos[:, 2] -= 0.002 * _ramp((times - times[stop] + 0.18) / 0.16)
    if settings.get("balanced"):
        for event in events:
            end = times[event["end_frame"] - 1]
            pos[:, 2] -= (
                0.003 * _ramp((times - end + 0.19) / 0.12) * _ramp((end + 0.12 - times) / 0.13)
            )
    opened = fit[:6] * np.array([0.79, 0.12, 0.46, 0.46, 0.46, 0.46])
    if approach == "overhand":
        opened = np.maximum(
            [1.16, 0.06, 0.08, 0.08, 0.08, 0.08], fit[:6] - [0.02, 0.12, 0.20, 0.20, 0.20, 0.20]
        )
    elif flat:
        opened = np.maximum(
            [1.26, 0.10, 0.18, 0.18, 0.18, 0.18],
            fit[:6] - [0, 0.064, 0.15, 0.15, 0.15, 0.15],
        )
    elif pinch:
        opened = np.array([1.26, 0.25, 0.37, 0.37, 0.37, 0.37])
    values = opened + closed[:, None] * (fit[:6] - opened)
    _couple(m, q, motors, np.clip(values, *m.jnt_range[motors].T))
    # Keep the palm over the support while the coupled fingers unload.
    if approach == "overhand":
        pos[:, 2] += 0.047 * _ramp((-phase - np.where(times > times[stop], 0.072, 0.045)) / 0.21)
    elif flat:
        pos[:, 2] += 0.046 * _ramp((-phase - np.where(times > times[stop], 0.065, 0.04)) / 0.20)
    elif pinch:
        pos[:, 2] += 0.062 * _ramp((-phase - np.where(times > times[stop], 0.115, 0.07)) / 0.25)
    else:
        dwell = np.where(times > times[stop], 0.16, 0.065)
        retreat = np.array([-0.045, 0.095 if side == "left" else -0.095, 0.04])
        pos += _ramp((-phase - dwell) / 0.24)[:, None] * retreat
    _follow(m, q, side, pos, np.tile(rotation, (len(q), 1, 1)))
    # Nominal proxy for kinematic clearance/load diagnostics only. The physics
    # integrator initializes the free joint once and targets only the robot.
    q[:, addr : addr + 3] = center
    q[:, addr + 2] += rise
    placement = "opposing_pads" if pinch else "wrist"
    if approach != "observed" and "shift_x_m" in settings:
        placement = "registered"
    return q, {
        "object_motion": "free_in_physics_hand_proxy_in_reference",
        "initial_center_m": center.tolist(),
        "initial_quaternion_wxyz": q[0, addr + 3 : addr + 7].tolist(),
        "approach": approach,
        "region": None
        if patch is None
        else {
            "index": region,
            "contacts_m": pair["contacts"].tolist(),
            "width_m": pair["width"],
            "finger_count": patch[2],
            "frame": "level_before_yaw",
        },
        "flat_pinch": bool(flat),
        "placement_source": "manual"
        if "shift_x_m" in settings and approach == "observed"
        else placement,
        "extra_pelvis_lowering_m": extra_flexion,
        "image_anchor_bindings": [e["image_anchor_binding"] for e in events],
        "motor_targets_rad": fit[:6].tolist(),
        "object_in_palm_m": fit[6:].tolist(),
        "pad_residuals_m": residual[:5].tolist(),
        "shift_x_m": float(center[0] - source[0, addr]),
        "shift_y_m": float(center[1] - source[0, addr + 1]),
        "yaw_rad": yaw,
        "pitch_rad": pitch,
    }


def _stance(m, q, supports):
    import mujoco as mj

    from .support import fit_support

    d = mj.MjData(m)
    d.qpos[:] = np.median(q, axis=0)
    mj.mj_normalizeQuat(m, d.qpos)
    mj.mj_forward(m, d)
    q[:, :3] = d.qpos[:3]
    q[:, 2] -= 0.014
    # Small pelvis clearance from the tabletop and flexion away from knee singularity.
    q[:, 0] -= 0.012
    center = Rotation.from_quat(d.qpos[3:7], scalar_first=True)
    turns = (Rotation.from_quat(q[:, 3:7], scalar_first=True) * center.inv()).as_rotvec()
    turns[:, :2] = 0.0
    q[:, 3:7] = (
        Rotation.from_rotvec(0.55 * gaussian_filter1d(turns, 2.0, axis=0)) * center
    ).as_quat(scalar_first=True)
    for side in ("left", "right"):
        foot = m.body(side + "_ankle_roll_link").id
        q[:, m.joint(side + "_knee_joint").qposadr[0]] = 0.3
        pads = np.flatnonzero(
            (m.geom_bodyid == foot)
            & (m.geom_type == mj.mjtGeom.mjGEOM_SPHERE)
            & (m.geom_contype != 0)
        )
        z = np.max(m.geom_size[pads, 0] - m.geom_pos[pads, 2]) - 0.0012
        yaw = np.degrees(np.arctan2(d.xmat[foot, 3], d.xmat[foot, 0]))
        xy = d.xpos[foot, :2].copy()
        # Fit the nearest collision pad rather than moving the source contact.
        # Regularize small discrepancies and bound the change to the stance.
        if side + "_foot" in supports:
            target = np.asarray(supports[side + "_foot"])[:2]
            level = Rotation.from_euler("z", yaw, degrees=True)
            projected = xy + level.apply(m.geom_pos[pads])[:, :2]
            delta = target - projected
            nearest = delta[np.argmin(np.linalg.norm(delta, axis=1))]
            gap = np.linalg.norm(nearest)
            if gap > 0.05:
                xy += nearest * min(gap - 0.05, 0.03) / gap
        q = fit_support(m, q, side, np.tile([*xy, z, yaw], (len(q), 1)), tolerance_m=0.0006)
    return q


def observed_lifts(m, q, times, events, process, observed):
    """Recognize one continuous single-hand grip with no intervening observed release.

    The calibrated frame convention is G1 facing +X, left side at +Y.
    A missed pixel ray remains unverified. A corroborated grasp may still
    seed a physical attempt. Never convert push/pull evidence into a grasp.
    """
    import mujoco as mj

    feet = [e for e in events if e["target_body"] == 0]
    lifts = sorted((e for e in events if e["target_body"]), key=lambda e: e["start_frame"])
    releases = (process or {}).get("releases", [])
    if not lifts or len(releases) > 1 or (not releases and not process):
        return None
    if releases and releases[0]["grasp_event"] != lifts[-1]["event_id"]:
        return None
    if not feet or any(
        e["effector"] not in ("left_foot", "right_foot")
        or e.get("kind") != "support"
        or e["start_frame"] != 0
        or e["end_frame"] != len(q)
        for e in feet
    ):
        return None
    # An occluded foot is not a measured support. Permit stance fitting only
    # when the retargeted ankle stays low and has no substantial excursion.
    for missing in {"left_foot", "right_foot"} - {e["effector"] for e in feet}:
        ankle = m.body(missing.split("_")[0] + "_ankle_roll_link").id
        data = mj.MjData(m)
        xyz = []
        for row in q:
            data.qpos[:] = row
            mj.mj_kinematics(m, data)
            xyz.append(data.xpos[ankle].copy())
        if np.any(np.ptp(xyz, axis=0) > [0.10, 0.10, 0.018]) or np.max(xyz, axis=0)[2] > 0.06:
            return None
    body = lifts[0]["target_body"]
    effector = lifts[0]["effector"]
    if effector not in ("left_hand", "right_hand"):
        return None
    side = effector.split("_")[0]
    column = int(side == "right")
    for e in lifts:
        if (
            e["target_body"] != body
            or e["effector"] != effector
            or e.get("kind") not in ("grasp", "carry")
            or e.get("status") != "observed"
            or e.get("image_anchor_binding")
            not in {
                "measured_ray_intersection",
                "estimated_nearby_mesh_intersection",
                "observed_ray_misses_target_part",
            }
            or e["start_frame"] < 0
            or e["end_frame"] <= e["start_frame"] + 1
            or e["end_frame"] >= len(times)
        ):
            return None
        coverage = observed[e["start_frame"] : e["end_frame"], column].mean()
        if coverage < 0.75 or e["image_anchor_binding"] != "measured_ray_intersection":
            evidence = (process or {}).get("coverage", {}).get(e["effector"], {})
            if (
                coverage <= 0
                or e.get("confidence", 0) < 0.9
                or not e.get("image_anchor")
                or evidence.get("status") != "observed"
                or not evidence.get("evidence")
            ):
                return None
    start, stop = lifts[0]["start_frame"], lifts[-1]["end_frame"] - 1
    if releases:
        support = releases[0]["destination"]
        release = float(releases[0]["time_s"])
    else:
        # A return candidate can be checked physically even if final separation
        # is occluded. Do not add a release to the source observations.
        supports = [
            o["id"]
            for o in (process or {}).get("objects", [])
            if o.get("role") == "interaction_dependency"
        ]
        if len(lifts) != 1 or len(supports) != 1 or lifts[0].get("confidence", 0) < 0.9:
            return None
        support = supports[0]
        release = times[-1]
    destination = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "object_" + support)
    if destination <= 0 or m.body_weldid[destination] != 0:
        return None
    if (
        times[start] - times[0] < 0.19
        or not times[stop] < release <= times[-1] + 1e-5
        or abs(release - times[-1]) > 0.055
        or release - times[stop] > 0.55
        or times[-1] - times[stop] < 0.22
        or np.ptp(q[:, :2], axis=0).max() > 0.16
        or any(
            b["start_frame"] < a["end_frame"]
            or times[b["start_frame"]] - times[a["end_frame"] - 1] > 0.6
            for a, b in itertools.pairwise(lifts)
        )
    ):
        return None
    root = m.body_weldid[body]
    j = m.body_jntadr[root]
    geoms = np.flatnonzero((m.geom_bodyid == body) & (m.geom_contype != 0))
    if (
        j < 0
        or m.jnt_type[j] != mj.mjtJoint.mjJNT_FREE
        or not len(geoms)
        or np.any(m.geom_type[geoms] != mj.mjtGeom.mjGEOM_MESH)
        or not np.allclose(m.body_pos[body], 0.0)
        or not np.allclose(m.body_quat[body], [1, 0, 0, 0])
    ):
        return None
    # Reject assemblies and shapes outside the tested compact mesh envelope.
    if np.count_nonzero((m.body_weldid[m.geom_bodyid] == root) & (m.geom_contype != 0)) != len(
        geoms
    ):
        return None
    try:
        surface = surface_id(m, body)
    except ValueError:
        return None
    if m.geom_type[surface] != mj.mjtGeom.mjGEOM_MESH:
        return None
    size = m.geom_size[surface]
    compact = 0.014 <= size[0] <= size[1] <= 0.038 and 0.035 <= size[2] <= 0.12
    # Only expand eligibility when the source confirms the return to a static support.
    searchable = (
        releases and size.min() >= 0.006 and np.sort(size)[1] <= 0.065 and size.max() <= 0.14
    )
    if not (compact or searchable):
        return None
    a = m.jnt_qposadr[j]
    flat = _flat_mesh(m, q[0], surface)
    pinch = flat is not None or _overhand_shape(m, q[0], surface)
    if not pinch and (not releases or abs(q[0, a + 3]) < 0.94):
        return None
    points = _hand_path(m, q, side)
    if any(_excursion(points, times, e)[1].max() < 0.015 for e in lifts):
        return None
    if pinch:
        z = points[start : stop + 1, 2]
        if z.max() - max(z[0], z[-1]) < 0.015:
            return None
        if not releases:
            # The observed hand must actually relax after the lift. Occluded
            # separation can never justify opening a continuously closed hand.
            if not observed[stop + 1 :, column].any():
                return None
            fingers = m.jnt_qposadr[_motors(m, side)[2:]]
            grasp = q[start : stop + 1, fingers].mean(axis=1)
            tail = q[stop + 1 :, fingers][observed[stop + 1 :, column].astype(bool)]
            if np.median(grasp) - np.median(tail.mean(axis=1)) < 0.08:
                return None
        lifts[-1].update(overhand_pinch=True, tabletop_support=support)
    return lifts


def calibrate(m, q, times, events, lifts, settings):
    """Fit on the observed clock. Report surface errors after all filtering."""
    from .clearance import project_idle_arms

    supports = {e["effector"]: e["point_local_m"] for e in events if not e["target_body"]}
    result, fit = _solve(m, q, times, lifts, settings, supports)
    fit["unobserved_feet"] = sorted({"left_foot", "right_foot"} - set(supports))
    # Preserve the task arm throughout approach, grip and withdrawal.
    continuous = dict(lifts[0], start_frame=0, end_frame=len(times))
    # A local projection can trap the idle hand below the table. Retry with
    # bounded outward shoulder rotation, keeping the task arm unchanged.
    side = lifts[0]["effector"].split("_")[0]
    idle = "right" if side == "left" else "left"
    shoulder = m.joint(idle + "_shoulder_roll_joint")
    col = shoulder.qposadr[0]
    best = None
    for offset in (0.0, 0.2, 0.3):
        candidate = result.copy()
        outward = offset if idle == "left" else -offset
        candidate[:, col] = np.clip(candidate[:, col] + outward, *shoulder.range)
        corrected, clearance = project_idle_arms(m, candidate, times, [continuous])
        depth = min(clearance["minimum_after_m"], clearance["minimum_midpoint_m"])
        if best is None or depth > best[0]:
            best = depth, corrected, clearance, offset
        if depth >= -0.0002:
            break
    _, result, clearance, fit["idle_shoulder_offset_rad"] = best
    idle_columns = [
        m.jnt_qposadr[j]
        for j in range(m.njnt)
        if m.joint(j).name.startswith((idle + "_shoulder_", idle + "_elbow_", idle + "_wrist_"))
    ]
    if len(result) > 2 and idle_columns:
        dt = np.median(np.diff(times))
        accel = np.max(np.abs(np.diff(result[:, idle_columns], n=2, axis=0))) / dt**2
        if accel > 30:
            result[:, idle_columns] = gaussian_filter1d(result[:, idle_columns], 0.10 / dt, axis=0)
            result, clearance = project_idle_arms(m, result, times, [continuous])

    return diagnose(m, result, times, events, lifts, fit, clearance)


def diagnose(m, result, times, events, lifts, fit, clearance):
    """Measure the final robot targets, including any feedback correction."""
    import mujoco as mj

    from .balance import audit

    side = lifts[0]["effector"].split("_")[0]
    data = mj.MjData(m)
    body = lifts[0]["target_body"]
    errors = []
    for i, row in enumerate(result):
        data.qpos[:] = row
        mj.mj_forward(m, data)
        residual = []
        for event in events:
            if not event["start_frame"] <= i < event["end_frame"]:
                continue
            target = np.array(event["point_local_m"])
            if event["target_body"]:
                target = data.xpos[body] + data.xmat[body].reshape(3, 3) @ target
                contacts = [
                    ct.pos
                    for ct in data.contact
                    if body in m.geom_bodyid[ct.geom]
                    and any(
                        m.body(b).name.startswith(side + "_o6_") for b in m.geom_bodyid[ct.geom]
                    )
                ]
                residual.append(min((np.linalg.norm(pt - target) for pt in contacts), default=0.1))
            else:
                ankle = m.body(event["effector"].split("_")[0] + "_ankle_roll_link").id
                pads = np.flatnonzero((m.geom_bodyid == ankle) & (m.geom_contype != 0))
                residual.append(float(np.max(abs(data.geom_xpos[pads, 2] - m.geom_size[pads, 0]))))
        errors.append(float(max(residual, default=0.0)))
    support = audit(m, result, times, events)
    geoms = collision_ids(m, body).tolist()
    intervals = [
        {key: e[key] for key in ("effector", "start_frame", "end_frame", "event_id")}
        | {"grip_geoms": geoms}
        for e in lifts
    ]
    return result, {
        "method": "observed_upright_mesh_grip",
        "mesh_grasp": fit,
        "contact_calibration": intervals,
        "contact_events": len(events),
        "active_frames": len(times),
        "max_contact_residual_m": max(errors),
        "contact_residual_m_by_frame": errors,
        "idle_arm_clearance": clearance,
        "support_fit": {"before": support, "passed": support["passed"], "applied": False},
    }
