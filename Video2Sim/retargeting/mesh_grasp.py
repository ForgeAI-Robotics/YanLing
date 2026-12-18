"""Contact-conditioned O6 calibration for observed upright pick-and-return motions."""

import itertools

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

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
    return {"yaw_rad": -0.06, "pitch_rad": 0.25, **profile}


def _forward_shift(model, q, lifts, settings):
    """Avoid translating past the support center when the start pose is already aligned."""
    if "shift_x_m" in settings:
        return float(settings["shift_x_m"])
    table = model.body("object_" + lifts[-1]["tabletop_release"]["destination"])
    root = model.body_weldid[lifts[0]["target_body"]]
    addr = model.jnt_qposadr[model.body_jntadr[root]]
    return float(np.clip(table.pos[0] - q[0, addr], 0.0, 0.103))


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

    def residual(x):
        _couple(m, d.qpos, motors, x[:6])
        d.qpos[addr : addr + 3] = palm + axes @ x[6:]
        mj.mj_fwdPosition(m, d)
        gaps = np.array([mj.mj_geomDistance(m, d, g, geom, 0.08, None) for g in fingers])
        for ct in d.contact:
            if geom in ct.geom:
                other = ct.geom1 if ct.geom2 == geom else ct.geom2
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


def _solve(m, source, times, events, *, shift, yaw, pitch, preload=0.002):
    """Condition the same grip on every lift until visual detachment.

    Distances are metres. The position preload represents compliance in the
    existing soft-contact model. It does not modify MuJoCo material parameters.
    """
    q = source.copy()
    q = _stance(m, q)
    start = events[0]["start_frame"]
    stop = events[-1]["end_frame"] - 1
    side = events[0]["effector"].split("_")[0]
    body = events[0]["target_body"]
    addr = m.jnt_qposadr[m.body_jntadr[m.body_weldid[body]]]
    geom = int(np.flatnonzero((m.geom_bodyid == body) & (m.geom_contype != 0))[0])
    motors = _motors(m, side)
    obs = q[:, m.jnt_qposadr[motors]]
    fit, basis, residual = _grip(
        m, q[start], side, geom, addr, np.median(obs[start:stop], axis=0), preload, pitch
    )
    dt = np.median(np.diff(times))
    path = q[:, addr : addr + 3].copy()
    floor = path[0, 2]
    path[:, 0] += shift
    path[:start] = path[start]
    path[stop:] = path[stop]
    path = gaussian_filter1d(path, 0.075 / dt, axis=0, mode="nearest")
    path[:, 2] = np.maximum(floor, path[:, 2] - 0.003)
    path[: start + 1, 2] = floor
    path[stop:, 2] = floor
    path[: start + 1, :2] = path[start, :2]
    path[stop:, :2] = path[stop, :2]
    q[:, addr : addr + 3] = path
    tilt = Rotation.from_quat(q[:, addr + 3 : addr + 7], scalar_first=True).as_rotvec()
    tilt = gaussian_filter1d(tilt, 0.08 / dt, axis=0) * _ramp((path[:, 2:3] - floor) / 0.05)
    obj = Rotation.from_rotvec(tilt)
    q[:, addr + 3 : addr + 7] = obj.as_quat(scalar_first=True)
    R = (obj * Rotation.from_euler("z", yaw) * Rotation.from_matrix(basis)).as_matrix()
    pos = path - R @ fit[6:]
    phase = np.minimum(times - times[start], times[stop] - times)
    closed = _ramp(1 + phase / 0.27)
    opened = fit[:6] * np.array([0.79, 0.12, 0.46, 0.46, 0.46, 0.46])
    _couple(m, q, motors, opened + closed[:, None] * (fit[:6] - opened))
    pos += _ramp((-phase - 0.065) / 0.24)[:, None] * np.array([-0.045, 0.095, 0.04])
    _follow(m, q, side, pos, R)

    return q, {
        "motor_targets_rad": fit[:6].tolist(),
        "object_in_palm_m": fit[6:].tolist(),
        "pad_residuals_m": residual[:5].tolist(),
        "shift_x_m": shift,
        "yaw_rad": yaw,
        "pitch_rad": pitch,
    }


def _stance(m, q):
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
        q = fit_support(m, q, side, np.tile([*d.xpos[foot, :2], z, yaw], (len(q), 1)))
    return q


def observed_lifts(m, q, times, events, process, observed):
    """Recognize one continuous left grip with no intervening observed release.

    The calibrated frame convention is G1 facing +X, left palm facing -Y.
    Moving feet, uncertain anchors and non-tabletop releases stay on the
    general path. Never convert push/pull evidence into a grasp.
    """
    import mujoco as mj

    feet = [e for e in events if e["target_body"] == 0]
    lifts = sorted((e for e in events if e["target_body"]), key=lambda e: e["start_frame"])
    releases = (process or {}).get("releases", [])
    if not lifts or len(releases) != 1 or releases[0]["grasp_event"] != lifts[-1]["event_id"]:
        return None
    if {e["effector"] for e in feet} != {"left_foot", "right_foot"} or any(
        e.get("kind") != "support" or e["start_frame"] != 0 or e["end_frame"] != len(q)
        for e in feet
    ):
        return None
    body = lifts[0]["target_body"]
    for e in lifts:
        if (
            e["target_body"] != body
            or e["effector"] != "left_hand"
            or e.get("kind") not in ("grasp", "carry")
            or e.get("status") != "observed"
            or e.get("image_anchor_binding") != "measured_ray_intersection"
            or e["end_frame"] <= e["start_frame"] + 1
            or e["end_frame"] >= len(times)
            or observed[e["start_frame"] : e["end_frame"], 0].mean() < 0.75
        ):
            return None
    start, stop = lifts[0]["start_frame"], lifts[-1]["end_frame"] - 1
    release = float(releases[0]["time_s"])
    destination = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "object_" + releases[0]["destination"])
    if destination <= 0 or m.body_weldid[destination] != 0:
        return None
    if (
        times[start] - times[0] < 0.25
        or not times[stop] < release <= times[-1] + 1e-5
        or abs(release - times[-1]) > 0.055
        or release - times[stop] > 0.55
        or times[-1] - times[stop] < 0.22
        or np.ptp(q[:, :2], axis=0).max() > 0.16
        or any(
            times[b["start_frame"]] - times[a["end_frame"] - 1] > 0.6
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
        or len(geoms) != 1
        or m.geom_type[geoms[0]] != mj.mjtGeom.mjGEOM_MESH
        or not np.allclose(m.body_pos[body], 0.0)
        or not np.allclose(m.body_quat[body], [1, 0, 0, 0])
    ):
        return None
    # Reject assemblies and shapes outside the tested upright power-grasp envelope.
    if np.count_nonzero((m.body_weldid[m.geom_bodyid] == root) & (m.geom_contype != 0)) != 1:
        return None
    size = m.geom_size[geoms[0]]
    if not (0.014 <= size[0] <= size[1] <= 0.038 and 0.04 <= size[2] <= 0.12):
        return None
    a = m.jnt_qposadr[j]
    height = q[:, a + 2]
    if (
        abs(height[-1] - height[0]) > 0.01
        or np.ptp(height) < 0.035
        or np.min(abs(q[:, a + 3])) < 0.94
        or abs(height[stop] - height[0]) > 0.012
        or abs(height[start] - height[0]) > 0.012
    ):
        return None
    return lifts


def calibrate(m, q, times, events, lifts, settings):
    """Fit on the observed clock. Report surface errors after all filtering."""
    import mujoco as mj

    from .balance import audit
    from .clearance import project_idle_arms

    shift = _forward_shift(m, q, lifts, settings)
    yaw = float(settings["yaw_rad"])
    pitch = float(settings["pitch_rad"])
    if not (abs(shift) <= 0.18 and abs(yaw) <= 0.55 and 0 <= pitch <= 0.5):
        raise ValueError("Tabletop registration exceeds the supported local search range")
    result, fit = _solve(m, q, times, lifts, shift=shift, yaw=yaw, pitch=pitch)
    # Keep the task arm protected during the observed grip adjustments.
    continuous = dict(lifts[0], end_frame=lifts[-1]["end_frame"])
    result, clearance = project_idle_arms(m, result, times, [continuous])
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
                    and any(m.body(b).name.startswith("left_o6_") for b in m.geom_bodyid[ct.geom])
                ]
                residual.append(min((np.linalg.norm(pt - target) for pt in contacts), default=0.1))
            else:
                ankle = m.body(event["effector"].split("_")[0] + "_ankle_roll_link").id
                pads = np.flatnonzero((m.geom_bodyid == ankle) & (m.geom_contype != 0))
                residual.append(float(np.max(abs(data.geom_xpos[pads, 2] - m.geom_size[pads, 0]))))
        errors.append(float(max(residual, default=0.0)))
    support = audit(m, result, times, events)
    geom = int(np.flatnonzero((m.geom_bodyid == body) & (m.geom_contype != 0))[0])
    intervals = [
        {key: e[key] for key in ("effector", "start_frame", "end_frame", "event_id")}
        | {"grip_geoms": [geom]}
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
