"""Scalar replay contact, task and whole-body quality criteria."""

import mujoco as mj
import numpy as np

NAMES = [
    "pelvis",
    "torso_link",
    "head_link",
    "left_knee_link",
    "right_knee_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_elbow_link",
    "right_elbow_link",
    "left_o6_hand_base_link",
    "right_o6_hand_base_link",
]
OBJECTS = {
    "pedal": ["pedal", "reference_paper", "bin"],
    "chair": ["task_chair_base", "desk"],
    "jug": ["task_water_jug"],
    "carry": [],
    "pivot": ["task_chair_base", "desk"],
}


def topology(m, task):
    pairs = np.full((m.ngeom, m.ngeom), -1, np.int32)
    parts = [m.body(i).name for i in m.geom_bodyid]
    roots = [m.body(m.body_rootid[i]).name for i in m.geom_bodyid]
    planes = np.flatnonzero(m.geom_type == mj.mjtGeom.mjGEOM_PLANE)
    for i in (0, 1):
        pairs[np.ix_(np.array(parts) == NAMES[5 + i], planes)] = i
    if task in ("chair", "pivot"):
        for j in range(m.ngeom):
            if m.geom(j).name == "task_back":
                for i, b in enumerate(parts):
                    if "_o6_" in b:
                        pairs[i, j] = 2 + int(b.startswith("right"))
        pairs[np.ix_(np.array(roots) == "task_chair_base", np.array(roots) == "desk")] = 4
    if task in ("carry", "chair", "pivot"):
        return np.maximum(pairs, pairs.T)
    for j in range(m.ngeom):
        g = m.geom(j).name
        for i, b in enumerate(parts):
            if task == "pedal":
                if g == "pedal_geom" and b == NAMES[6]:
                    pairs[i, j] = 2
                if parts[j] == "reference_paper" and b.startswith("right_o6_"):
                    pairs[i, j] = 3
            elif task == "jug" and roots[j] == "task_water_jug" and b.startswith("right_o6_"):
                if "thumb" in b:
                    pairs[i, j] = 2
                if any(k in b for k in ("index", "middle", "ring", "pinky")):
                    pairs[i, j] = 3
    return np.maximum(pairs, pairs.T)


def names(m, task):
    return [m.body(n).id for n in NAMES + OBJECTS[task]]


def chair_heading(pose):
    """World yaw for a rigid chair or a seat with an additional swivel joint."""
    w, x, y, z = pose[61:65]
    base = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return base if len(pose) == 65 else base + pose[65]


def desk_error(data):
    """Angle between the actual top edge of the backrest and the long desk edge."""
    a, b = [data.geom(name).xmat.reshape(3, 3)[:2, 0] for name in ("task_back", "desk_top")]
    if min(np.linalg.norm(a), np.linalg.norm(b)) < 1e-6:
        return 90.0
    return float(np.degrees(np.arctan2(abs(a[0] * b[1] - a[1] * b[0]), abs(a @ b))))


def measure(
    task,
    q,
    v,
    u,
    x,
    tilt,
    contact,
    b,
    ref,
    failed,
    palm=None,
    unsafe_floor=False,
    desk_angle=None,
    approach_steps=0,
    *,
    carry=None,
):
    n = len(u)
    full = n == len(ref) - 1
    tail = min(30, n)
    speed = float(np.linalg.norm(v[-tail:, :2], axis=-1).mean())
    stable = full and speed < 0.08 and q[-tail:, 2].min() > 0.61
    joints = q[:, b["q"][:29]]
    rates = v[:, b["v"][:29]]
    tau = (u[:, :29] - joints[:-1]) * b["kp"][:29] - rates[:-1] * b["kd"][:29]
    peak_speed = abs(rates).max()
    slew = abs(np.diff(u[:, :29], axis=0)).max(initial=0)
    feet = x[-tail:, 5:7]
    slip = np.linalg.norm(feet - feet.mean(0), axis=-1).max()
    gap = np.linalg.norm(feet[:, 0, :2] - feet[:, 1, :2], axis=-1).mean()
    lean = np.rad2deg(np.arccos(np.clip(tilt[:, 1], -1, 1)))
    saturated = abs(tau) >= b["limit"][:29]
    over = any(
        np.diff(np.flatnonzero(np.diff(np.r_[False, col, False])))[::2].max(initial=0) >= 6
        for col in saturated.T
    )
    limits = b["limits"][:29]
    violation = np.maximum(limits[:, 0] - joints, joints - limits[:, 1]).max()
    tests = {
        "stable": stable,
        "torso": lean.max() < 35 and lean[-tail:].max() < 12,
        "velocity": peak_speed < 8,
        "slew": slew < 0.25,
        "feet": slip < 0.03
        and 0.1 < gap < 0.42
        and tilt[-tail:, 5:7].min() > np.cos(np.deg2rad(15)),
        "arm": abs(joints[-tail:, [15, 22]]).max()
        < (0.75 if task == "jug" and not failed else 0.38),
        "range": violation < 0.035,
        "torque": not over,
    }
    # Ground contact is an offline check only. The student never needs foot-force input.
    both_feet = (contact[-tail:, :2] > 0).all(1).mean()
    tests["end_support"] = both_feet >= 0.8
    tests["no_body_floor"] = not unsafe_floor
    tests["finite"] = all(np.isfinite(a).all() for a in (q, v, u, x))
    flags = contact[:, 2:]
    details = {}
    if task == "pedal":
        if palm is None:
            palm = x[:, 10]
        # A transient gap between contact manifolds is not a release.
        opened = q[1:, b["q"][-4:]].mean(1) < 0.23
        separated = flags[:, 1] == 0

        def sustained(mask):
            if len(mask) < 4:
                return np.array([], int)
            return np.flatnonzero(np.lib.stride_tricks.sliding_window_view(mask, 4).all(1))

        released = sustained(separated | opened)
        first = int(released[0]) if len(released) else n
        inside = (
            np.linalg.norm(q[-20:, 60:62] - x[-20:, 13, :2], axis=-1).max() < 0.115
            and q[-20:, 62].min() > 0.025
            and q[-20:, 62].max() < 0.535
        )
        pose = (
            first < n
            and np.linalg.norm(palm[first, :2] - x[first, 13, :2]) < 0.15
            and palm[first, 2] > 0.55
        )
        pose = pose and opened[first : first + 12].any() and separated[first : first + 12].any()
        interaction = (
            first < n and flags[:first, 0].sum() >= 15 and q[first + 1, 58] > 1 and inside and pose
        )
        retreat = (
            first == n
            and q[:, 62].min() > 0.4
            and np.linalg.norm(
                palm[approach_steps + 175 : approach_steps + 213, :2]
                - x[approach_steps + 175 : approach_steps + 213, 13, :2],
                axis=1,
            ).min(initial=1)
            > 0.15
        )
        milestone = flags[:, 0].sum() >= 5 and (failed or q[:, 58].max() > 1)
        # Distinguish early loss, off-centre release, and post-release misses.
        details["release"] = {
            "event": first if first < n else None,
            "palm_radius_m": float(np.linalg.norm(palm[first, :2] - x[first, 13, :2]))
            if first < n
            else None,
            "palm_height_m": float(palm[first, 2]) if first < n else None,
            "opened_in_window": bool(opened[first : first + 12].any()),
            "detached_in_window": bool(separated[first : first + 12].any()),
            "inside": bool(inside),
            "pose": bool(pose),
            "press_steps": int(flags[:first, 0].sum()),
            "lid_rad": float(q[first + 1, 58]) if first < n else None,
        }
    elif task == "jug":
        lift = q[:, 60] - q[0, 60]
        grip = (flags[:, 0] * flags[:, 1]) > 0
        milestone = grip.sum() >= 12 and lift.max() > 0.15
        kneel = (x[1:, 4, 2] < 0.15) & (x[1:, 3, 2] > 0.22)
        # A lift on straight knees or with both knees down is a different skill.
        supported_grasp = (kneel & grip & (lift[1:] < 0.15)).sum() >= 5
        interaction = supported_grasp and grip[-20:].sum() >= 12 and lift[-15:].min() > 0.25
        retreat = lift.max() < 0.1 and not grip[-15:].any()
        details["grasp"] = {
            "kneeling_contact": bool(supported_grasp),
            "opposed_last20": int(grip[-20:].sum()),
            "lift_min_last15": float(lift[-15:].min()),
            "peak_lift": float(lift.max()),
        }
    elif task == "carry":
        if failed or carry is None:
            raise ValueError("A single carry requires a measured interaction audit")
        milestone = carry["loaded"]
        interaction = carry["passed"]
        retreat = False
        details["carry"] = carry
    elif task == "pivot":
        if failed:
            raise ValueError("A chair pivot requires an unobstructed trial")
        milestone = flags[:, 1].sum() >= 3
        released = not flags[-15:, :2].any()
        travel = ref[-1, 58:60] - ref[0, 58:60]
        xy = q[-1, 58:60] - q[0, 58:60]
        start = chair_heading(ref[0])
        delta = chair_heading(ref[-1]) - start
        turned = chair_heading(q[-1]) - start
        angle = np.arctan2(np.sin(delta), np.cos(delta))
        actual = np.arctan2(np.sin(turned), np.cos(turned))
        if np.linalg.norm(travel) < 0.1 or abs(angle) < np.deg2rad(15):
            raise ValueError("A pivot needs both translation and rotation")
        interaction = (
            milestone
            and released
            and xy @ travel > 0.75 * (travel @ travel)
            and np.linalg.norm(xy - travel) < 0.05
            and actual * angle > 0.75 * angle**2
            and abs(angle - actual) < np.deg2rad(15)
            and tilt[-tail:, 11].min() > np.cos(np.deg2rad(5))
        )
        retreat = False
        details["pivot"] = {
            "released": bool(released),
            "angle_deg": float(np.rad2deg(actual)),
            "position_error": float(np.linalg.norm(xy - travel)),
        }
    else:
        travel = ref[-1, 58:60] - ref[0, 58:60]
        xy = q[-1, 58:60] - q[0, 58:60]
        dock = flags[:, 2].sum() >= 3
        milestone = (flags[:, 0] * flags[:, 1]).sum() >= 3
        release = not flags[-15:, :2].any()
        interaction = (
            milestone
            and dock
            and release
            and xy @ travel > 0.75 * (travel @ travel)
            and np.linalg.norm(xy - travel) < 0.20
        )

        delta = chair_heading(q[-1]) - chair_heading(ref[-1])
        interaction = interaction and np.cos(delta) > np.cos(np.deg2rad(15))
        if desk_angle is None:
            raise ValueError("Chair replay requires a measured desk angle")
        interaction = interaction and desk_angle < 15.0
        retreat = release and not dock
        details["chair"] = {
            "docked": bool(dock),
            "released": bool(release),
            "both_hands": bool(milestone),
            "position_error": float(np.linalg.norm(xy - travel)),
        }
    veto = [k for k, val in tests.items() if not val]
    return {
        "steps": n,
        **details,
        "expected": len(ref) - 1,
        **({"desk_angle_deg": desk_angle} if task == "chair" else {}),
        "stable": bool(stable),
        "fault": failed,
        "contact_milestone": bool(milestone),
        "goal": bool(full and (retreat if failed else interaction)),
        "passed": bool(not veto and (retreat if failed else interaction)),
        "veto": veto,
        "peak_torso": float(lean.max()),
        "peak_velocity": float(peak_speed),
        "peak_slew": float(slew),
        "tail_speed": speed,
        "end_support_fraction": float(both_feet),
        "stance": {
            "gap": float(gap),
            "drift": float(slip),
            "tilt": float(np.degrees(np.arccos(np.clip(tilt[-tail:, 5:7].min(), -1, 1)))),
            "distance": float(np.linalg.norm(x[-1, 0, :2] - x[0, 0, :2])),
        },
    }


def forbidden(m):
    names = [m.body(i).name for i in m.geom_bodyid]
    torso = np.array(
        [
            s
            in {
                "pelvis",
                "torso_link",
                "head_link",
                "waist_roll_link",
                "waist_yaw_link",
            }
            for s in names
        ]
    )
    obj = (
        (m.body_rootid[m.geom_bodyid] != m.body("pelvis").id)
        & (m.geom_bodyid != 0)
        & (m.geom_type != mj.mjtGeom.mjGEOM_PLANE)
    )
    obj &= np.array([s != "reference_paper" for s in names])
    return (torso[:, None] & obj[None, :]) | (obj[:, None] & torso[None, :])


def fault_veto(task, targets, held, contact_milestone, travel):
    """Require an attempted interaction before crediting a stable retreat."""
    if task == "chair":
        if not contact_milestone or not np.isfinite(travel) or travel > 0.10:
            return "missing_blocked_attempt"
    elif task == "jug":
        if len(targets) < 192 or not targets[185:192, -4:].mean() > 0.5 or any(held):
            return "missing_grasp_attempt"
    elif task == "pedal":
        if not held or not all(held):
            return "paper_lost"
        if not contact_milestone:
            return "missing_pedal_attempt"
    else:
        raise ValueError(task)
    return None
