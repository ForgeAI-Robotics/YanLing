"""Float-base arm contact calibration and motor rollout for BEHAVE."""

import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

from .geometry import mesh
from .motion import ROBOT

CASES = {
    "boxlong_hand": (695, (0.064, 0.146, 0.215)),
    "boxlarge_hand": (0, (0.071, 0.155, 0.126)),
    "boxmedium_hand": (85, (0.066, 0.155, 0.083)),
    "chairblack_lift": (0, (0.035, 0.16, 0.073)),
    "tablesmall_lift": (1070, (0.071, 0.154, 0.024)),
    "plasticcontainer": (375, (0.063, 0.182, 0.043)),
    "toolbox": (945, (0.073, 0.138, 0.062)),
    "trashbin": (150, (0.064, 0.132, 0.045)),
}


def parts(name):
    if name not in CASES:
        from .standing import payload

        yield from payload(name)
        return
    size = CASES[name][1]
    x, y, z = size
    yield size, (0, 0, 0), 1.0
    if name.startswith("chair"):
        yield (0.15, 0.159, 0.019), (0.105, 0, -0.278), 1.0
        for b in [-1, 1]:
            yield (0.012, 0.012, 0.103), (0, b * 0.14, -0.171), 0.5
            for a in [-0.016, 0.237]:
                yield (0.012, 0.012, 0.148), (a, b * 0.14, -0.44), 0.5
    elif name.startswith("tablesmall"):
        for b in [-1, 1]:
            for a in [-1, 1]:
                yield (0.014, 0.014, 0.184), (a * 0.053, b * 0.136, -0.208), 0.66
    elif name.startswith(("plastic", "trash")):
        h = 0.18 if name.startswith("trash") else 0.061
        yield (x - 0.009, y - 0.009, h), (0, 0, -z - h), 0.75
    elif name.startswith("tool"):
        yield (x - 0.004, y - 0.004, 0.046), (0, 0, -z - 0.046), 0.46
    else:
        yield (x + 0.001, 0.02, 0.001), (0, 0, z + 0.001), 0.62


def scene_xml(name):
    boxes = list(parts(name))

    def vec(a):
        return " ".join(map(str, a))

    density = {
        "chairblack_lift": 72,
        "tablesmall_lift": 50,
        "boxmedium_hand": 40,
        "plasticcontainer": 30,
        "toolbox": 32,
        "monitor": 48,
        "parcel": 42,
        "luggage": 18,
        "keys": 85,
    }.get(name, 20)
    geoms = "".join(
        f'<geom name="payload{i}" type="box" pos="{vec(p)}" size="{vec(size)}" density="{density}" friction="1.25 .006 .002" priority="2" solref=".005 1" condim="4"/>'
        for i, (size, p, _) in enumerate(boxes)
    )
    xml = (
        ROBOT.read_text()
        .replace('file="dependencies/', f'file="{ROBOT.resolve().parent}/dependencies/')
        .replace(
            "<worldbody>",
            """<option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
        <worldbody><geom type="plane" size="0 0 .1" friction="1 .005 .001"/>""",
        )
        .replace(
            "</worldbody>",
            f'<body name="payload" pos=".4 0 1"><freejoint/>{geoms}</body></worldbody>',
        )
    )
    return xml


def model(name):
    path = Path(os.environ["W"]) / (name + ".mjb")
    sources = [Path(__file__), ROBOT]
    if name not in CASES:
        sources.append(Path(__file__).with_name("standing.py"))
    if path.exists() and path.stat().st_mtime > max(p.stat().st_mtime for p in sources):
        return mj.MjModel.from_binary_path(str(path))
    m = mj.MjModel.from_xml_string(scene_xml(name))
    mj.mj_saveModel(m, str(path))
    return m


def bake(name, m, q):
    work = Path(os.environ["W"])
    vs = []
    fs = []
    for size, p, shade in parts(name):
        obj = trimesh.creation.box(extents=np.multiply(2, size))
        v, f = mesh(
            obj.triangles.reshape(-1, 3) + p, np.arange(36).reshape(-1, 3), [shade] * 3, m.nbody - 1
        )
        vs.append(v)
        fs.append(f + 36 * len(fs))
    np.savez(
        work / (name.split("_")[0] + ".npz"),
        v=np.vstack(vs).astype("f"),
        f=np.vstack(fs).astype("i"),
    )
    d = mj.MjData(m)
    x = np.empty((len(q), m.nbody, 3, 4), "f")
    for t, row in enumerate(q):
        d.qpos[:] = row
        mj.mj_kinematics(m, d)
        x[t, :, :, :3] = d.xmat.reshape(-1, 3, 3)
        x[t, :, :, 3] = d.xpos
    np.save(work / ("Date01_Sub01_" + name + ".npy"), x)


def targets(
    m, centers, yaw, offset=0.117, gap=0.021, top=0.006, angle=0.015, human=None, approach=None
):
    d = mj.MjData(m)
    d.qpos[2] = 0.78
    d.qpos[7:19] = [-0.17, 0, 0, 0.34, -0.17, 0] * 2
    for j, sign in [(22, 1), (40, -1)]:
        d.qpos[j : j + 7] = [-0.42, 0.22 * sign, 0, -0.22, 0, 0, 0]
        d.qpos[j + 7 : j + 18] = [0.1, 0.062, 0.142] + [angle, angle * 0.89] * 4
    mj.mj_forward(m, d)
    sole = int(m.body("left_ankle_roll_link").geomadr[0]) + 1
    d.qpos[2] -= d.geom_xpos[sole, 2] - m.geom_size[sole, 0]
    arr = []
    jac = np.empty((6, m.nv))
    size = m.geom("payload0").size
    for t, (center, y) in enumerate(zip(centers, yaw, strict=True)):
        d.qpos[19] = 1.0 * y
        if human is not None:
            d.qpos[20:22] = human[t, 20:22]
        rot = R.from_euler("z", y)
        for j, sign, side in [(22, 1, "left"), (40, -1, "right")]:
            b = m.body(side + "_wrist_yaw_link").id
            wrist = R.from_euler("z", y - sign * 0.068)
            pos = (
                center
                + rot.apply([0, sign * (size[1] + gap), size[2] - top])
                - wrist.apply([offset, 0, 0])
            )
            if approach is not None:
                pos += rot.apply(approach[t, int(sign < 0)])
            for _ in range(18 if not t else 3):
                mj.mj_kinematics(m, d)
                mj.mj_comPos(m, d)
                mj.mj_jacBody(m, d, jac[:3], jac[3:], b)
                err = np.r_[
                    pos - d.xpos[b],
                    (wrist * R.from_matrix(d.xmat[b].reshape(3, 3)).inv()).as_rotvec(),
                ]
                a = jac[:, j - 1 : j + 6]
                pinv = a.T @ np.linalg.inv(a @ a.T + 0.0003 * np.eye(6))
                rest = np.array([-0.4, sign * 0.3, 0, 0, 0, 0, 0])
                if human is not None:
                    rest = 0.65 * rest + 0.35 * human[t, j : j + 7]
                dq = pinv @ err + (0.15 * (np.eye(7) - pinv @ a)) @ (rest - d.qpos[j : j + 7])
                d.qpos[j : j + 7] = np.clip(
                    d.qpos[j : j + 7] + dq.clip(-0.2, 0.2), *m.jnt_range[j - 6 : j + 1].T
                )
        d.qpos[-7:-4] = center
        d.qpos[-4:] = np.roll(rot.as_quat(), 1)
        arr.append(d.qpos.copy())
    return np.array(arr)


def run(m, ref, pressure=0.012, closure=None):
    d = mj.MjData(m)
    d.qpos[:] = ref[0]
    idx = m.jnt_qposadr[m.actuator_trnid[:, 0]]
    kp = np.array(
        [420, 420, 220, 440, 370, 300] * 2
        + [280, 300, 300]
        + [160, 160, 90, 120, 30, 28, 24] * 2
        + [3.5] * 12
    )
    kd = np.array(
        [24, 24, 10, 22, 16, 13] * 2 + [14, 14, 14] + [7, 7, 4, 5, 1, 1, 1] * 2 + [0.32] * 12
    )
    x = ref[:, idx].copy()
    if closure is not None:
        pressure = pressure * closure[:, None]
    x[:, [16, 23]] += np.array([-1, 1]) * pressure
    x[:, [17, 24]] += np.array([-1, 1]) * pressure
    if closure is None:
        x[:, [31, 32, 33, 34, 37, 38, 39, 40]] += 0.08
    vel = np.gradient(x, axis=0) * 30
    hist = []
    ctrl = []
    metrics = []
    obj = m.geom("payload0").id
    groups = np.array(
        [
            1
            if m.body(b).name.startswith("left_o6")
            else 2
            if m.body(b).name.startswith("right_o6")
            else 0
            for b in m.geom_bodyid
        ]
    )
    for step in range(int((len(x) - 1) * 500 / 30)):
        u = step * 0.06
        i = int(u)
        f = u - i
        target = x[i] + f * (x[i + 1] - x[i])
        tau = kp * (target - d.qpos[idx]) + kd * (vel[i] - d.qvel[idx - 1])
        tau[12:29] += d.qfrc_bias[idx[12:29] - 1]
        d.ctrl[:] = tau.clip(*m.actuator_ctrlrange.T)
        ctrl.append(d.ctrl.copy())
        mj.mj_step(m, d)
        pairs = d.contact.geom
        touch = groups[pairs[(pairs >= obj).any(1)]]
        err = d.qpos[-7:-4] - ref[i, -7:-4]
        metrics.append(
            [
                d.qpos[2],
                min(d.contact.dist, default=0),
                np.linalg.norm(err),
                1 in touch,
                2 in touch,
                np.arccos(np.clip(d.xmat[1, 8], -1, 1)),
                min(d.contact.dist[(pairs >= obj).any(1)], default=0),
            ]
        )
        if step == round(len(hist) / 0.06):
            hist.append(d.qpos.copy())
    return np.array(hist), np.array(metrics), np.array(ctrl)


def source(name):
    start, size = CASES[name]
    with np.load(Path(os.environ["O"]) / "motions" / ("Date01_Sub01_" + name + ".npz")) as data:
        start = min(start, len(data["qpos"]) - 363)
        sl = slice(start, start + 363)
        body = data["qpos"][sl]
        c = data["object_xyz"][sl]
        heading = np.unwrap(R.from_quat(np.roll(body[:, 3:7], -1, axis=1)).as_euler("ZYX")[:, 0])
        relative = R.from_euler("z", -heading).apply(c - body[:, :3])
        # Project carries into a two-foot workspace, preserving lift, reach and turn timing.
        r = gaussian_filter1d(relative, 4, axis=0)
        h = gaussian_filter1d(c[:, 2], 4)
        yaw = 0.36 * np.tanh(0.79 * (heading - np.median(heading)) + 1.9 * r[:, 1])
        forward = 0.404 + 0.025 * np.tanh((r[:, 0] - np.median(r[:, 0])) * 7)
        if name == "chairblack_lift" and float(os.environ.get("CARRY_RATE", "1")) > 1:
            forward += 0.034
        up = 0.92 + 0.086 * np.tanh((h - np.median(h)) * 4.2)
        center = np.column_stack(
            (
                forward * np.cos(yaw),
                forward * np.sin(yaw) + 0.01 * np.tanh(r[:, 1] * 6),
                up - size[2],
            )
        )
        speed = float(os.environ.get("CARRY_RATE", "1"))
        if speed != 1:
            from scipy.interpolate import CubicSpline

            frames = np.arange(len(yaw))
            clock = np.arange(0, len(yaw) - 1, speed)
            center = CubicSpline(frames, center)(clock)
            yaw = CubicSpline(frames, yaw)(clock)
        return start, center, yaw


def calibrate(name):
    m = model(name)
    start, c, yaw = source(name)
    for pressure in [0.047, 0.035, 0.062]:
        ref = targets(m, c, yaw, offset=0.151)
        q, h, ctrl = run(m, ref, pressure)
        s = h[500:]
        stats = {
            "name": name,
            "source_frame": start,
            "source_rate": float(os.environ.get("CARRY_RATE", "1")),
            "mass_kg": float(m.body_mass[-1]),
            "pressure_rad": pressure,
            "min_height": float(s[:, 0].min()),
            "max_depth_mm": float(-1000 * h[:, 1].min()),
            "max_payload_depth_mm": float(-1000 * h[:, -1].min()),
            "peak_error_m": float(s[:, 2].max()),
            "contact_fraction": float(np.all(s[:, 3:5], axis=1).mean()),
            "tilt_deg": float(np.rad2deg(s[:, 5].max())),
        }
        passed = (
            s[:, 0].min() > 0.72
            and h[:, 1].min() > -0.003
            and s[:, 2].max() < 0.09
            and stats["contact_fraction"] > 0.995
            and stats["tilt_deg"] < 10
        )
        print(name, pressure, *[round(v, 4) for v in list(stats.values())[4:]], passed, flush=True)
        if passed:
            bake(name, m, q[30:])
            out = Path(os.environ["O"]) / "calibrated"
            np.savez_compressed(
                out / (name + ".npz"),
                initial=ref[0],
                ctrl=ctrl,
                qpos=q[30:],
                metrics=h,
                reference=ref,
            )
            (out / (name + ".json")).write_text(json.dumps(stats, indent=2))
            return
    raise RuntimeError(name)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(8) as pool:
        list(pool.map(calibrate, CASES))
