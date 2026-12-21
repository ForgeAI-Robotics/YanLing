"""Reconstruct calibrated interactions on the recording clock, before support fitting."""

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..retargeting.reference_fit import refine_reference
from ..retargeting.source_reference import contact_clock, resample_scene
from ..retargeting.support import fit_support, swing_path
from ..retargeting.surface_repair import repair_arm


def contact_events(model, profile):
    events = []
    for effector, body, kind, start, end, *options in profile["events"]:
        events.append(
            dict(
                effector=effector,
                target_name=body,
                target_body=model.body(body).id,
                kind=kind,
                start_frame=start,
                end_frame=end,
                **(options[0] if options else {}),
            )
        )
    return events


def calibrate(model, source, profile, final_model):
    # Historical calibration uses the G1 29 + two O6 hands (6 motors and 5 followers each).
    q = source.copy()
    t = np.arange(len(q))
    rate = profile["rate"]
    phase = t.astype(float)

    def transition(start, end):
        u = np.clip((t - start) / (end - start), 0, 1)
        return u * u * (3 - 2 * u)

    if "approach" in profile:
        side, target, geoms, *_ = profile["grips"][0]
        q, _ = repair_arm(
            model,
            q,
            side,
            target,
            geoms,
            t / rate >= profile["approach"],
            rate,
            raw_witness_order=True,
        )
    if "clock" in profile:
        phase = contact_clock(len(t), len(t), profile["clock"])
        q = resample_scene(model, q, phase)
    rotations = [
        int(model.jnt_qposadr[j]) + 3
        for j in range(model.njnt)
        if model.jnt_type[j] == mj.mjtJoint.mjJNT_FREE
    ]
    for a in rotations:
        v = q[:, a : a + 4]
        v[1:] *= np.cumprod(np.where((v[1:] * v[:-1]).sum(1) < 0, -1, 1))[:, None]
    for a, b, sigma in [
        (0, 7, 1.35),
        (19, 58, 1.55),
        (26, 40, 1.75),
        (44, 58, 1.75),
        (58, model.nq, profile.get("object_smoothing")),
    ]:
        if sigma:
            q[:, a:b] = gaussian_filter1d(q[:, a:b], sigma, axis=0, mode="nearest")
    if "height" in profile:
        q[:, 2] = np.minimum(q[:, 2], profile["height"])
    if "translation" in profile:
        start, end, *offset = profile["translation"]
        shift = transition(start, end)[:, None] * offset
        center, width, lateral, lower, vertical_width = profile["bend"]
        bend = np.exp(-(((t - center) / width) ** 2))
        shift[:, 1] -= lateral * bend
        q[:, :2] += shift
        q[:, 58:60] += shift
        q[:, 2] -= lower * np.exp(-(((t - center) / vertical_width) ** 2))
    if "press" in profile:
        a, b, c, d = profile["press"]
        q[:, 59] = profile["angle"] * transition(a, b) * (1 - transition(c, d))
        q[:, 58] = profile["ratio"] * q[:, 59]
        start, end = profile["release"], profile["settle"]
        q[:, 60:62] += transition(start, end)[:, None] * (model.body("bin").pos[:2] - q[:, 60:62])
        q[:, 62] -= (1 - transition(start + 1, end)) * profile["clearance"]
    for a in rotations:
        v = q[:, a : a + 4]
        v /= np.linalg.norm(v, axis=1, keepdims=True)
    for side, (initial, *steps) in profile.get("feet", {}).items():
        foot = swing_path(len(t), initial, steps)
        if "press" in profile and side == "right":
            foot[:, 2] -= 0.076 * np.sin(q[:, 59]) + 0.011 * (1 - np.cos(q[:, 59]))
        q = fit_support(model, q, side, foot)
    grips = []
    reports = []
    for side, target, geoms, start, end in profile["grips"]:
        active = (t >= start) & (t < end)
        q, report = repair_arm(
            model, q, side, target, geoms, active, rate, adapt_digits=True, raw_witness_order=True
        )
        grips.append({"side": side, "grip_geoms": geoms, "active": active})
        reports.append(report)
    q = refine_reference(final_model, q, rate, grips=grips)
    if "release" in profile:
        data = mj.MjData(model)
        bottom = model.geom("bin_bottom").id
        for i in range(profile["settle"] - 2, len(q)):
            data.qpos[:] = q[i]
            mj.mj_fwdPosition(model, data)
            q[i, 62] += max([0.0, *[-c.dist for c in data.contact if bottom in c.geom]])
    return q, phase, reports
