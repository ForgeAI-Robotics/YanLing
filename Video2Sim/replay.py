"""Kinematic reference rendering and collision audit, explicitly not motor control."""

from pathlib import Path

import numpy as np


def assess(model, qpos, times, hand_observed, contact_report):
    import mujoco

    data = mujoco.MjData(model)
    penetrations = []
    robot_object = []
    robot_self = []
    worst = {}
    for frame, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        maximum = object_max = self_max = 0.0
        for c in data.contact[: data.ncon]:
            depth = max(0.0, -float(c.dist))
            maximum = max(maximum, depth)
            names = [model.body(model.geom_bodyid[g]).name or "" for g in c.geom]
            if depth > 0.001:
                key = tuple(names)
                if depth > worst.get(key, {}).get("depth_m", 0):
                    worst[key] = {
                        "bodies": names,
                        "depth_m": depth,
                        "frame": frame,
                        "time_s": float(times[frame]),
                    }
            objects = [n.startswith("object_") for n in names]
            robot = [not obj and model.geom_bodyid[g] != 0 for obj, g in zip(objects, c.geom)]
            if any(objects) and any(robot):
                object_max = max(object_max, depth)
            if all(robot):
                self_max = max(self_max, depth)
        penetrations.append(maximum)
        robot_object.append(object_max)
        robot_self.append(self_max)
    limits = []
    for j in range(model.njnt):
        if model.jnt_limited[j] and model.jnt_type[j] in (
            mujoco.mjtJoint.mjJNT_HINGE,
            mujoco.mjtJoint.mjJNT_SLIDE,
        ):
            a = model.jnt_qposadr[j]
            lo, hi = model.jnt_range[j]
            limits.append(float(np.maximum(lo - qpos[:, a], qpos[:, a] - hi).clip(0).max()))
    from .retargeting.temporal import motion_metrics

    return {
        "motion_quality": motion_metrics(model, qpos, times),
        "mode": "kinematic_reference_replay",
        "dynamic_execution_verified": False,
        "finite": bool(np.isfinite(qpos).all()),
        "frames": len(qpos),
        "duration_s": float(times[-1]),
        "max_joint_limit_violation_rad_or_m": max(limits, default=0.0),
        "max_penetration_m": max(penetrations, default=0.0),
        "worst_collisions": sorted(worst.values(), key=lambda v: -v["depth_m"])[:12],
        "penetration_by_frame_m": penetrations,
        "max_robot_object_penetration_m": max(robot_object, default=0.0),
        "max_robot_self_penetration_m": max(robot_self, default=0.0),
        "left_hand_observed_fraction": float(hand_observed[:, 0].mean()),
        "right_hand_observed_fraction": float(hand_observed[:, 1].mean()),
        "contacts": contact_report,
        "limitations": [
            "Prescribed poses and object states; no learned policy, motor balance or task success claim.",
            "Contact candidates and fingertip offsets are geometric estimates.",
        ],
    }


def render(
    model,
    qpos,
    times,
    output,
    width=960,
    height=720,
    detail=False,
    mode="kinematic, not RL",
    *,
    view=None,
):
    import cv2
    import imageio.v2 as imageio
    import mujoco

    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    from scipy.spatial.transform import Rotation

    heading = Rotation.from_quat(qpos[0, [4, 5, 6, 3]]).apply([1.0, 0.0, 0.0])
    camera.azimuth = float(np.degrees(np.arctan2(heading[1], heading[0])) + 45)
    camera.elevation = -22
    lo = qpos[:, :3].min(0)
    hi = qpos[:, :3].max(0)
    camera.lookat[:] = 0.5 * (lo + hi)
    camera.lookat[2] = 0.75
    camera.distance = max(2.5, float(np.linalg.norm(hi - lo) + 2))
    fps = float(1 / np.median(np.diff(times)))
    options = mujoco.MjvOption()
    options.geomgroup[0] = 0
    options.geomgroup[1] = 1
    options.geomgroup[2:] = 1
    # Imported assets use different group conventions; do not hide every default geom.
    options.geomgroup[0] = 1
    if view:
        camera.distance = view["distance"]
        camera.elevation = view["elevation"]
        camera.azimuth = view["azimuth"]
        camera.lookat[:] = view["lookat"]
        options.sitegroup[:] = 0
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    renderer = mujoco.Renderer(model, height=height, width=width)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with imageio.get_writer(
            str(output), fps=fps, codec="libx264", quality=7, macro_block_size=1
        ) as writer:
            for i, q in enumerate(qpos):
                data.qpos[:] = q
                mujoco.mj_forward(model, data)
                if detail:
                    hands = np.array(
                        [
                            data.xpos[model.body(f"{s}_o6_hand_base_link").id]
                            for s in ("left", "right")
                        ]
                    )
                    camera.lookat[:] = hands.mean(0)
                    camera.distance = max(0.6, float(np.linalg.norm(hands[0] - hands[1])) * 1.8)
                renderer.update_scene(data, camera=camera, scene_option=options)
                image = renderer.render().copy()
                cv2.rectangle(image, (0, 0), (width, 38), (25, 25, 25), -1)
                label = f"G1 reference replay | {mode} | t={times[i]:.2f}s"
                cv2.putText(
                    image,
                    label,
                    (12, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (245, 245, 245),
                    1,
                    cv2.LINE_AA,
                )
                writer.append_data(image)
    finally:
        renderer.close()
