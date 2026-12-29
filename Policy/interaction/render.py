"""Render recorded physical states from one successful simulation trial."""

import argparse
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np


def frames(folder, task, trial):
    model = mj.MjModel.from_binary_path(str(folder / "scene.mjb"))
    data = mj.MjData(model)
    with np.load(folder / "physical_rollout.npz") as source:
        if int(source["fps"]) != 50:
            raise ValueError("Unexpected clock")
        origin = source["origins"][trial]
        q = source["qpos"][:, trial].copy()
        if "valid" in source:
            q = q[source["valid"][:, trial]]
        elif not source["complete"][trial]:
            raise ValueError("Truncated episode")
        for j in range(model.njnt):
            if model.jnt_type[j] == mj.mjtJoint.mjJNT_FREE:
                k = model.jnt_qposadr[j]
                q[:, k : k + 3] -= origin
        if model.nmocap:
            anchor = source["bin_poses" if task == "pedal" else "anchors"][trial]
            data.mocap_pos[0] = anchor[:3]
            data.mocap_quat[0] = anchor[3:7]
    model.vis.global_.offwidth = 960
    model.vis.global_.offheight = 720
    model.vis.quality.offsamples = 2
    camera = mj.MjvCamera()
    camera.distance = 2.25
    camera.lookat[:] = (0.14, -0.05, 0.74)
    camera.elevation = -12
    camera.azimuth = 125
    if task == "pedal":
        direction = anchor[:2] - q[0, :2]
        camera.lookat[:2] = (anchor[:2] + q[0, :2]) / 2
        camera.azimuth = np.degrees(np.arctan2(direction[1], direction[0])) + 112
        camera.distance = 2.55
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    with mj.Renderer(model, height=720, width=960) as renderer:
        for state in q[::2]:
            data.qpos[:] = state
            mj.mj_forward(model, data)
            renderer.update_scene(data, camera, scene_option=opt)
            yield renderer.render()


def render(folder, task, trial, out):
    args = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "960x720",
        "-r",
        "25",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc, proc.stdin:
        for frame in frames(folder, task, trial):
            proc.stdin.write(frame.tobytes())
    if proc.returncode:
        raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("task")
    parser.add_argument("trial", type=int)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    render(args.folder, args.task, args.trial, args.out)
