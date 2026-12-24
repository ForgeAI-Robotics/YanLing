"""Run the offline showcase or publish the four already rendered shots."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from Text2Video.artifacts import index_run, task_run, write_json

from .stage import CUTS, SHOTS, TAKES, Stage


def setup():
    import smplx

    s = smplx.SMPL("checkpoints/video-to-sim/body-models/smpl/SMPL_NEUTRAL.pkl")
    reg = s.J_regressor.numpy()
    np.savez(
        "checkpoints/behave/skeleton.npz",
        base=reg @ s.v_template.numpy(),
        dirs=np.einsum("iv,vjk->ijk", reg, s.shapedirs.numpy()),
        parent=s.parents.numpy(),
    )


def publish(work, out):
    playlist = work / "shots.txt"
    playlist.write_text("".join(f"file 'shot{i}.mp4'\n" for i in range(len(SHOTS))))
    video = out / "YanLing.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "concat",
            "-i",
            str(playlist),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(video),
        ],
        check=True,
    )
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_read_frames,width,height,avg_frame_rate,duration",
                "-of",
                "json",
                str(video),
            ]
        )
    )["streams"][0]
    if int(probe["nb_read_frames"]) != CUTS[-1] or probe["avg_frame_rate"] != "30/1":
        raise ValueError(probe)
    tracks = {}
    for f in sorted((out / "motions").glob("*.npz")):
        with np.load(f) as data:
            if not all(np.isfinite(data[k]).all() for k in data.files):
                raise ValueError(f)
            tracks[f.stem] = len(data["qpos"])
    shots = []
    for i, (name, start) in enumerate(SHOTS):
        stage = Stage(i)
        length = CUTS[i + 1] - CUTS[i]
        with np.load(out / "motions" / ("Date01_Sub01_" + name + ".npz")) as data:
            sl = slice(start, start + length)
            error = np.linalg.norm(data["palm_error"][sl], axis=2)[data["contact"][sl] > 0.65]
            shots.append(
                {
                    "focus": name,
                    "start": start,
                    "frames": length,
                    "actors": len(stage.actors),
                    "high_weight_samples": len(error),
                    "palm_target_mm_p50_p90_max": np.percentile(
                        error * 1000, [50, 90, 100]
                    ).tolist(),
                    "max_joint_step_rad": float(
                        np.abs(np.diff(data["qpos"][sl, 7:], axis=0)).max()
                    ),
                }
            )
    status = "kinematic_showcase"
    write_json(
        out / "result.json",
        {
            "status": status,
            "video": video.name,
            "stream": probe,
            "source": "BEHAVE Date01 Sub01 30fps",
            "tracks": tracks,
            "selected": TAKES,
            "shots": shots,
            "scope": "Kinematic visualization only. Palm errors are relative to fitted IK targets, not measured force contacts. No dynamics or training.",
        },
    )
    index_run(work, out, status)
    print(video)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--publish-only", action="store_true")
    p.add_argument("--devices", nargs="+", type=int, default=[0])
    args = p.parse_args()
    if args.publish_only:
        work, out = Path(os.environ["W"]), Path(os.environ["O"])
    else:
        _, work, out = task_run(
            Path("results").resolve(),
            "YanLing whole-body interactions",
            "video-to-sim",
            "behave",
            name="yanling-in-motion",
        )
        os.environ.update(W=str(work), O=str(out))
        setup()
        for module in ["motion", "geometry"]:
            subprocess.run([sys.executable, "-m", "Video2Sim.showcase." + module], check=True)
        from concurrent.futures import ThreadPoolExecutor

        def render(i):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "Video2Sim.showcase.render",
                    str(i),
                    "--device",
                    str(args.devices[i % len(args.devices)]),
                ],
                check=True,
            )

        with ThreadPoolExecutor(len(args.devices)) as pool:
            list(pool.map(render, range(len(SHOTS))))
    publish(work, out)


if __name__ == "__main__":
    main()
