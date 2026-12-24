"""Join completed Isaac frame sequences. Never fill or repeat missing motion frames."""

import json
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .isaac_export import FPS
from .verified import ORDER, PLAN

BLEND = 8
FILM = "YanLing_Isaac.mp4"
FEATURE = "Fridge_Isaac.mp4"


def dissolve(previous, following):
    for i, (a, b) in enumerate(zip(previous, following, strict=True)):
        u = (i + 1) / (len(previous) + 1)
        alpha = u * u * (3 - 2 * u)
        left, right = cv2.imread(str(a)), cv2.imread(str(b))
        frame = cv2.addWeighted(left, 1 - alpha, right, alpha, 0.0)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 98])
        if not ok:
            raise RuntimeError("Transition encoding failed")
        yield buf.tobytes()


def frames(directory, order, plan=PLAN, *, blend=BLEND, tag="full"):
    prev = []
    for k, name in enumerate(order):
        idx = 7 if name == "fridge" else name
        source = directory / f"{tag}{idx}"
        length = 885 if idx == 7 else plan[idx][2]
        paths = [source / f"{i:04d}.jpg" for i in range(length)]
        for p in paths:
            if not p.is_file() or p.stat().st_size < 2000:
                raise FileNotFoundError(p)
        if prev:
            yield from dissolve(prev, paths[:blend])
        stop = length - blend if k < len(order) - 1 else length
        for path in paths[blend if prev else 0 : stop]:
            yield path.read_bytes()
        prev = paths[stop:]


def encode(directory, order, dest, plan=PLAN, *, blend=BLEND, tag="full"):
    tmp = dest.with_suffix(".partial.mp4")
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "image2pipe",
        "-framerate",
        str(FPS),
        "-vcodec",
        "mjpeg",
        "-threads",
        "5",
        "-i",
        "-",
        "-an",
        "-vf",
        "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-preset",
        "fast",
        "-threads",
        "12",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    total = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for buf in frames(directory, order, plan, blend=blend, tag=tag):
            encoder.stdin.write(buf)
            total += 1
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Film encoding failed")
    cap = cv2.VideoCapture(str(tmp))
    if abs(cap.get(cv2.CAP_PROP_FPS) - FPS) > 0.01:
        raise ValueError("Unexpected frame rate")
    prev = None
    diffs = []
    for i in range(total):
        ok, frame = cap.read()
        if not ok or frame.shape != (1080, 1920, 3) or frame.std() < 4:
            raise RuntimeError(f"Missing or blank frame {i}")
        gray = cv2.cvtColor(
            cv2.resize(frame, (240, 135), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
        )
        if prev is not None:
            diffs.append(float(cv2.absdiff(prev, gray).mean()))
        prev = gray
    if cap.read()[0]:
        raise ValueError("Unexpected extra frame")
    cap.release()
    tmp.replace(dest)
    return {
        "video": str(dest),
        "frames": total,
        "fps": FPS,
        "duration_s": total / FPS,
        "max_mean_gray_change": max(diffs),
        "largest_change_frame": int(np.argmax(diffs) + 1),
        "identical_downsampled_pairs": diffs.count(0.0),
    }


def main():
    from sys import argv

    work = Path(os.environ["W"]) / "isaac"
    output = Path(os.environ["O"])
    directory = Path(os.environ["J"])
    if "--fridge" in argv:
        stats = encode(directory, ["fridge"], output / FEATURE)
        (work / "feature.json").write_text(json.dumps(stats, indent=2))
        print(stats)
        return
    report = json.loads((work / "stations.json").read_text())
    report["checks"] = json.loads((work / "audit.json").read_text())
    report["feature"] = json.loads((work / "feature.json").read_text())
    report["film"] = encode(directory, ORDER, output / FILM)
    report["renderer"] = "Isaac Sim 4.5.0 / RayTracedLighting / RTX 4090"
    report["shot_start_s"] = {}
    offset = 0
    for name in ORDER:
        report["shot_start_s"][str(name)] = offset / FPS
        offset += (885 if name == "fridge" else PLAN[name][2]) - BLEND
    report["scope"] = (
        "Two independent refrigerator simulations with visual replay at 1.2x. Other group motions include kinematic replays. No new dynamics or training."
    )
    report["assets"] = "G1 with O6, custom visual visor, Haier BCD402, fq:objects/coke_cn"
    report["plan"] = PLAN
    report["door_log"] = str(Path(os.environ["A"]) / "run/cases.csv")
    report["can_log"] = str(Path(os.environ["R"]) / "deploy/video_u345/rec/episodes.npz")
    report["video"] = FILM
    (output / "result.json").write_text(json.dumps(report, indent=2))
    print(report["film"])


if __name__ == "__main__":
    main()
