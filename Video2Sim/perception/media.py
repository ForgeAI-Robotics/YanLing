"""Decode true presentation timestamps and keep compact review keyframes."""

import json
import subprocess

import cv2
import numpy as np


def decode(video, output):
    output.mkdir(parents=True, exist_ok=True)
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "json",
            str(video),
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    if probe.stderr.strip():
        raise ValueError(f"Incomplete video decode. {probe.stderr.strip()[-500:]}")
    timestamps = json.loads(probe.stdout).get("frames", [])
    if len(timestamps) < 2:
        raise ValueError("No usable video presentation timestamps")
    times = np.array([float(f["best_effort_timestamp_time"]) for f in timestamps])
    times -= times[0]
    if len(times) < 2 or not (np.diff(times) > 0).all():
        raise ValueError("Invalid video presentation timestamps")
    cap = cv2.VideoCapture(str(video))
    count = 0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            if not cv2.imwrite(str(output / f"{count:06d}.png"), image):
                raise OSError("Failed frame write")
            count += 1
    finally:
        cap.release()
    if count != len(times):
        raise ValueError("Decoded frame/timestamp count mismatch")
    np.save(output.parent / "time_s.npy", times)
    return times


def keyframes(frames, times, output, count=8, focus_times=()):
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    base = np.linspace(0, len(times) - 1, min(count, len(times))).astype(int)
    if focus_times:
        near = [
            int(np.argmin(abs(times - float(t) - offset)))
            for t in focus_times
            for offset in (-0.15, 0, 0.15)
        ]
        # Preserve global context while devoting half the finite budget to problem windows.
        selected = sorted(set(near))
        selected = selected[: count // 2]
        base = np.linspace(0, len(times) - 1, max(2, count - len(selected))).astype(int)
        base = np.r_[base, selected]
    for i in np.unique(base):
        image = cv2.imread(str(frames / f"{i:06d}.png"))
        ratio = min(1.0, 960 / image.shape[1])
        image = cv2.resize(image, None, fx=ratio, fy=ratio)
        cv2.putText(
            image, f"t={times[i]:.3f}s", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2
        )
        path = output / f"frame_{i:06d}_t{times[i]:.3f}.jpg"
        cv2.imwrite(str(path), image)
        paths.append(path)
    return paths
