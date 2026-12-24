"""Replay only the age of the two hinge readings, never the recorded motion."""

import argparse
import json
from pathlib import Path

import numpy as np

from Text2Video.artifacts import write_json


def summarize(log):
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    samples = [r for r in rows if r.get("stage") == "paper_running"]
    if len(samples) < 2 or [x["completed_frames"] for x in samples] != list(
        range(1, len(samples) + 1)
    ):
        raise ValueError("Expected a single uninterrupted paper command stream")
    times = np.array([x["nx_mono"] for x in samples])
    stamps = np.array([x["group_stamps"] for x in samples])
    if stamps.shape != (len(samples), 5) or np.any(np.diff(times) <= 0):
        raise ValueError("Expected ordered samples and five sensor timestamps")
    age = (times[:, None] - stamps) * 1000
    if not np.isfinite(age).all() or np.any(age < 0):
        raise ValueError("Invalid sensor age")
    return {
        "period_ms": np.percentile(np.diff(times) * 1000, [50, 95]).tolist(),
        "median_ms": np.median(age, axis=0).tolist(),
        "p95_ms": np.percentile(age, 95, axis=0).tolist(),
        "above_one_second": (age >= 1000).sum(axis=0).tolist(),
        "samples": len(samples),
        "history_flags": sum("历史补值" in s["bin_reason"] for s in samples),
        "groups": ["bin position", "bin orientation", "pedal angle", "lid angle", "pedal position"],
        "hinge_ticks": np.rint(age[:, 2:4] / 20).astype(int).tolist(),
    }


class HingeDelay:
    def __init__(self, ticks):
        if not ticks or any(
            len(row) != 2 or any(type(v) is not int or v < 0 for v in row) for row in ticks
        ):
            raise ValueError("Expected pairs of nonnegative age ticks")
        self.ticks = ticks
        self.index = 0
        self.history = []
        self.capacity = max(max(row) for row in ticks) + 1

    def apply(self, state):
        if self.index >= len(self.ticks):
            return state
        self.history.append(state[:, 78:80].clone())
        if len(self.history) > self.capacity:
            self.history.pop(0)
        measured = state.clone()
        for j, age in enumerate(self.ticks[self.index]):
            measured[:, 78 + j] = self.history[max(0, len(self.history) - 1 - age)][:, j]
        self.index += 1
        return measured


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(args.log))
