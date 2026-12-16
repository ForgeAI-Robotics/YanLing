"""Versioned inputs and motion contracts; timestamps are always seconds."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SCHEMA = "yanling.video2sim.v1"


@dataclass
class Demonstration:
    route: str
    task: str
    prompt: str
    video: Path
    manifest: Path | None = None
    motion: Path | None = None
    object_motion: Path | None = None
    scene: Path | None = None
    provenance: dict = field(default_factory=dict)

    def report(self):
        return {k: str(v) if isinstance(v, Path) else v for k, v in vars(self).items()}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def validate_motion(data):
    times = np.asarray(data["time_s"])
    if times.ndim != 1:
        raise ValueError("Motion timestamps must be a one-dimensional timeline")
    n = len(times)
    if n < 2 or not np.isfinite(times).all() or times[0] < 0 or not (np.diff(times) > 0).all():
        raise ValueError("Motion timestamps must be finite and strictly increasing")
    shapes = {
        "translation": (n, 3),
        "root_axis_angle": (n, 3),
        "body_axis_angle": (n, 63),
        "hand_axis_angle": (n, 2, 45),
        "hand_observed": (n, 2),
    }
    for key, shape in shapes.items():
        value = np.asarray(data[key])
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid motion field {key}: expected {shape}")
    if "hand_betas" in data:
        shape = np.asarray(data["hand_betas"])
        if shape.shape != (n, 2, 10) or not np.isfinite(shape).all():
            raise ValueError("Invalid MANO hand shape sequence")
    if str(data["up_axis"]) not in ("y", "z"):
        raise ValueError("Motion must declare its up axis")
    if str(data["gender"]) not in ("neutral", "male", "female"):
        raise ValueError("Unsupported SMPL-X gender")
    beta = np.asarray(data["betas"])
    if beta.ndim != 1 or not 10 <= len(beta) <= 16 or not np.isfinite(beta).all():
        raise ValueError("Expected a constant SMPL-X identity")
    return data
