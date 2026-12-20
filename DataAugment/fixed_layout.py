"""Paired scene challenges, in the original camera-world coordinate system."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import qmc


@dataclass(frozen=True)
class Layout:
    band: str
    index: int
    x_m: float
    y_m: float
    yaw_deg: float

    def __post_init__(self):
        if not np.isfinite([self.x_m, self.y_m, self.yaw_deg]).all():
            raise ValueError("Expected a finite layout")

    def rotation(self):
        return Rotation.from_euler("z", self.yaw_deg, degrees=True)

    def points(self, points, pivot):
        return self.rotation().apply(np.asarray(points) - pivot) + pivot + [self.x_m, self.y_m, 0]

    def frames(self, wxyz):
        return np.roll(
            (self.rotation() * Rotation.from_quat(np.roll(wxyz, -1, axis=-1))).as_quat(), 1, axis=-1
        )

    def reference(self, source, contact_tick, *, transition=1.0):
        """Move the object and its goal rigidly. The robot starts at its original pose."""
        if not 1 <= contact_tick < len(source) or not 0 <= transition <= 1:
            raise ValueError("Expected a bounded approach to an interior event")
        result = np.array(source, dtype=float)
        if result.shape != (len(source), 65) or not np.isfinite(result).all():
            raise ValueError("Expected a G1/O6 and one free rigid object")
        pivot = result[0, 58:61].copy()
        result[:, 58:61] = self.points(result[:, 58:61], pivot)
        result[:, 61:65] = self.frames(result[:, 61:65])
        phase = np.minimum(np.arange(len(result)) / contact_tick, 1)
        weight = transition * phase**3 * (10 - 15 * phase + 6 * phase**2)
        result[:, :3] += weight[:, None] * (self.points(result[:, :3], pivot) - result[:, :3])
        turn = Rotation.from_euler("z", weight * self.yaw_deg, degrees=True)
        current = Rotation.from_quat(result[:, [4, 5, 6, 3]])
        result[:, [4, 5, 6, 3]] = (turn * current).as_quat()
        result[0, :58] = source[0, :58]
        return result


def layout_panel(seed):
    """Stratify radius, azimuth and yaw independently, with disjoint radial bands."""
    rows = []
    for band, n, low, high in (("easy", 30, 0, 5), ("medium", 40, 5, 15), ("hard", 30, 15, 30)):
        plan = qmc.LatinHypercube(d=3, seed=seed + len(rows)).random(n)
        for i, (radius, azimuth, turn) in enumerate(plan):
            angle = azimuth * 2 * np.pi
            distance = (low + (high - low) * radius) / 100
            rows.append(
                Layout(
                    band,
                    i,
                    float(distance * np.cos(angle)),
                    float(distance * np.sin(angle)),
                    float(high * (2 * turn - 1)),
                )
            )
    return rows


def nearest_seed(request, accepted):
    """Share only fitted residual parameters from previously completed bands."""
    bands = ("easy", "medium", "hard")
    prior = [
        (scene, params)
        for scene, params in accepted
        if bands.index(scene.band) < bands.index(request.band)
    ]
    if not prior:
        return None

    def distance(entry):
        scene = entry[0]
        return (
            (request.x_m - scene.x_m) ** 2
            + (request.y_m - scene.y_m) ** 2
            + ((request.yaw_deg - scene.yaw_deg) * 0.01) ** 2
        )

    return np.asarray(min(prior, key=distance)[1], float).copy()
