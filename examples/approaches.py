"""Plan three approaches to a common interaction stance without any model assets."""

import numpy as np

from DataAugment.planning import plan
from DataAugment.transforms import parameters


def main():
    feet = np.array([[0, 0.11, 0.035], [0, -0.11, 0.035]])
    rotations = np.stack([np.eye(3)] * 2)
    pelvis = np.array([0, 0, 0.76, 1, 0, 0, 0])
    print("Distance band   Steps    Duration    Terminal foot error")
    for sample in parameters(3, seed=42, attempts=1):
        path, phases, _, _ = plan(
            feet,
            rotations,
            pelvis,
            sample["setup_offset_m"],
            sample["turn_deg"],
            sample["width_delta_m"],
            1 / 30,
        )
        for side, start, end in phases:
            planted = path[start : end + 1, 1 - side]
            np.testing.assert_allclose(np.ptp(planted, axis=0), 0, atol=1e-8)
        error = np.linalg.norm(path[-1, :, :3] - feet, axis=1).max()
        np.testing.assert_allclose(error, 0, atol=1e-8)
        print(
            f"{sample['approach_band']:<16}{len(phases):>3}    "
            f"{(len(path) - 1) / 30:>7.2f} s    {error * 1000:.3f} mm"
        )


if __name__ == "__main__":
    main()
