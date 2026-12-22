"""Open-loop lid forecasts on the verified training bank, not a held-out policy test."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from Text2Video.artifacts import sha256

from .bank import verify
from .world import PortableDynamics


@torch.inference_mode()
def forecast(work, folder):
    cfg = json.loads((work / "config.json").read_text())
    _, records, _, digest = verify(folder, "pedal")
    if cfg["task"] != "pedal" or digest != cfg["digest"]:
        raise ValueError("Expected the training bank")
    world = PortableDynamics(5, "cpu", (2048,) * 3)
    state = torch.load(work / "latest.pt", map_location="cpu", weights_only=True)
    world.load_state_dict(state["world"])
    world.blind_dynamics = cfg["blind_dynamics"]
    world.eval()
    # Same event window in each branch. Use measured states only to initialize.
    x, u = [
        torch.tensor(np.stack([r[k] for r in records]), dtype=torch.float32)
        for k in ("physical", "native_action")
    ]
    domain = world.body.xi_offset.repeat(len(x), 1)
    domain[:, -1] = torch.arange(len(x)).remainder(2).float() * 0.05
    result = []
    for start in (80, 88, 96, 104):
        y = x[:, start]
        for n in range(1, 33):
            y = world(y, u[:, start + n - 1], domain)
            if n in (1, 8, 32):
                for i, angle in enumerate(y[:, 129].tolist()):
                    result.append(
                        {
                            "layout": i // 2,
                            "blocked": bool(i % 2),
                            "tick": start,
                            "steps": n,
                            "actual": float(x[i, start + n, 129]),
                            "predicted": angle,
                            "persistence": float(x[i, start, 129]),
                        }
                    )
    return {"sha256": sha256(work / "latest.pt"), "rows": result}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    (args.work / "forecast.json").write_text(
        json.dumps(forecast(args.work, args.folder), allow_nan=False)
    )
