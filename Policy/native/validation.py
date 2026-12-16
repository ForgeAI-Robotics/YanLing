"""Pass immutable candidate snapshots to the independent scalar physics backend."""

import json
import os
import subprocess
from pathlib import Path

from Text2Video.artifacts import sha256

from .paired_eval import assess


class Validator:
    def __init__(self, executable):
        self.executable = executable

    def __call__(self, work, step):
        snapshot = work / ("candidate.pt" if step else "best.pt")
        digest = sha256(snapshot)
        out = work / "development" / str(step)
        out.mkdir(parents=True, exist_ok=False)
        scores = []
        for seed in (8416, 9330):
            dst = out / f"{seed}.json"
            subprocess.run(
                [str(self.executable), str(snapshot), str(seed), str(dst)],
                check=True,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                timeout=1800,
            )
            result = json.loads(Path(dst).read_text())
            if result["seed"] != seed or result["sha256"] != digest or sha256(snapshot) != digest:
                raise ValueError("Mismatched validation evidence")
            scores.append(assess(result["rows"]))
        return scores
