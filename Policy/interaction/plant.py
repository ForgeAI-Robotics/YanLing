"""Compare nominal actuation across collection and scalar policy reviews."""

import hashlib
import json

import numpy as np

from Text2Video.artifacts import write_json


def signature(model):
    values = {}
    for i in range(model.nu):
        j = int(model.actuator_trnid[i, 0])
        row = [
            model.actuator_gainprm[i],
            model.actuator_biasprm[i],
            model.actuator_forcerange[i],
            model.actuator_ctrlrange[i],
            model.actuator_gear[i],
            model.jnt_actfrcrange[j],
            np.array([model.dof_armature[model.jnt_dofadr[j]]]),
        ]
        values[model.joint(j).name] = np.concatenate(row).tolist()
    if len(values) != model.nu:
        raise ValueError("Expected one actuator per independent joint")
    raw = json.dumps([model.opt.timestep, values], sort_keys=True, allow_nan=False)
    return {
        "sha256": hashlib.sha256(raw.encode()).hexdigest(),
        "motors": values,
        "dt": model.opt.timestep,
    }


def audit(env, path, expected=None):
    current = signature(env.sim.mj_model)
    if (
        expected
        and expected.exists()
        and json.loads(expected.read_text())["sha256"] != current["sha256"]
    ):
        raise ValueError("Training and evaluation motor parameters differ")
    write_json(path, current)


def training_signature(checkpoint):
    """Resolve both direct saves and hard links made by the evaluator."""
    parent = checkpoint.parent
    if parent.parent.name == "evaluation" and checkpoint.name == "candidate.pt":
        run = parent.parent.parent
    elif parent.name == "training":
        run = parent.parent
    else:
        run = parent
    if (run / "training").is_dir():
        direct = run / "training" / "plant.json"
        if direct.is_file():
            return direct
        reconstructed = run / "matched-plant.json"
        if reconstructed.is_file():
            return reconstructed
        if (run / "training" / "config.json").exists():
            config = json.loads((run / "training" / "config.json").read_text())
            if "algorithm" in config:
                raise FileNotFoundError(direct)
    return parent / "plant.json"
