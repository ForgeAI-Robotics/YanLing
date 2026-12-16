"""Generate joint and rigid-object trajectories from text and static geometry only."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree


def geometry(work, name):
    import trimesh

    data = work / "data/behave"
    mesh = trimesh.load(data / "objects" / name / f"{name}.obj", force="mesh")
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    basis = np.load(work / "assets/bps_basis_set_1024_1.npy")
    raw = np.load(data / "objects_bps" / name / f"{name}_1024.npy")
    scale = np.linalg.norm(vertices, axis=1).max() / 0.95
    points = vertices / scale
    nearest = cKDTree(points).query(basis)[1]
    features = np.r_[raw.ravel(), (points[nearest] - basis).ravel(), scale].astype("f")
    if features.shape != (6145,) or not np.isfinite(features).all():
        raise ValueError("Invalid LIGHT object encoding")
    return mesh, features


def predict(root, prompt, features, frames, seed, count, guidance):
    import torch

    # The author parser owns argv in this isolated worker.
    source = root / "upstream/light"
    weights = root / "checkpoints/light/interact_pretrained/model000248000.pt"
    sys.path.insert(0, str(source))
    from utils.fixseed import fixseed
    from utils.model_util import create_model_and_diffusion, load_saved_model
    from utils.parser_util import generate_args
    from utils.sampler_util import ClassifierFreeSampleModel

    sys.argv = [
        "light",
        "--model_path",
        str(weights),
        "--df_cfg",
        "1",
        "--guidance_param",
        str(guidance),
    ]
    args = generate_args()
    if not (
        args.hand_split and args.bps_mode == 2 and args.use_beta and args.dataset == "interact"
    ):
        raise ValueError("Expected the LIGHT InterAct checkpoint with separate hand channels")
    stats = source / "InterAct/stats"
    mean, std = (np.load(stats / f"interact_{key}.npy").astype("f") for key in ("mean", "std"))
    normalization = SimpleNamespace(mean_rt=mean[-9:], std_rt=std[-9:])
    data = SimpleNamespace(dataset=SimpleNamespace(t2m_dataset=normalization))
    model, diffusion = create_model_and_diffusion(args, data)
    load_saved_model(model, str(weights), use_avg=args.use_ema)
    if not diffusion.df_cfg:
        raise ValueError("LIGHT sampling disabled text guidance")
    model = ClassifierFreeSampleModel(model).cuda().eval()
    diffusion.to(torch.device("cuda:0"))
    fixseed(seed)
    condition = {
        "text": [prompt] * count,
        "scale": torch.full((count,), guidance, device="cuda"),
        "mask": (torch.arange(300, device="cuda") < frames)[None, None, None].expand(
            count, -1, -1, -1
        ),
        "lengths": torch.tensor([frames] * count, device="cuda"),
        "obj_bps": torch.from_numpy(features[None]).cuda().expand(count, -1).contiguous(),
        "beta": torch.tensor([[0.0] * 12 + [1.0]] * count, device="cuda"),
    }
    noise = torch.randn(count, model.njoints, model.nfeats, 300, device="cuda")
    with torch.no_grad():
        result = diffusion.sample_step(
            model,
            noise[:, :66],
            noise[:, 186:],
            noise[:, 66:186],
            0,
            condition,
            scheduling_mode="full_sequence",
        )
    motion = result[:, :, 0, :frames].transpose(1, 2).float().cpu().numpy()
    if args.normalize:
        motion = motion * std + mean
    if motion.shape != (count, frames, 195) or not np.isfinite(motion).all():
        raise ValueError("Invalid LIGHT trajectory")
    return motion


if __name__ == "__main__":
    import json

    plan = Path(sys.argv[1]).resolve()
    spec = json.loads(plan.read_text())
    root = Path(os.environ["YANLING_LIGHT_ROOT"]).resolve()
    work = root / "data/behave/interact_work"
    mesh, features = geometry(work, spec["object"])
    motions = predict(
        root,
        spec["prompt"],
        features,
        spec["frames"],
        spec["seed"],
        spec["candidates"],
        spec["guidance"],
    )
    from .light_select import rank

    scores = [rank(spec["prompt"], m, np.asarray(mesh.vertices)) for m in motions]
    index = int(np.argmax([sum(terms.values()) for terms in scores]))
    (plan.parent / "selection.json").write_text(
        json.dumps({"scores": scores, "selected": index}, indent=2)
    )
    motion = motions[index]
    np.save(plan.parent / "prediction.npy", motion)
    from .light_fit import reconstruct

    reconstruct(work, plan.parent, mesh, motion)
