"""Isolate pinned author model imports and all writable paths inside a run."""

import os
import subprocess
import sys
from pathlib import Path

from ..settings import DEFAULT_REGISTRY, registry, runtime_path


def config():
    return registry(os.getenv("YANLING_RUN_REGISTRY") or DEFAULT_REGISTRY)


def model_path(key):
    return runtime_path(config(), key)


def link(path, target):
    if not target.exists():
        raise FileNotFoundError(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() and path.resolve() == target.resolve():
        return
    path.symlink_to(target, target_is_directory=target.is_dir())


def prepare():
    cfg = config()
    source = model_path("author")
    revision = subprocess.check_output(
        ["git", "-c", f"safe.directory={source}", "-C", str(source), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if revision != cfg["interaction"]["author"]["revision"]:
        raise ValueError(f"HOIfHLI runtime revision mismatch: {revision}")
    runtime = Path(os.environ["YANLING_AUTHOR_WORKSPACE"])
    runtime.mkdir(parents=True, exist_ok=True)
    for item in (source / "data").iterdir():
        if item.name != "smpl_all_models":
            link(runtime / "data" / item.name, item)
    for item in (source / "data/smpl_all_models").iterdir():
        if item.name != "smplx":
            link(runtime / "data/smpl_all_models" / item.name, item)
    link(runtime / "data/smpl_all_models/smplx", model_path("smplx"))
    link(runtime / "rest_hand_pose.pkl", source / "rest_hand_pose.pkl")
    link(runtime / "experiments/fnet_release/weights/model-17.pt", model_path("fingernet"))
    link(runtime / "grasp_generation/mano", source / "grasp_generation/mano")
    (runtime / "grasp_generation/objects/cache").mkdir(parents=True, exist_ok=True)
    return runtime


def array(value):
    import torch

    return value.detach().cpu().numpy() if torch.is_tensor(value) else value


def load_runtime(runtime):
    import clip
    import smplx
    import torch

    load = torch.load

    def trusted_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return load(*args, **kwargs)

    torch.load = trusted_load
    clip_state = load(model_path("clip"), map_location="cpu", weights_only=False)

    def offline_clip(name, device="cpu", **_):
        if name != "ViT-B/32":
            raise ValueError(f"Unexpected CLIP backbone: {name}")
        return clip.model.build_model(clip_state).eval().to(device), None

    clip.load = offline_clip
    create = smplx.create

    def npz_create(*args, **kwargs):
        if kwargs.get("model_type") == "smplx":
            kwargs.setdefault("ext", "npz")
        return create(*args, **kwargs)

    smplx.create = npz_create
    os.chdir(runtime)
    sys.path.insert(0, str(model_path("author")))
    import sample

    return sample


def load_author_weights(module, state):
    expected = module.state_dict()
    unused = sorted(set(state) - set(expected))
    for key in unused:
        leaf = key.removeprefix("online_model.").removeprefix("ema_model.")
        if not leaf.startswith(("body_shape_encoder.", "contact_embedding.")):
            raise ValueError(f"Unrecognized checkpoint parameter: {key}")
    module.load_state_dict({k: v for k, v in state.items() if k in expected}, strict=True)
    return unused
