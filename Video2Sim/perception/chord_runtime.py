"""Run the installed CHORD hand-reconstruction tools in the current stage."""

import json
import os
import subprocess
import sys
from pathlib import Path

from ..artifacts import sha256
from .hands import native_files


def resolve_inputs(settings, root, video):
    """Resolve and fingerprint either an identical-video result or an installed runtime."""
    precomputed = settings.get("result_directory")
    if precomputed:
        directory = root / precomputed
        original = directory / video.name
        if not original.exists():
            original = directory / "clip.mp4"
        if sha256(original) != sha256(video):
            raise ValueError("CHORD cache requires the identical source video")
        files = native_files(directory, original)
        if not settings.get("runtime"):
            return files, None, {name: sha256(path) for name, path in files.items()}
    manifest = root / settings["runtime"]
    if not manifest.is_file():
        raise FileNotFoundError(f"Register the CHORD runtime using {manifest}")
    runtime = json.loads(manifest.read_text())
    for key in ("vipe_executable", "dynhamr_source"):
        path = Path(runtime[key])
        if not path.is_absolute() or not path.exists():
            raise FileNotFoundError(f"Invalid CHORD runtime path for {key}: {path}")
    code = Path(runtime["dynhamr_source"])
    checkout = code.parent
    assets = {
        "runtime": manifest,
        "dynhamr_entry": code / "run_opt.py",
        "vipe_entry": Path(runtime["vipe_executable"]),
        "hamer_checkpoint": checkout / "_DATA/hamer_ckpts/checkpoints/hamer.ckpt",
        "hamer_config": checkout / "_DATA/hamer_ckpts/model_config.yaml",
        "detector": checkout / "third-party/hamer/pretrained_models/detector.pt",
        "dynhamr_mano": checkout / "_DATA/data/mano/MANO_RIGHT.pkl",
    }
    if precomputed:
        assets.update(files)
    return (
        files if precomputed else None,
        runtime,
        {name: sha256(path) for name, path in assets.items()},
    )


def execute(runtime, video, output):
    """Run camera estimation and temporal MANO fitting with one frame per source frame."""
    output.mkdir(parents=True, exist_ok=True)
    staged = output / "clip.mp4"
    staged.symlink_to(Path(video).resolve())
    work = output / "input"
    videos = work / "videos"
    videos.mkdir(parents=True)
    (videos / staged.name).symlink_to(staged)

    def run(args, path, *, cwd, env):
        with path.open("w") as log:
            return subprocess.run(
                args, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, check=False
            ).returncode

    env = {**os.environ, "XDG_CACHE_HOME": str(output / "runtime")}
    vipe = Path(runtime["vipe_executable"])
    camera_output = output / "vipe"
    vipe_env = env.copy()
    for key, flag in (("vipe_torch_home", "TORCH_HOME"), ("vipe_hf_home", "HF_HOME")):
        if runtime.get(key):
            vipe_env[flag] = runtime[key]
    if runtime.get("vipe_hf_home"):
        vipe_env["HF_HUB_CACHE"] = str(Path(runtime["vipe_hf_home"]) / "hub")
    vipe_log = output / "vipe.log"
    status = run(
        [str(vipe), "infer", str(staged), "-o", str(camera_output)],
        vipe_log,
        cwd=runtime.get("vipe_work_directory", str(output)),
        env=vipe_env,
    )
    if status:
        raise RuntimeError(f"CHORD ViPE exited with status {status}. See {vipe_log}")
    camera_roots = [
        base
        for base in (camera_output, camera_output / output.name)
        if all((base / folder / "clip.npz").is_file() for folder in ("pose", "intrinsics"))
    ]
    if len(camera_roots) != 1:
        raise ValueError("Expected one ViPE camera result for the decoded video")
    for kind in ("pose", "intrinsics"):
        (output / kind).symlink_to(camera_roots[0] / kind, target_is_directory=True)

    dyn = Path(runtime["dynhamr_source"])
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env["PYTHONPATH"] = os.pathsep.join(runtime.get("dynhamr_pythonpath", []))
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    dyn_run = output / "logs" / "clip"
    args = [
        sys.executable,
        "-u",
        str(dyn / "run_opt.py"),
        "data=video_vipe",
        "run_opt=True",
        "run_vis=False",
        "data.seq=clip",
        "gpu=0",
        "is_static=False",
        f"data.root={work}",
        f"data.vipe_dir={output}",
        f"hydra.run.dir={dyn_run}",
    ]
    log = output / "dynhamr.log"
    status = run(args, log, cwd=dyn, env=env)
    if status:
        tracks = dyn_run / "track_info.json"
        if not tracks.is_file() or json.loads(tracks.read_text())["tracks"]:
            raise RuntimeError(f"CHORD Dyn-HaMR exited with status {status}. See {log}")
        candidates = _short_track_ids(work / "dynhamr/track_preds/clip")
        if candidates:
            short_log = output / "dynhamr-short-tracks.log"
            ids = "-".join(candidates)
            status = run([*args, f"data.track_ids='{ids}'"], short_log, cwd=dyn, env=env)
            if status:
                raise RuntimeError(f"CHORD Dyn-HaMR exited with status {status}. See {short_log}")
        else:
            return {
                "tracks": tracks,
                "vipe_pose": output / "pose/clip.npz",
                "vipe_intrinsics": output / "intrinsics/clip.npz",
            }
    return native_files(output, staged)


def _short_track_ids(directory):
    # Dyn-HaMR's automatic selection requires more than 60 frames. Its
    # explicit track selection supports shorter tracks with temporal evidence.
    return sorted(
        track.name
        for track in directory.glob("*")
        if track.name.isdecimal() and len(list(track.glob("*_keypoints.json"))) >= 2
    )
