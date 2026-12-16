"""Check the selected runtime without downloading weights or running inference."""

import argparse
import importlib.util
import json
import os
import shutil
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def inspect(profile):
    video = profile == "video"
    pins = json.loads((ROOT / "environment/video2sim-versions.json").read_text())
    checks = {}
    versions = {}
    for name, expected in pins.items():
        if video or name in {"numpy", "scipy", "mujoco", "clarabel"}:
            try:
                actual = version(name)
            except PackageNotFoundError:
                actual = None
            versions[name] = {"installed": actual, "tested": expected}
            checks[name] = actual is not None
    try:
        if not video:
            os.environ.setdefault("MUJOCO_GL", "disable")
        from Video2Sim.runtime import prepare_graphics

        prepare_graphics()
        import mujoco

        mujoco.MjModel.from_xml_string("<mujoco/>")
        checks["mujoco_import"] = True
    except (ImportError, AttributeError, OSError, RuntimeError):
        checks["mujoco_import"] = False

    if video:
        cfg = json.loads((ROOT / "config/video2sim.json").read_text())
        for mod in ("hmr4d", "wholebody_umr", "onnxruntime"):
            checks[mod] = importlib.util.find_spec(mod) is not None
        for exe in ("ffmpeg", "ffprobe"):
            checks[exe] = shutil.which(exe) is not None
        chord = ROOT / cfg["perception"]["chord"]["runtime"]
        for name, path in {
            **cfg["models"],
            "robot": cfg["robot"],
            "chord": chord,
            "sam3": cfg["object_observation"]["sam3_checkpoint"],
            "controller": Path(cfg["boneseed_bundle"]) / "controller.ts",
            "controller_manifest": Path(cfg["boneseed_bundle"]) / "manifest.json",
        }.items():
            checks[name] = (ROOT / path).exists()
        if chord.is_file():
            runtime = json.loads(chord.read_text())
            for field in ("vipe_executable", "vipe_work_directory", "dynhamr_source"):
                checks[field] = bool(runtime.get(field)) and Path(runtime[field]).exists()
            checks["dynhamr_pythonpath"] = all(
                Path(path).exists() for path in runtime.get("dynhamr_pythonpath", [])
            )
        for kind in ("encoder", "decoder"):
            checks[f"sonic_{kind}"] = (
                ROOT / cfg["replay"]["actuation"]["sonic_dir"] / f"{kind}_batched.onnx"
            ).is_file()
    return {
        "profile": profile,
        "dependencies_found": all(checks.values()),
        "missing": [k for k, v in checks.items() if not v],
        "versions": versions,
        "version_differences": [k for k, v in versions.items() if v["tested"] != v["installed"]],
        "inference_tested": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("review", "video"))
    result = inspect(parser.parse_args().profile)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["dependencies_found"] else 1)
