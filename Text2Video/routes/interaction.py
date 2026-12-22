"""Launch the optional local motion runtime without importing it for API routes."""

import json
import os
import subprocess
import sys
from pathlib import Path

from ..settings import ROOT


def generate(
    output, registry_path, plan_only=False, input_video=None, perception_config=None, gpu=None
):
    env = dict(
        os.environ,
        YANLING_RUN_REGISTRY=str(registry_path.resolve()),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        MUJOCO_GL="disable",
        PYOPENGL_PLATFORM=os.environ.get("YANLING_HOI_GL", "egl"),
    )
    python = os.getenv("YANLING_HOI_PYTHON") or sys.executable
    files = output / "interaction"
    command = [
        python,
        "-m",
        "Text2Video.interaction.workflow",
        "--prompt-file",
        str(output / "prompt.txt"),
        "--output",
        str(files),
    ]
    if input_video is not None:
        folder = output / "video_condition"
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env.setdefault("WHOLEBODY_CHECKPOINTS", str(ROOT / "checkpoints/video-to-sim/runtime"))
        perception_python = os.environ.get("WHOLEBODY_PYTHON", sys.executable)
        with (output / "video_condition.log").open("w") as log:
            subprocess.run(
                [
                    perception_python,
                    "-m",
                    "Text2Video.interaction.video_condition",
                    str(Path(input_video).resolve(strict=True)),
                    str(folder),
                    str(perception_config or ROOT / "config/video2sim.json"),
                ],
                env=env,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        evidence = folder / "landmarks.npz"
        command.extend(["--video-condition", str(evidence)])
    if plan_only:
        command.append("--plan-only")
    with (output / "interaction.log").open("w") as log:
        process = subprocess.run(
            command, check=False, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
        )
    result_path = files / "interaction.json"
    if not result_path.is_file():
        raise RuntimeError(f"Interaction engine exited {process.returncode}; see interaction.log")
    result = json.loads(result_path.read_text())
    if process.returncode not in (0, 3):
        raise RuntimeError(result.get("error", "Interaction engine failed; see interaction.log"))
    media = files / result["video"] if result["accepted"] else None
    detail = (files / result["hand_detail"]).relative_to(output) if media else None
    return media, {
        **(
            {
                "video_condition": json.loads((evidence.parent / "source.json").read_text()),
                "video_fit": result.get("video_fit"),
            }
            if input_video is not None
            else {}
        ),
        "engine_report": str(result_path.relative_to(output)),
        "hand_detail": str(detail) if detail else None,
        "interaction_validation": result.get("interaction_validation"),
        "interaction_stage": result["stage"],
        "reason": result.get("reason"),
    }
