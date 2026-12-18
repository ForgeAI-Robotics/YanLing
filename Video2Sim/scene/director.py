"""Astra-assisted scene analysis with explicit SDK and signed-in CLI transports."""

import base64
import copy
import json
import os
import time
from pathlib import Path
from subprocess import TimeoutExpired

from ..contracts import write_json
from .specification import validate

PROMPT = Path(__file__).parents[1] / "prompts/scene.txt"


def _with_asset_hints(instructions, config):
    hints = config.get("asset_hints")
    if not hints:
        return instructions
    return instructions + (
        "\nThese are available static geometries, not evidence of events or poses. "
        "If visible, use the exact object and part IDs and full dimensions supplied. "
        "Retain the observed motion, estimate poses from images and use one centered "
        "primitive on each listed part. Never output a mesh path. "
        + json.dumps(hints, ensure_ascii=True)
    )


def sdk_query(instructions, payload, images, settings, client=None):
    from openai import OpenAI, OpenAIError

    api = settings["api"]
    model = os.getenv(api["model_env"])
    if not model:
        raise ValueError(f"Set {api['model_env']} to a model supported by the configured endpoint")
    if client is None:
        key = os.getenv(api["key_env"])
        if not key:
            raise ValueError(f"Missing {api['key_env']}; Codex credentials are not extracted")
        client = OpenAI(
            api_key=key,
            base_url=os.getenv(api["base_url_env"], "https://api.openai.com/v1"),
            timeout=api.get("timeout_seconds", 180),
            max_retries=api.get("max_retries", 2),
        )
    content = [{"type": "input_text", "text": json.dumps(payload)}]
    for p in images:
        encoded = base64.b64encode(Path(p).read_bytes()).decode("ascii")
        content.append({"type": "input_image", "image_url": "data:image/jpeg;base64," + encoded})
    try:
        response = client.responses.create(
            model=model,
            instructions=instructions,
            input=[{"role": "user", "content": content}],
            text={"format": {"type": "json_object"}},
        )
    except OpenAIError as error:
        raise RuntimeError("The configured scene SDK request failed") from error
    return json.loads(response.output_text)


def request_validated(instructions, payload, images, config, output, validator):
    output.mkdir(parents=True, exist_ok=True)
    feedback = None
    for i in range(config.get("max_repairs", 2) + 1):
        folder = output / f"attempt_{i:02d}"
        folder.mkdir()
        remaining = config.get("deadline_monotonic", float("inf")) - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Automatic repair deadline reached")
        transport = copy.deepcopy(config)
        transport["timeout_seconds"] = min(config.get("timeout_seconds", 240), remaining)
        if "api" in transport:
            transport["api"]["max_retries"] = 0
            transport["api"]["timeout_seconds"] = min(
                transport["api"].get("timeout_seconds", 180), remaining
            )
        request = {**payload, "validation_feedback": feedback}
        try:
            if config["provider"] == "openai-sdk":
                result = sdk_query(instructions, request, images, transport)
            elif config["provider"] == "codex-cli":
                from Text2Video.director import query

                result = query(instructions, request, transport, folder, images=images)
            else:
                raise RuntimeError("Scene director provider must be openai-sdk or codex-cli")
            if not isinstance(result, dict):
                raise TypeError("Director must return a JSON object")
            write_json(folder / "proposal.json", result)
            validator(result)
        except (ValueError, KeyError, TypeError) as error:
            feedback = str(error)
            write_json(folder / "validation.json", {"accepted": False, "error": feedback})
        else:
            write_json(folder / "validation.json", {"accepted": True})
            return result
    raise ValueError("Director proposals failed validation: " + str(feedback))


def analyze_contacts(prompt, images, duration, config, output, catalog=None, repair_feedback=None):
    from .contact_process import PROMPT as contact_prompt
    from .contact_process import validate_process

    def check(result):
        validate_process(result, duration, catalog)
        if repair_feedback:
            from .revision import validate_revision

            validate_revision(
                result, repair_feedback.get("previous_process"), [Path(p).name for p in images]
            )

    result = request_validated(
        _with_asset_hints(contact_prompt.read_text(), config),
        {
            "task": prompt,
            "duration_s": duration,
            "native_catalog": catalog,
            "repair_feedback": repair_feedback,
            "frame_order": [Path(p).name for p in images],
        },
        images,
        config,
        output,
        check,
    )
    write_json(output / "contact_process.json", result)
    return result


def analyze(
    prompt, images, duration, config, output, anchors=None, process=None, repair_feedback=None
):
    from .contact_process import bind_scene

    if process is None:
        process = analyze_contacts(prompt, images, duration, config, output / "contact_analysis")

    def validate_proposal(result):
        validate(result, duration)
        bind_scene(result, process, config.get("contact_minimum_confidence", 0.7))

    return request_validated(
        _with_asset_hints(PROMPT.read_text(), config),
        {
            "task": prompt,
            "duration_s": duration,
            "human_anchors": anchors,
            "contact_process": process,
            "repair_feedback": repair_feedback,
            "frame_order": [Path(p).name for p in images],
        },
        images,
        config,
        output / "asset_construction",
        validate_proposal,
    )


def review_tabletop_release(process, images, duration, config, output):
    """One optional three-frame check for a missing final tabletop separation."""
    from .contact_process import validate_process

    if process.get("releases") or len(images) < 3 or not config.get("review_tabletop_release", True):
        return process
    contacts = [e for e in process["events"] if e["object"] != "ground"]
    if len(contacts) != 1:
        return process
    grip = contacts[0]
    hints = config.get("asset_hints", [])
    cylinders = {h["object"] for h in hints if h.get("shape") == "cylinder"}
    supports = {o["id"] for o in process["objects"] if o["role"] == "interaction_dependency"}
    if (
        grip["object"] not in cylinders
        or len(supports) != 1
        or grip["kind"] not in ("grasp", "carry")
        or grip["effector"] not in ("left_hand", "right_hand")
        or grip["status"] != "observed"
        or grip["confidence"] < 0.9
        or not grip.get("image_anchor")
        or not 0.22 <= duration - grip["end_s"] <= 0.55
    ):
        return process

    frames = images[-3:]
    names = [Path(path).name for path in frames]
    support = next(iter(supports))

    def check(record):
        if record.get("verdict") not in ("attached", "detached", "uncertain"):
            raise ValueError("Unknown separation verdict")
        if record["verdict"] == "detached" and (
            record.get("confirmation_frame") != names[-1]
            or record.get("support") != support
            or not isinstance(record.get("evidence"), str)
            or not record["evidence"].strip()
        ):
            raise ValueError("Missing final visual separation evidence")

    try:
        answer = request_validated(
            (PROMPT.parent / "tabletop_release.txt").read_text(),
            {"frames": names, "hand": grip["effector"], "object": grip["object"], "support": support},
            frames,
            {**config, "max_repairs": 0},
            output,
            check,
        )
        if answer["verdict"] != "detached":
            return process
        release = {
            "grasp_event": grip["id"],
            "destination": support,
            "time_s": duration,
            "evidence": answer["evidence"] + " Final sample is an upper bound only.",
        }
        revised = {**process, "releases": [release]}
        validate_process(revised, duration)
    except (OSError, RuntimeError, TimeoutExpired, TimeoutError, ValueError) as error:
        write_json(output / "unverified.json", {"error_type": type(error).__name__})
        return process
    write_json(output / "contact_process.json", revised)
    return revised


def analyze_demonstration(prompt, images, duration, config, output, anchors):
    """Freeze source contact evidence before asking for object-local geometry."""
    process = analyze_contacts(prompt, images, duration, config, output / "contact_analysis")
    process = review_tabletop_release(process, images, duration, config, output / "release_review")
    scene = analyze(prompt, images, duration, config, output, anchors=anchors, process=process)
    return process, scene


def orient_scene(
    proposal,
    images,
    source_times,
    camera_directory,
    image_size,
    config,
    output,
    *,
    actor_joints,
    actor_times,
):
    """Localize visible points independently from the scene's proposed heading."""
    import numpy as np

    from .orientation import PROMPT as orientation_prompt
    from .orientation import camera_reprojection, cameras, landmarks, solve, validate_evidence

    output.mkdir(parents=True, exist_ok=True)
    objects = [obj for obj in proposal["objects"] if obj["mobility"] != "free"]
    if not objects:
        return proposal, {"mode": "no_grounded_objects", "objects": {}}
    frames = {Path(p).name: int(Path(p).stem.split("_")[1]) for p in images}
    transport = copy.deepcopy(config)
    transport["timeout_seconds"] = min(config.get("timeout_seconds", 240), 90)
    transport["max_repairs"] = min(config.get("max_repairs", 2), 1)
    deadline = min(config.get("deadline_monotonic", float("inf")), time.monotonic() + 150)
    transport["deadline_monotonic"] = deadline
    try:
        with (
            np.load(camera_directory / "global_pose.npz", allow_pickle=False) as raw,
            np.load(camera_directory / "camera_pose.npz", allow_pickle=False) as image,
        ):
            camera = cameras(raw, image, actor_joints[0, 0])
            image_joints = image["image_joints"]
        if any(len(channel) != len(source_times) for channel in camera):
            raise ValueError("GVHMR camera observations do not share the source timeline")
        alignment = camera_reprojection(
            camera, actor_joints, actor_times, source_times, image_joints, image_size
        )
        if not alignment["passed"]:
            return proposal, {
                "mode": "camera_reprojection_failed",
                "camera": alignment,
                "objects": {obj["id"]: {"status": "unverified"} for obj in objects},
            }
        response = request_validated(
            orientation_prompt.read_text(),
            {
                "objects": [
                    {"id": obj["id"], "label": obj.get("label", obj["id"]), "parts": landmarks(obj)}
                    for obj in objects
                ],
                "frames": [
                    {"file": name, "time_s": float(source_times[index])}
                    for name, index in frames.items()
                ],
            },
            images,
            transport,
            output,
            lambda result: validate_evidence(result, objects, frames),
        )
        corrected, results = solve(
            proposal, response["observations"], frames, source_times, (*camera, image_size)
        )
        validate(corrected, float(source_times[-1]))
    except (OSError, RuntimeError, TimeoutExpired, ValueError) as error:
        return proposal, {
            "mode": "visual_orientation_unavailable",
            "error_type": type(error).__name__,
            "objects": {obj["id"]: {"status": "unverified"} for obj in objects},
        }
    return corrected, {
        "mode": "astra_landmarks_gvhmr_reprojection",
        "camera": alignment,
        "objects": results,
    }
