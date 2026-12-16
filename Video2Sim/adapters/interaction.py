"""Structured animation ingress: preserve 3D body, fingers and native objects."""

import json
import xml.etree.ElementTree as ET
from dataclasses import replace

import numpy as np

from Text2Video.artifacts import task_id

from ..contracts import Demonstration, validate_motion
from .video import read_manifest


class InteractionAnimation:
    def load(self, source, *, prompt=None, name=None):
        path, data, video, media = read_manifest(source, "interaction")
        motion = data.get("motion_files", {})
        required = [motion.get("smplx_motion"), motion.get("object_states"), data.get("scene_file")]
        if not all(required):
            raise ValueError(
                "Interaction requires SMPL-X, object-state and scene handoffs; no silent video fallback"
            )
        paths = [(path.parent / p).resolve() for p in required]
        for p in paths:
            if not p.is_file():
                raise FileNotFoundError(p)
        legacy = {}
        native_grasp = None
        plan_path = data.get("artifacts", {}).get("task_plan")
        if plan_path:
            plan = json.loads((path.parent / plan_path).read_text())
            if plan.get("intent", {}).get("operator") == "palm_push":
                from Text2Video.interaction.generic_scene import validate_push_request

                validate_push_request(prompt or data["prompt"])
            if "bin_position" in plan and "bin_yaw_rad" in plan:
                legacy = {
                    "bin": {"position_m": plan["bin_position"], "yaw_rad": plan["bin_yaw_rad"]}
                }
        generation_path = data.get("artifacts", {}).get("generation")
        if plan_path and generation_path:
            generation = json.loads((path.parent / generation_path).read_text())
            enclosure = generation.get("animated_grasp_enclosure", {})
            if enclosure.get("accepted"):
                samples = enclosure.get("sampled_frames") or []
                palm_support = bool(samples) and all(
                    (sample.get("palm_wrap") or {}).get("accepted", False) for sample in samples
                )
                with np.load(paths[1], allow_pickle=False) as states:
                    if "detachment_frame" in states and "fps" in states:
                        native_grasp = {
                            "side": plan.get("intent", {}).get("hand"),
                            "start_s": 0.0,
                            "opening_start_s": float(states["release_frame"]) / float(states["fps"])
                            if "release_frame" in states
                            else None,
                            "destination": plan.get("intent", {}).get("destination"),
                            "end_s": float(states["detachment_frame"]) / float(states["fps"]),
                            "source": "source_animation_mesh_enclosure_and_explicit_detachment",
                            "palm_supported": palm_support,
                            "medial_until_s": plan["windows"]["hand_in"][0]
                            if plan.get("intent", {}).get("object") in ("bottle", "can") else None,
                        }
        return Demonstration(
            "interaction",
            task_id(name or data["task"]),
            prompt or data["prompt"],
            video,
            path,
            *paths,
            provenance={
                "media": media,
                "geometry": "source_animation",
                "native_grasp": native_grasp,
                "legacy_scene_placements": legacy,
                "requires_body_and_hand_inference": False,
                "validation": data.get("human_motion_validation", "unknown"),
            },
        )

    @staticmethod
    def human_motion(path):
        with np.load(path, allow_pickle=False) as raw:
            values = {k: raw[k] for k in raw.files}
        if "time_s" in values:
            return validate_motion(values)
        body, hands = values["local_axis_angle"], values["hand_axis_angle"]
        n = len(body)
        if body.shape != (n, 22, 3) or hands.shape != (n, 30, 3):
            raise ValueError("Unsupported interaction motion layout")
        return validate_motion(
            {
                "time_s": np.arange(n) / float(values["fps"]),
                "translation": values["transl"],
                "root_axis_angle": body[:, 0],
                "body_axis_angle": body[:, 1:].reshape(n, 63),
                "hand_axis_angle": hands.reshape(n, 2, 45),
                "hand_observed": np.ones((n, 2), bool),
                "betas": values["betas"].reshape(-1),
                "gender": str(values["gender"]),
                "up_axis": "z",
                "hand_provenance": "provided_animation_not_video_detection",
                "hand_model": "smplx_native",
            }
        )


def placed_scene(bundle, output):
    """Recover explicit placement metadata omitted by legacy animation XML exports."""
    from ..scene.build import numbers, portable_tree

    placements = bundle.provenance.get("legacy_scene_placements", {})
    if not placements:
        return bundle
    tree = portable_tree(bundle.scene, output / "assets", "native_")
    for name, pose in placements.items():
        body = tree.find(f"worldbody/body[@name='{name}']")
        if body is None:
            raise ValueError("Placement references a missing native body")
        yaw = pose["yaw_rad"]
        body.set("pos", numbers(pose["position_m"]))
        body.set("quat", numbers([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]))
    path = output / "native_source.xml"
    ET.ElementTree(tree).write(path, encoding="utf-8", xml_declaration=True)
    return replace(bundle, scene=path)
