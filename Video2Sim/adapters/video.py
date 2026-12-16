"""Video-only ingress does not treat generated imagery as measured geometry."""

import json
from pathlib import Path

from Text2Video.artifacts import probe, sha256, task_id

from ..contracts import Demonstration


def read_manifest(source, route):
    path = Path(source).resolve()
    data = json.loads(path.read_text())
    if data.get("route") != route or data.get("status") != "media_ready":
        raise ValueError("Input must be a media_ready result from the selected route")
    for relative, digest in data.get("handoff_sha256", {}).items():
        artifact = (path.parent / relative).resolve(strict=True)
        if not artifact.is_relative_to(path.parent.parent) or sha256(artifact) != digest:
            raise ValueError("Published native handoff hash or location mismatch")
    video = (path.parent / data["video"]["path"]).resolve()
    metadata = probe(video)
    if data["video"].get("sha256") and metadata["sha256"] != data["video"]["sha256"]:
        raise ValueError("Published source video hash mismatch")
    return path, data, video, metadata


class VideoPort:
    route = None

    def load(self, source, *, prompt=None, name=None):
        path = Path(source).resolve()
        if path.suffix.lower() == ".json":
            manifest, data, video, media = read_manifest(path, self.route)
            prompt = prompt or data.get("prompt", "")
            name = name or data.get("task")
            provenance = data.get("provenance", {})
        else:
            manifest, video, media, provenance = None, path, probe(path), {}
        if not prompt:
            raise ValueError("A task prompt is required for video-only inputs")
        return Demonstration(
            self.route,
            task_id(prompt, name),
            prompt,
            video,
            manifest,
            provenance={
                "media": media,
                "source": provenance,
                "geometry": "unobserved",
                "requires_body_and_hand_inference": True,
                "synthetic_video": self.route == "generate",
            },
        )


class SearchVideo(VideoPort):
    route = "search"


class GeneratedVideo(VideoPort):
    route = "generate"
