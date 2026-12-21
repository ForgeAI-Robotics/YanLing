"""YanLing stage 1: prompt to a human reference video or a diagnostic manifest."""

import argparse
from pathlib import Path

from .artifacts import (
    ROUTES,
    publish_clips,
    publish_route_report,
    task_run,
    write_json,
)
from .settings import DEFAULT_REGISTRY, ROOT, registry


def execute(
    route,
    prompt,
    runs,
    config,
    task_name=None,
    plan_only=False,
    input_video=None,
    *,
    results=None,
    video_provider=None,
    perception_config=None,
    gpu=None,
    run_directory=None,
):
    if plan_only and route != "interaction":
        raise ValueError("--plan-only applies to the interaction route")
    if input_video and route not in ("search", "interaction"):
        raise ValueError("--input-video applies to the search or interaction route")
    settings = registry(config)
    results = (results if results is not None else runs.parent / "results").resolve()
    task_root, output, directory = task_run(
        results, prompt, "text-to-video", route, task_name, run_directory=run_directory
    )
    task = task_root.name
    manifest = {
        "schema": 1,
        "stage": "text-to-video",
        "task": task,
        "route": route,
        "status": "running",
        "video": None,
        "human_motion_validation": "pending_review",
    }
    result_path = output / "result.json"
    write_json(result_path, manifest)
    try:
        if route == "search":
            from .routes.search import search

            if input_video:
                source, metadata = (
                    input_video.resolve(),
                    {"source": str(input_video.resolve()), "provider": "user_supplied"},
                )
            else:
                source, metadata = search(prompt, settings["search"], output)
            missing = "candidates_only" if metadata.get("candidate_count") else "no_candidates"
        elif route == "generate":
            from .routes.video import generate

            provider = video_provider or settings.get("default_video_provider", "veo")
            providers = settings.get("video_providers", {"veo": settings["video"]})
            if provider not in providers:
                raise ValueError(f"Unknown video provider: {provider}")
            selected = providers[provider]
            if provider == "wan" and selected["provider"] == "dashscope-wan":
                from .settings import local_wan_settings

                selected = local_wan_settings(selected)
            source, metadata = generate(prompt, selected, output)
            missing = "no_media"
        else:
            from .routes.interaction import generate

            source, metadata = generate(output, config, plan_only=plan_only, input_video=input_video,
                                        perception_config=perception_config, gpu=gpu)
            if metadata.get("interaction_stage") == "unsupported_request":
                missing = "unsupported_request"
            else:
                missing = "planned" if plan_only else "rejected_by_contact_checks"
        manifest["provenance"] = metadata
        if source is not None:
            prefix = ""
            clips = {"human": source}
            if metadata.get("hand_detail"):
                clips["hand-detail"] = output / metadata["hand_detail"]
            published = publish_clips(clips, directory, prefix, output)
            manifest["video"] = published["human"]
            if "hand-detail" in published:
                manifest["hand_video"] = published["hand-detail"]
            manifest["status"] = "media_ready"
            if metadata.get("interaction_validation") == "kinematic_contact":
                manifest["human_motion_validation"] = "kinematic_contact_passed"
        else:
            manifest["status"] = missing
    except Exception as exc:  # noqa: BLE001 - record route failures at the CLI boundary
        from .routes.video import MissingCredential

        status = "blocked_missing_credentials" if isinstance(exc, MissingCredential) else "failed"
        manifest.update(status=status, error=f"{type(exc).__name__}: {exc}")
    write_json(result_path, manifest)
    publish_route_report(output, directory, manifest)
    return result_path, manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--route", choices=ROUTES, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--task-name")
    parser.add_argument("--video-provider", help="Provider name in config/models.json")
    parser.add_argument(
        "--runs",
        type=Path,
        default=ROOT / "runs",
        help="Deprecated compatibility argument; all artifacts live under --results",
    )
    parser.add_argument("--run-directory", type=Path, help="Join an existing end-to-end run")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--config", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--input-video", type=Path, help="Source clip for search, or partially visible third-person recording for interaction")
    parser.add_argument("--gpu", help="GPU for video-conditioned interaction")
    args = parser.parse_args()
    result, manifest = execute(**vars(args))
    published = manifest.get("video")
    location = (result.parent / published["path"]).resolve() if published else result
    print(f"{manifest['status']} {location}")
    if manifest.get("error"):
        print(manifest["error"])
    return 0 if manifest["status"] in {"media_ready", "planned", "candidates_only"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
