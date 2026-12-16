"""One request, one run, automatic video-to-simulation handoff and resumable stages."""

import fcntl
import json
import os
import shutil
import traceback
from datetime import datetime, timezone
from pathlib import Path

from Text2Video.artifacts import ROUTES, pipeline_run, sha256, write_json
from Text2Video.settings import DEFAULT_REGISTRY, ROOT

STAGES = ("text-to-video", "video-to-sim", "data-augment")
READY = ("media_ready", "reference_ready", "dataset_ready")


def source_order(prompt, input_video):
    if input_video:
        return ["search"]
    text = prompt.casefold()
    if "pedal" in text and any(item in text for item in ("paper", "rubbish", "bottle", "cola can", "soda can", "beverage can")) and "bin" in text:
        return ["interaction", "search", "generate"]
    if "palm" in text and any(word in text for word in ("push", "press")) and any(
        obj in text for obj in ("panel", "door", "drawer", "button")
    ):
        return ["interaction", "search", "generate"]
    return ["search", "generate", "interaction"]


def summarize(run, state):
    """Separate completed execution, accepted references, and missing dependencies."""
    request = state["request"]
    target, wanted = {
        "video": ("text-to-video", "media_ready"),
        "simulation": ("video-to-sim", "reference_ready"),
        "augmentation": ("data-augment", "dataset_ready"),
    }[request["stop_after"]]
    entries = [state["stages"].get(f"{target}/{route}", {}) for route in request["routes"]]
    count = sum(entry.get("status") == wanted for entry in entries)
    previews = []
    for entry in entries:
        path = run / entry.get("report", "missing")
        report = json.loads(path.read_text()) if path.is_file() else {}
        previews.append(
            bool(
                report.get("preview_available")
                or report.get("video")
                or report.get("accepted", 0) > 0
                or entry.get("status") == wanted
            )
        )
    has_diagnostic_replay = False
    if target == "data-augment":
        for route in request["routes"]:
            upstream = state["stages"].get(f"video-to-sim/{route}", {})
            report = run / upstream.get("report", "missing")
            if report.is_file() and json.loads(report.read_text()).get("preview_available"):
                has_diagnostic_replay = True
                break
    if count == len(entries) or (request.get("automatic") and count):
        status = "complete"
    elif count or any(entry.get("status") == "dataset_partial" for entry in entries):
        status = "partial"
    elif any(previews) or has_diagnostic_replay:
        status = "rejected"
    elif any(entry.get("status") == "failed" for entry in state["stages"].values()):
        status = "failed"
    else:
        status = "blocked"
    completed = [
        stage for stage, ready in zip(STAGES, READY, strict=True)
        if any(state["stages"].get(f"{stage}/{route}", {}).get("status") == ready
               for route in request["routes"])
    ]
    state.update(
        status=status,
        completed_routes=count,
        requested_through=target,
        completed_through=completed[-1] if completed else None,
        execution_completed=any(previews) if request.get("automatic") else all(previews),
    )
    return state


def execute(
    prompt=None,
    *,
    task_name=None,
    routes=None,
    results=None,
    resume=None,
    input_video=None,
    video_provider=None,
    config=None,
    scene_config=None,
    scene_spec=None,
    gpu="0",
    stop_after=None,
    automatic=None,
    augment_count=None,
    augment_seed=None,
):
    results = Path(results or ROOT / "results").resolve()
    if resume:
        resume = Path(resume).resolve()
        original = json.loads((resume / "run.json").read_text())
        if original.get("status") == "historical":
            raise ValueError("Historical imports are read-only evidence; start a new pipeline run")
        prompt = prompt or original["prompt"]
        if prompt != original["prompt"]:
            raise ValueError("Changed prompt requires a new run")
        task_name = original["task"]
    if not prompt:
        raise ValueError("Provide --prompt for a new run")
    task, run = pipeline_run(results, prompt, task_name, resume)
    with (run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = json.loads((run / "run.json").read_text())
        previous = state.get("request", {})
        if automatic is None:
            automatic = previous.get("automatic", False)
        if stop_after is None:
            stop_after = previous.get("stop_after", "simulation")
        routes = list(
            routes
            or previous.get("routes")
            or (source_order(prompt, input_video) if automatic else ROUTES)
        )
        augment_count = previous.get("augment_count", 4) if augment_count is None else augment_count
        augment_seed = previous.get("augment_seed", 42) if augment_seed is None else augment_seed
        if not 1 <= augment_count <= 128 or augment_seed < 0:
            raise ValueError("Augmentation count must be in [1, 128] and seed must be nonnegative")
        if not routes or any(route not in ROUTES for route in routes):
            raise ValueError("Unknown source route")
        if input_video and not {"search", "interaction"}.intersection(routes):
            raise ValueError("--input-video requires the search or interaction route")
        inputs = run / "inputs"
        inputs.mkdir(exist_ok=True)
        configs = run / "configuration"
        configs.mkdir(exist_ok=True)
        for src, name in [
            (config or DEFAULT_REGISTRY, "models.json"),
            (scene_config or ROOT / "config/video2sim.json", "video2sim.json"),
        ]:
            destination = configs / name
            if not destination.exists():
                shutil.copyfile(src, destination)
            elif (config if name == "models.json" else scene_config) and Path(
                src
            ).read_bytes() != destination.read_bytes():
                raise ValueError("Changed configuration requires a new run")
        if input_video:
            source = Path(input_video).resolve()
            destination = inputs / ("source" + source.suffix.lower())
            if previous and previous.get("input_video") != str(destination.relative_to(run)):
                raise ValueError("Changed input video requires a new run")
            if destination.exists() and sha256(destination) != sha256(source):
                raise ValueError("Changed input video requires a new run")
            if not destination.exists():
                shutil.copyfile(source, destination)
            input_video = destination
        elif previous.get("input_video"):
            input_video = run / previous["input_video"]
        if scene_spec:
            destination = inputs / "scene_spec.json"
            if previous and previous.get("scene_spec") != str(destination.relative_to(run)):
                raise ValueError("Changed scene specification requires a new run")
            if destination.exists() and destination.read_bytes() != Path(scene_spec).read_bytes():
                raise ValueError("Changed scene specification requires a new run")
            if not destination.exists():
                shutil.copyfile(scene_spec, destination)
            scene_spec = destination
        elif previous.get("scene_spec"):
            scene_spec = run / previous["scene_spec"]
        snapshots = [configs / "models.json", configs / "video2sim.json"]
        snapshots.extend(path for path in (input_video, scene_spec) if path)
        input_hashes = {str(path.relative_to(run)): sha256(path) for path in snapshots}
        if previous.get("input_sha256") and previous["input_sha256"] != input_hashes:
            raise ValueError("An input snapshot changed since this run started")
        video_provider = video_provider or previous.get("video_provider")
        if previous and (
            routes != previous["routes"]
            or video_provider != previous.get("video_provider")
            or automatic != previous.get("automatic", False)
            or (
                any(key.startswith("data-augment/") for key in state.get("stages", {}))
                and (
                    augment_count != previous.get("augment_count")
                    or augment_seed != previous.get("augment_seed")
                )
            )
        ):
            raise ValueError("Changed routes/provider require a new run")
        state.update(
            status="running",
            request={
                "routes": routes,
                "automatic": automatic,
                "video_provider": video_provider,
                "input_video": str(input_video.relative_to(run)) if input_video else None,
                "scene_spec": str(scene_spec.relative_to(run)) if scene_spec else None,
                "input_sha256": input_hashes,
                "stop_after": stop_after,
                "augment_count": augment_count,
                "augment_seed": augment_seed,
                "gpu": str(gpu),
            },
        )
        state.pop("selected_route", None)
        state.pop("error", None)
        state.setdefault("stages", {})
        write_json(run / "run.json", state)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

        def event(stage, route, status, report, upstream=None):
            entry = {
                "status": status,
                "report": str(report.relative_to(run)),
                "report_sha256": sha256(report),
            }
            if upstream:
                entry["upstream_sha256"] = sha256(upstream)
            stage_index = STAGES.index(stage)
            descendants = STAGES[stage_index + 1:]
            if descendants:
                old = state["stages"].get(f"{descendants[0]}/{route}", {})
                if status != READY[stage_index] or (
                    old.get("upstream_sha256") != entry["report_sha256"]
                ):
                    for stale in descendants:
                        state["stages"].pop(f"{stale}/{route}", None)
                        (run / stale / route / "latest_ready.json").unlink(missing_ok=True)
            state["stages"][f"{stage}/{route}"] = entry
            with (run / "events.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            "time": datetime.now(timezone.utc).isoformat(),
                            "stage": stage,
                            "route": route,
                            **entry,
                        }
                    )
                    + "\n"
                )
            write_json(run / "run.json", state)

        def ready(stage, route, expected, upstream=None):
            old = state["stages"].get(f"{stage}/{route}", {})
            if old.get("status") != expected:
                return None
            path = run / stage / route / "results/result.json"
            try:
                if not path.resolve().is_relative_to(run / stage / route):
                    return None
                if old.get("report_sha256") and sha256(path) != old["report_sha256"]:
                    return None
                if upstream and old.get("upstream_sha256") != sha256(upstream):
                    return None
                data = json.loads(path.read_text())
                if data.get("status") == expected:
                    if data.get("motion_files") and not data.get("handoff_sha256"):
                        return None
                    artifacts = list(data.get("files", {}).values())
                    artifacts += [data[k] for k in ("video", "hand_video") if data.get(k)]
                    artifacts += [
                        {"path": name, "sha256": digest}
                        for name, digest in data.get("handoff_sha256", {}).items()
                    ]
                    if all(
                        (path.parent / item["path"]).resolve().is_relative_to(run / stage / route)
                        and (path.parent / item["path"]).is_file()
                        and (
                            not item.get("sha256")
                            or sha256(path.parent / item["path"]) == item["sha256"]
                        )
                        for item in artifacts
                    ):
                        return path
            except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError):
                return None
            return None

        def stage_call(stage, route, action, /, *args, upstream=None, **kwargs):
            try:
                return action(*args, **kwargs)
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                folder = run / stage / route
                diagnostic = folder / "intermediate/pipeline_errors"
                diagnostic.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
                failure = diagnostic / f"{stamp}.log"
                failure.write_text(traceback.format_exc())
                report = folder / "results/result.json"
                report.parent.mkdir(exist_ok=True)
                write_json(report, {
                    "status": "failed", "stage": stage, "route": route,
                    "reason": f"{type(exc).__name__}: {exc}",
                    "diagnostic": str(failure.relative_to(run)),
                })
                (folder / "latest_ready.json").unlink(missing_ok=True)
                event(stage, route, "failed", report, upstream)
                return None

        try:
            for route in routes:
                video = ready("text-to-video", route, "media_ready")
                if video is None:
                    from Text2Video.__main__ import execute as make_video

                    built = stage_call(
                        "text-to-video", route, make_video,
                        route, prompt, run, configs / "models.json",
                        task_name=task.name,
                        input_video=input_video if route in ("search", "interaction") else None,
                        results=results,
                        video_provider=video_provider,
                        **({"perception_config": configs / "video2sim.json", "gpu": gpu}
                           if input_video and route == "interaction" else {}),
                        run_directory=run,
                    )
                    if built is None:
                        continue
                    _, manifest = built
                    video = run / "text-to-video" / route / "results/result.json"
                    event("text-to-video", route, manifest["status"], video)
                    if manifest["status"] != "media_ready":
                        continue
                if stop_after == "video":
                    if automatic:
                        state["selected_route"] = route
                        break
                    continue
                report = ready("video-to-sim", route, "reference_ready", video)
                if report is None:
                    from Video2Sim.pipeline import run as reconstruct

                    # Resume inside the existing stage workspace so dependency-aware caches
                    # can retain expensive inference and retargeting evidence after a scene fix.
                    prior = state["stages"].get(f"video-to-sim/{route}", {})
                    prior_report = run / prior.get("report", "missing")
                    resume_work = None
                    if prior_report.is_file():
                        try:
                            prior_data = json.loads(prior_report.read_text())
                        except (OSError, ValueError):
                            prior_data = {}
                        candidate = Path(
                            prior_data.get(
                                "work_directory", prior_report.parent.parent / "intermediate"
                            )
                        ).resolve()
                        if (
                            candidate.is_relative_to(run / "video-to-sim" / route)
                            and candidate.name == "intermediate"
                            and candidate.exists()
                        ):
                            resume_work = str(candidate)
                    result = stage_call(
                        "video-to-sim", route, reconstruct,
                        route, video, upstream=video,
                        prompt=prompt,
                        name=task.name,
                        config=configs / "video2sim.json",
                        gpu=gpu,
                        scene_spec=scene_spec,
                        results=results,
                        run_directory=run,
                        work=resume_work,
                    )
                    if result is None:
                        continue
                    report = run / "video-to-sim" / route / "results/result.json"
                    event("video-to-sim", route, result["status"], report, video)
                if json.loads(report.read_text()).get("status") != "reference_ready":
                    continue
                if stop_after != "augmentation":
                    if automatic:
                        state["selected_route"] = route
                        break
                    continue
                existing = ready("data-augment", route, "dataset_ready", report)
                if existing:
                    manifest = json.loads(existing.read_text())
                    if (
                        manifest["requested"] == augment_count
                        and manifest["seed"] == augment_seed
                        and manifest["source_sha256"] == sha256(report)
                    ):
                        if automatic:
                            state["selected_route"] = route
                            break
                        continue
                    raise ValueError("Changed augmentation settings or source requires a new run")
                from DataAugment.pipeline import generate

                generated = stage_call(
                    "data-augment", route, generate, report, upstream=report,
                    run=run,
                    results=results,
                    route=route,
                    count=augment_count,
                    seed=augment_seed,
                    preview=True,
                )
                if generated is None:
                    continue
                augmentation, result = generated
                event("data-augment", route, result["status"], augmentation, report)
                if automatic and result["status"] == "dataset_ready":
                    state["selected_route"] = route
                    break
            summarize(run, state)
        except BaseException as exc:
            state.update(
                status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                error=f"{type(exc).__name__}: {exc}",
            )
            (run / "failure.log").write_text(traceback.format_exc())
            raise
        finally:
            write_json(run / "run.json", state)
            lines = [f"# {task.name}", "", prompt, "", f"Status: {state['status']}", ""]
            for name, entry in state["stages"].items():
                lines.append(
                    f"- {name}: {entry['status']} — [{entry['report']}]({entry['report']})"
                )
            (run / "README.md").write_text("\n".join(lines) + "\n")
        return run, state
