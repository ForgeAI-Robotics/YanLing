"""One task identifier and a validated media contract for all routes."""

import fcntl
import hashlib
import json
import os
import re
import subprocess
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

ROUTES = ("search", "generate", "interaction")


def task_workspace(root, prompt, name=None):
    """Reuse a task by explicit identity/alias or exact normalized prompt, under a lock."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    normalized = " ".join(unicodedata.normalize("NFKC", prompt).split()).casefold()
    key = task_id(prompt, name)
    with (root / ".tasks.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        records = [(p, json.loads(p.read_text())) for p in sorted(root.glob("*/task.json"))]
        selected = next(
            ((p, d) for p, d in records if name and key in [d["task"], *d.get("aliases", [])]),
            None,
        )
        if selected is None:
            selected = next(
                ((p, d) for p, d in records if normalized in d.get("normalized_prompts", [])),
                None,
            )
        if selected:
            path, data = selected
        else:
            directory = root / key
            if directory.exists():
                key += "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                directory = root / key
            directory.mkdir()
            path = directory / "task.json"
            data = {
                "schema": "yanling.task.v2",
                "task": key,
                "aliases": [],
                "prompts": [],
                "normalized_prompts": [],
            }
        if key != data["task"] and key not in data["aliases"]:
            data["aliases"].append(key)
        if prompt not in data["prompts"]:
            data["prompts"].append(prompt)
        if normalized not in data["normalized_prompts"]:
            data["normalized_prompts"].append(normalized)
        write_json(path, data)
        return path.parent


def pipeline_run(root, prompt, name=None, run_directory=None):
    """Allocate or resume one end-to-end execution belonging to one task."""
    task = task_workspace(root, prompt, name)
    if run_directory:
        run = Path(run_directory).resolve()
        if run.parent != task / "runs" or not (run / "run.json").is_file():
            raise ValueError("Run directory must be an existing run belonging to this task")
    else:
        now = datetime.now(timezone.utc)
        while True:
            run = task / "runs" / now.strftime("%Y%m%dT%H%M%S.%fZ")
            try:
                run.mkdir(parents=True, exist_ok=False)
                break
            except FileExistsError:
                now += timedelta(microseconds=1)
        write_json(
            run / "run.json",
            {
                "schema": "yanling.run.v1",
                "task": task.name,
                "prompt": prompt,
                "run": run.name,
                "status": "created",
            },
        )
    write_json(
        task / "latest.json",
        {"run": str(run.relative_to(task)), "manifest": str((run / "run.json").relative_to(task))},
    )
    return task, run


def containing_run(path):
    """Recover run identity from a stage handoff without creating another run."""
    for parent in Path(path).resolve().parents:
        if (parent / "run.json").is_file() and parent.parent.name == "runs":
            return parent
    return None


def task_run(root, prompt, stage, route, name=None, work=None, run_directory=None):
    """Allocate a stage attempt inside the shared pipeline run."""
    if work and not run_directory:
        run_directory = containing_run(work)
    task, run = pipeline_run(root, prompt, name, run_directory)
    parent = run / stage / route
    if work:
        intermediate = Path(work).resolve()
        if not intermediate.is_relative_to(parent) or intermediate.name != "intermediate":
            raise ValueError(
                "--work must name an intermediate directory inside this run/stage/route"
            )
    else:
        intermediate = parent / "intermediate"
        if intermediate.exists():
            # Failed retries remain inside this pipeline run, without overwriting evidence.
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            intermediate = parent / "intermediate" / "attempts" / stamp / "intermediate"
    intermediate.mkdir(parents=True, exist_ok=True)
    # Publication identity belongs to the route, never to a retry workspace.
    public = parent / "results"
    public.mkdir(exist_ok=True)
    (intermediate / "prompt.txt").write_text(prompt.strip() + "\n", encoding="utf-8")
    return task, intermediate, public


def index_run(intermediate, public, status):
    """Index the stage attempt and the owning pipeline run using relative paths."""
    run = containing_run(intermediate)
    relative = intermediate.relative_to(run)
    route = run / relative.parts[0] / relative.parts[1]
    entry = {
        "status": status,
        "result": os.path.relpath(public / "result.json", route),
        "intermediate": os.path.relpath(intermediate, route),
    }
    state = json.loads((run / "run.json").read_text())
    state.setdefault("stages", {})["/".join(relative.parts[:2])] = {
        "status": status,
        "report": os.path.relpath(public / "result.json", run),
    }
    if state.get("status") in {"created", "stage_only"}:
        state["status"] = "stage_only"
    write_json(run / "run.json", state)
    write_json(route / "latest.json", entry)
    if status in {"media_ready", "reference_ready", "dataset_ready"}:
        write_json(route / "latest_ready.json", entry)
    else:
        (route / "latest_ready.json").unlink(missing_ok=True)


def task_id(prompt, name=None):
    text = unicodedata.normalize("NFKC", prompt).strip()
    if not text:
        raise ValueError("The task prompt must be nonempty")
    label = unicodedata.normalize("NFKD", name or text).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", label.lower())
    return slug.strip("-")[:48].rstrip("-") or "human-task"


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def probe(path):
    output = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,codec_name:format=duration",
            "-of",
            "json",
            str(path),
        ],
        text=True,
        timeout=30,
    )
    result = json.loads(output)
    streams = result["streams"]
    duration = float(result.get("format", {}).get("duration", 0))
    if not streams or streams[0]["width"] <= 0 or streams[0]["height"] <= 0 or duration <= 0:
        raise ValueError("Missing playable video track")
    return {**streams[0], "duration_s": duration, "sha256": sha256(path)}


def publish_video(source, destination):
    temporary = destination.with_name("." + destination.name)
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-y",
                "-i",
                str(source),
                "-map",
                "0:v:0",
                "-an",
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(temporary),
            ],
            check=True,
            timeout=180,
            stderr=subprocess.PIPE,
            text=True,
        )
        metadata = probe(temporary)
        temporary.replace(destination)
        return {"path": destination.name, **metadata}
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "Video conversion failed").strip()[-500:]
        raise ValueError(f"Cannot publish a complete video. {detail}") from exc
    finally:
        temporary.unlink(missing_ok=True)


def publish_clips(clips, results, prefix, report_directory):
    results.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".publishing-", dir=results) as scratch:
        staged = Path(scratch)
        videos = {
            label: publish_video(clip, staged / f"{prefix + '--' if prefix else ''}{label}.mp4")
            for label, clip in clips.items()
        }
        published = []
        backups = staged / "previous"
        backups.mkdir()
        try:
            for video in videos.values():
                name = video["path"]
                destination = results / name
                if destination.is_file():
                    (backups / name).hardlink_to(destination)
                (staged / name).replace(destination)
                published.append(destination)
                video["path"] = os.path.relpath(destination, report_directory)
        except OSError:
            for destination in published:
                previous = backups / destination.name
                if previous.is_file():
                    previous.replace(destination)
                else:
                    destination.unlink(missing_ok=True)
            raise
    return videos


def publish_route_report(output, directory, manifest):
    timestamp = containing_run(output).name
    report = {
        **manifest,
        "prompt": (output / "prompt.txt").read_text(encoding="utf-8").strip(),
        "run_report": os.path.relpath(output / "result.json", directory),
    }
    for key in ("video", "hand_video"):
        if manifest.get(key):
            media = manifest[key]
            report[key] = {**media, "path": os.path.relpath(output / media["path"], directory)}

    artifacts = {}
    provenance = dict(manifest.get("provenance", {}))
    if provenance.get("candidates"):
        artifacts["candidates"] = output / provenance["candidates"]
    if manifest["status"] == "media_ready" and provenance.get("interaction_validation") == "smplh_fit_only":
        folder = (output / provenance["engine_report"]).parent
        for name in ("task_plan", "fit", "selection", "inputs"):
            artifacts[name] = folder / f"{name}.json"
        report["preview_motion"] = os.path.relpath(folder / "motion.npz", directory)
    elif provenance.get("engine_report") and manifest["status"] == "media_ready":
        engine_path = output / provenance["engine_report"]
        engine = json.loads(engine_path.read_text(encoding="utf-8"))
        accepted = engine_path.parent / engine["attempt"]
        artifacts.update(
            task_plan=accepted / "plan.json",
            geometry_assessment=accepted / "geometry_assessment.json",
            generation=accepted / "generation.json",
            asset_manifest=engine_path.parent / "assets" / "assets.json",
            scene_graph=engine_path.parent / "scene_graph.json",
        )
        grasp_provenance = engine_path.parent / "grasp_provenance.json"
        if grasp_provenance.is_file():
            artifacts["grasp_provenance"] = grasp_provenance
        report["motion_files"] = {
            label: os.path.relpath(accepted / filename, directory)
            for label, filename in (
                ("smplx_motion", "smplx_motion.npz"),
                ("object_states", "object_states.npz"),
            )
        }
        report["scene_file"] = os.path.relpath(
            engine_path.parent / "assets" / "scene.xml", directory
        )
        report["handoff_sha256"] = {
            name: sha256(directory / name)
            for name in (*report["motion_files"].values(), report["scene_file"])
        }
    for label, source in artifacts.items():
        name = f"{label.replace('_', '-')}.json"
        write_json(directory / name, json.loads(source.read_text(encoding="utf-8")))
        artifacts[label] = name
    if artifacts:
        report["artifacts"] = artifacts
    for key in ("engine_report", "hand_detail", "candidates"):
        if provenance.get(key):
            provenance[key] = (
                artifacts["candidates"]
                if key == "candidates"
                else os.path.relpath(output / provenance[key], directory)
            )
    if provenance:
        report["provenance"] = provenance
    report["run"] = timestamp
    write_json(directory / "result.json", report)
    index_run(output, directory, manifest["status"])
