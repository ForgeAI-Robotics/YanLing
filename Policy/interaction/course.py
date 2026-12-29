"""One fresh task run with a verified handoff between native training stages."""

import fcntl
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from Text2Video.artifacts import sha256, write_json

from .inputs import BASE, load, resolve_inputs
from .supervision import supervise

BOUNDARY = 21000
END = 24000
# Keep the original 24,000-tick cosine decay endpoint at tick 18,750.
DECAY = 18750 / BOUNDARY


@dataclass(frozen=True)
class Stage:
    stop: int
    interval: int
    policy_lr: float
    world_lr: float
    batch: int = 2048
    envs: int = 2048
    episode_seconds: int = 18


FOUNDATION = Stage(BOUNDARY, 1000, 5e-5, 2e-4)
CONTINUATION = Stage(END, 500, 5e-6, 2e-5)


def verified_parent(work, task):
    job = work / "foundation"
    request = load(job / "request.json")
    summary = load(job / "panel.json")
    row = summary["rows"][-1]
    path = job / "final.pt"
    if (
        request["task"] != task
        or request["inputs"]["base_actor"] != sha256(BASE)
        or summary["missing"]
        or [r["iteration"] for r in summary["rows"]]
        != list(range(FOUNDATION.interval, BOUNDARY + 1, FOUNDATION.interval))
        or row["iteration"] != BOUNDARY
        or row["sha256"] != sha256(path)
        or not path.samefile(job / "training" / f"ckpt_{BOUNDARY:07d}.pt")
    ):
        raise ValueError("Unverified training stage")
    return path


def stage_request(task, job, data, inputs, parent):
    from .environment import BODY, MOTORS

    continuation = job.name == "continuation"
    if job.name not in ("foundation", "continuation") or continuation != (parent is not None):
        raise ValueError("Unexpected training phase")
    plan = CONTINUATION if continuation else FOUNDATION
    inputs = dict(inputs)
    if parent:
        inputs["continuation_source"] = sha256(parent)
    monitor_task = "paper" if task == "pedal" else task
    watch = [
        sys.executable,
        "-u",
        "-m",
        "Policy.interaction.monitor",
        monitor_task,
        str(job),
        str(data),
    ]
    watch.append("--course")
    return {
        "method": "interaction.world",
        "reward_profile": "contact-v1",
        "task": task,
        "phase": job.name,
        "plan": asdict(plan),
        "inputs": inputs,
        "gpu": os.getenv("CUDA_VISIBLE_DEVICES"),
        "data": sha256(data / "manifest.json"),
        "train": [sys.executable, "-u", "-m", "Policy.interaction.worker", str(job)],
        "monitor": watch,
        "observations": [
            "proprioception_history",
            "motion_preview",
            "object",
            "finger_position",
            "finger_velocity",
            "finger_target",
            "phase",
        ],
        "actuators": [*BODY, *MOTORS],
        "body_control": "direct",
        "hand_control": "bounded_reference",
        "selection": "physical_deposit_and_stand" if task == "pedal" else "goal_without_veto",
    }


def run(task, *, check=False, resume=False):
    base, data, inputs = resolve_inputs(task)
    if check:
        from .worker import configuration

        for name, parent in (("foundation", None), ("continuation", base / "foundation/final.pt")):
            job = base / name
            configuration(task, job, data, parent)
        print(
            f"{task}: verified {len(inputs)} inputs including BONES-SEED and both native stages",
            flush=True,
        )
        return
    base.mkdir(parents=True, exist_ok=True)
    with (base / "course.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(task, base, data, inputs, resume)


def execute(task, base, data, inputs, resume):
    if resume:
        work = base / load(base / "latest.json")["name"]
        if work.resolve().parent != base.resolve() or load(work / "inputs.json") != inputs:
            raise ValueError("Inputs changed since the last run")
    else:
        work = base / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        work.mkdir(parents=True)
        write_json(work / "inputs.json", inputs)
        write_json(base / "latest.json", {"name": work.name})
    print(f"Native joint training for {task} in {work}", flush=True)
    for phase in ("foundation", "continuation"):
        job = work / phase
        parent = verified_parent(work, task) if phase == "continuation" else None
        if (
            resume
            and (job / "panel.json").exists()
            and load(job / "panel.json").get("missing") == []
        ):
            from .course_review import selection

            selection(task, job)
            continue
        if job.exists():
            raise FileExistsError(f"Incomplete stage in {job}. Preserve its checkpoints.")
        print(f"Starting {phase} on GPU {os.environ['CUDA_VISIBLE_DEVICES']}", flush=True)
        request = stage_request(task, job, data, inputs, parent)
        job.mkdir()
        write_json(job / "request.json", request)
        supervise(job, request["train"], request["monitor"])
    from .course_review import finish

    finish(task, work, data)
