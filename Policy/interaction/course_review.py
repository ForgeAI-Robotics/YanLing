"""Audit the native training record, then run frozen physical reviews."""

import os
import subprocess
import sys

from Text2Video.artifacts import sha256, write_json

from .conditions import native_cases, summarize, validation_cases
from .course import BOUNDARY, DECAY, END, verified_parent
from .inputs import load
from .monitor import link
from .monitor import summarize as paper_score


def verify_config(cfg, continuation):
    wm, actor, schedule = (cfg[k] for k in ("wm_trainer", "policy_trainer", "schedule"))
    if not (
        cfg["algorithm"] == "world"
        and cfg["seed"] == 0
        and not any(
            cfg.get(key)
            for key in (
                "reference_residual",
                "reference_tracking",
                "anchor_checkpoint",
                "world_model_checkpoint",
                "balance_recovery",
                "palm_alignment",
            )
        )
        and cfg["compact_objects"]
        and cfg["adaptive_reward"]
        and not cfg["mask_actor"]
        and not cfg["mask_dynamics"]
        and cfg["policy_delay_updates"] == 0
        and cfg["env"]["num_envs"] == wm["batch_size"] == actor["batch_size"] == 2048
        and wm["window"] == 8
        and wm["batches_per_update"] == 10
        and cfg["env"]["sampling_mode"] == "return"
        and cfg["env"]["episode_length_s"] == 18
        and actor["horizon"] == 32
        and actor["gamma"] == 0.99
        and actor["critic_epochs"] == 5
        and actor["critic_minibatches"] == 4
        and schedule["updates_per_env_step"] == 0.4
        and schedule["policy_updates_per_wm_update"] == 1
        and schedule["warmup_iterations"] == 40
        and schedule["total_iterations"] == (END if continuation else BOUNDARY)
        and schedule["checkpoint_interval"] == (500 if continuation else 1000)
        and schedule["restart_lr_on_resume"] == continuation
        and schedule["lr_decay_fraction"] == (0.78125 if continuation else DECAY)
        and wm["lr"] == (2e-5 if continuation else 2e-4)
        and actor["lr"] == (5e-6 if continuation else 5e-5)
    ):
        raise ValueError("Unexpected joint training schedule")


def pedal_counts(report):
    trials = report["trials"]
    metrics = paper_score("paper", report)
    if (
        len(trials) != 51
        or len({t["clip"] for t in trials}) != 51
        or sum(t["success"] for t in trials) != report["successful"]
        or any(
            "aligned_and_stable" in t and t["success"] != t["paper_deposit_success"] for t in trials
        )
        or sum(t["paper_deposit_success"] for t in trials) != metrics["deposit_and_stable"]
    ):
        raise ValueError("Invalid disposal trials")
    del metrics["score"]
    return dict(total=51, **metrics)


def counts(task, report, digest, mode):
    if task == "pedal":
        if {r["clip"] for r in report["trials"]} != {f"reference_{i:04d}" for i in range(51)}:
            raise ValueError("Wrong disposal references")
        return pedal_counts(report)
    cases = validation_cases() if mode == "validation" else native_cases()
    if report["task"] != task or report["sha256"] != digest or report["mode"] != mode:
        raise ValueError("Wrong task, weights or evaluation mode")
    return summarize(report["trials"], [mode], [c.name for c in cases])[mode]


def deposit_panel(job, panel):
    """Re-score raw outcomes, including earlier palm-first monitor records."""
    rows = []
    for old in panel["rows"]:
        step = old["iteration"]
        report = load(job / "evaluation" / str(step) / "evaluation.json")
        counts("pedal", report, old["sha256"], "validation")
        if (
            step != report["iteration"]
            or report["blocked"]
            or report["perturbed"]
            or report["mask_objects"]
            or old["deposit_and_stable"] != report["paper_deposit_success_count"]
        ):
            raise ValueError("Unmatched deposit evaluation")
        rows.append({**old, **paper_score("paper", report)})
    best = max(rows, key=lambda r: r["score"])
    target = job / "deposit.pt"
    candidates = [
        target,
        job / "best.pt",
        job / "joint.pt",
        job / "candidates" / f"{best['iteration']}.pt",
        job / "training" / f"ckpt_{best['iteration']:07d}.pt",
    ]
    for path in candidates:
        if path.is_file() and sha256(path) == best["sha256"]:
            if not target.exists() or not target.samefile(path):
                link(path, target)
            break
    else:
        raise ValueError("Missing highest physical deposit checkpoint")
    result = {"criterion": "physical_deposit_and_stand", "rows": rows, "best": best}
    write_json(job / "deposit-panel.json", result)
    return best, target


def selection(task, job):
    panel = load(job / "panel.json")
    continuation = job.name == "continuation"
    schedule = (
        range(BOUNDARY + 500, END + 1, 500) if continuation else range(1000, BOUNDARY + 1, 1000)
    )
    if panel["missing"] or [r["iteration"] for r in panel["rows"]] != list(schedule):
        raise ValueError("Incomplete physical review")
    request = load(job / "request.json")
    inputs = load(job.parent / "inputs.json")
    if continuation:
        inputs["continuation_source"] = sha256(verified_parent(job.parent, task))
    if (
        request["task"] != task
        or request["inputs"] != inputs
        or request["method"] != "interaction.world"
    ):
        raise ValueError("Unexpected training inputs")
    cfg = load(job / "training/config.json")
    verify_config(cfg, continuation)
    if cfg.get("reward_profile") != request.get("reward_profile"):
        raise ValueError("Reward configuration differs from training request")
    if task == "pedal" and cfg["response_course"] != continuation:
        raise ValueError("Incorrect reward stage")
    if sha256(job / "final.pt") != panel["rows"][-1]["sha256"]:
        raise ValueError("Unexpected final weights")
    if task == "pedal":
        return deposit_panel(job, panel)
    for row in panel["rows"]:
        step = row["iteration"]
        report = load(job / "evaluation" / str(step) / "evaluation.json")
        hits = counts(task, report, row["sha256"], "validation")["all"]
        score = [hits["passed"], hits["goal"], -sum(len(t["veto"]) for t in report["trials"])]
        if step != report["iteration"] or row["score"] != score:
            raise ValueError("Selection differs from physical trials")
    field = "best"
    row = max(panel["rows"], key=lambda r: r["score"])
    checkpoint = job / f"{field}.pt"
    if (
        row != panel[field]
        or row["sha256"] != sha256(checkpoint)
        or panel["rows"][-1]["sha256"] != sha256(job / "final.pt")
    ):
        raise ValueError("Checkpoint mismatch")
    return row, checkpoint


def replay(task, data, checkpoint, folder, mode, row):
    folder.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m"]
    if task == "pedal":
        cmd.extend(
            [
                "Policy.interaction.evaluate_paper",
                "--checkpoint",
                str(checkpoint),
                "--data",
                str(data),
                "--output",
                str(folder),
            ]
        )
        if mode in ("perturbed", "paired_reset"):
            cmd.append("--perturbed")
        if mode == "paired_reset":
            cmd.append("--paired-reset")
        if mode == "blocked":
            cmd.append("--blocked")
    else:
        cmd.extend(
            [
                "Policy.interaction.evaluate_manipulation",
                task,
                str(checkpoint.parent),
                str(checkpoint),
                str(folder),
            ]
        )
    if mode != "full":
        cmd.append("--report-only")
    with (folder / "review.log").open("w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=1200, check=True)
    report = load(folder / "evaluation.json")
    if report["iteration"] != row["iteration"] or sha256(checkpoint) != row["sha256"]:
        raise ValueError("Unmatched frozen replay")
    metrics = counts(task, report, row["sha256"], "full")
    if task == "pedal":
        if (
            report["blocked"] != (mode == "blocked")
            or report["perturbed"] != (mode in ("perturbed", "paired_reset"))
            or report["carry_reset_with_palm"] != (mode == "paired_reset")
        ):
            raise ValueError("Wrong intervention")
        metrics["hand_opening"] = sum(r["hand_opening_detected"] for r in report["trials"])
        metrics["ground_drop"] = sum(r["ground_drop_during_hold"] for r in report["trials"])
    return metrics, report


def course_winner(task, work):
    """Rank verified development panels, preferring the foundation on a tie."""
    candidates = [selection(task, work / name) for name in ("foundation", "continuation")]
    row, checkpoint = max(candidates, key=lambda pair: pair[0]["score"])
    profiles = {
        load(work / name / "request.json").get("reward_profile")
        for name in ("foundation", "continuation")
    }
    if len(profiles) != 1:
        raise ValueError("The reward changed between training stages")
    return row, checkpoint, candidates


def refinement_source(task, work):
    """Use the same development winner as the completed native course."""
    summary_path = work / "summary.json"
    if not summary_path.exists() and not (work / "continuation").exists():
        # Earlier foundation-only runs can have a reviewed best before the full budget.
        foundation = work / "foundation"
        return load(foundation / "panel.json")["best"], foundation / "best.pt"
    row, checkpoint, _ = course_winner(task, work)
    if summary_path.exists():
        summary = load(summary_path)
        if summary["task"] != task or summary["selected"] != row:
            raise ValueError("Course summary disagrees with the verified development winner")
    return row, checkpoint


def finish(task, work, data):
    initial = load(work / "foundation/training/initialization.json")
    if (
        initial["sha256"] != load(work / "inputs.json")["base_actor"]
        or initial["iteration"] != 100000
        or initial["loaded_optimizer_state"]
        or initial["start_iteration"]
        or initial["start_updates"]
    ):
        raise ValueError("Unexpected initialization")
    row, checkpoint, candidates = course_winner(task, work)
    summary = {
        "task": task,
        "reward_profile": load(work / "foundation/request.json").get("reward_profile"),
        "initialization": initial,
        "selected": row,
        "checkpoint": str(checkpoint),
        "selection_panels": [r for r, _ in candidates],
        "reviews": {},
    }
    modes = ["full"]
    if task == "pedal":
        base = work / "foundation/training/initial.pt"
        summary["initial_sha256"] = sha256(base)
        summary["baseline"], _ = replay(
            task,
            data,
            base,
            work / "review/baseline",
            "baseline",
            {"iteration": 0, "sha256": summary["initial_sha256"]},
        )
        modes.extend(["repeat_2", "repeat_3", "perturbed", "paired_reset", "blocked"])
    for mode in modes:
        metrics, report = replay(task, data, checkpoint, work / "review" / mode, mode, row)
        summary["reviews"][mode] = metrics
        if mode in ("full", "repeat_2", "repeat_3"):
            eligible = [
                i
                for i, t in enumerate(report["trials"])
                if (
                    t["paper_deposit_success"] and not t["ground_drop_during_hold"]
                    if task == "pedal"
                    else t["passed"]
                )
            ]
            if mode == "full":
                hits = eligible
                order = [t.get("clip", t.get("name")) for t in report["trials"]]
            else:
                if order != [t["clip"] for t in report["trials"]]:
                    raise ValueError("Unmatched repeated references")
                hits = [i for i in hits if i in eligible]
        print(mode, metrics, flush=True)
        write_json(work / "review/progress.json", summary)
    summary["eligible_examples"] = hits
    write_json(work / "summary.json", summary)
    if hits:
        dest = work.parents[2] / "results" / ("native-" + work.name)
        dest.mkdir(parents=True, exist_ok=True)
        video = dest / "example.mp4"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "Policy.interaction.render",
                str(work / "review/full"),
                task,
                str(hits[0]),
                str(video),
            ],
            env=dict(
                os.environ, MUJOCO_GL="egl", MUJOCO_EGL_DEVICE_ID=os.environ["CUDA_VISIBLE_DEVICES"]
            ),
            check=True,
        )
        write_json(dest / "result.json", dict(summary, trial=hits[0], video_sha256=sha256(video)))
