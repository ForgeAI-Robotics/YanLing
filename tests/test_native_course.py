import os

import pytest

from Policy.interaction import course
from Policy.interaction.course_review import counts
from Text2Video.artifacts import sha256, write_json


def test_stage_schedule():
    assert course.DECAY * course.BOUNDARY == 18750
    assert course.FOUNDATION.stop == 21000
    assert course.CONTINUATION.stop == 24000
    assert course.FOUNDATION.batch == course.CONTINUATION.envs == 2048


def test_parent_lineage(tmp_path, monkeypatch):
    seed = tmp_path / "seed.pt"
    seed.write_bytes(b"initial")
    monkeypatch.setattr(course, "BASE", seed)
    job = tmp_path / "foundation"
    (job / "training").mkdir(parents=True)
    end = job / "training/ckpt_0021000.pt"
    end.write_bytes(b"fresh")
    final = job / "final.pt"
    os.link(end, final)
    write_json(job / "request.json", {"task": "pedal", "inputs": {"base_actor": sha256(seed)}})
    rows = [{"iteration": step, "sha256": sha256(end)} for step in range(1000, 21001, 1000)]
    write_json(job / "panel.json", {"missing": [], "rows": rows})
    assert course.verified_parent(tmp_path, "pedal") == final
    with pytest.raises(ValueError):
        course.verified_parent(tmp_path, "bag")
    write_json(job / "panel.json", {"missing": [], "rows": rows[1:]})
    with pytest.raises(ValueError):
        course.verified_parent(tmp_path, "pedal")
    write_json(job / "panel.json", {"missing": [], "rows": rows})
    final.unlink()
    final.write_bytes(end.read_bytes())
    with pytest.raises(ValueError):
        course.verified_parent(tmp_path, "pedal")


def test_review_rejects_validation_as_final():
    report = {"task": "jug", "sha256": "digest", "mode": "validation", "trials": []}
    with pytest.raises(ValueError):
        counts("jug", report, "digest", "full")
    with pytest.raises(ValueError):
        counts("jug", report, "digest", "validation")


def test_deposit_overrides_alignment_for_ranking_and_feedback():
    from Policy.interaction.course_review import pedal_counts
    from Policy.interaction.monitor import summarize
    from Policy.interaction.reward_curriculum import RewardCurriculum

    rows = [
        {
            "clip": f"reference_{i:04d}",
            "grasp_frames": 4,
            "expected_grasp_frames": 4,
            "lid_opened_by_right_foot": True,
            "released_after_opening": True,
            "final_settled_frames": 15 if i < 31 else 0,
            "final_stable_frames": 15,
            "fell": False,
            "success": i >= 29,
            "paper_deposit_success": i < 31,
        }
        for i in range(51)
    ]
    legacy = {
        "trials": rows,
        "iteration": 8000,
        "references": 51,
        "successful": 22,
        "paper_deposit_success_count": 31,
    }
    current = {
        **legacy,
        "trials": [
            {**r, "aligned_and_stable": r["success"], "success": r["paper_deposit_success"]}
            for r in rows
        ],
        "successful": 31,
    }
    assert pedal_counts(legacy) == pedal_counts(current)
    assert pedal_counts(current)["both"] == 2
    for report in (legacy, current):
        assert summarize("paper", report)["score"] == [31]
        assert RewardCurriculum().update(report)["complete"] == 31


def test_supervisor_stops_on_interruption(tmp_path):
    import sys

    from Policy.interaction.course import load, supervise

    job = tmp_path / "foundation"
    job.mkdir()
    trainer = [sys.executable, "-c", "import signal; signal.raise_signal(signal.SIGTERM)"]
    monitor = [sys.executable, "-c", "import time; time.sleep(30)"]
    with pytest.raises(KeyboardInterrupt):
        supervise(job, trainer, monitor)
    assert load(job / "status.json") == {"status": "stopped"}
    assert (tmp_path / "foundation.exit").read_text().strip() == "stopped"


def test_supervisor_waits_for_review(tmp_path):
    import sys

    from Policy.interaction.course import load, supervise

    job = tmp_path / "foundation"
    job.mkdir()
    supervise(job, [sys.executable, "-c", "pass"], [sys.executable, "-c", "pass"])
    assert load(job / "status.json") == {"status": "completed"}
