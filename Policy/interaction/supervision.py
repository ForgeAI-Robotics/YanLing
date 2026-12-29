"""Run the native trainer and physical monitor with one stop lifecycle."""

import os
import signal
import subprocess
from contextlib import contextmanager

from Text2Video.artifacts import write_json


@contextmanager
def stop_on_signal():
    def interrupted(signum, frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def stop(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    except ProcessLookupError:
        proc.wait()


def supervise(job, train, watch):
    """Keep workers in private process groups so evaluator children stop too."""
    marker = job.parent / (job.name + ".exit")
    if marker.exists():
        raise FileExistsError(marker)
    state = job / "status.json"
    monitor = trainer = None
    outcome = "failed"
    with (
        stop_on_signal(),
        (job / "monitor.log").open("w") as log,
        (job / "train.log").open("w") as output,
    ):
        try:
            monitor = subprocess.Popen(
                watch, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            trainer = subprocess.Popen(
                train, stdout=output, stderr=subprocess.STDOUT, start_new_session=True
            )
            write_json(state, {"status": "running", "trainer": trainer.pid, "monitor": monitor.pid})
            while trainer.poll() is None:
                try:
                    trainer.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    if monitor.poll() not in (None, 0):
                        raise RuntimeError(f"Physical review failed in {job}")
            if trainer.returncode:
                if trainer.returncode in (-signal.SIGINT, -signal.SIGTERM):
                    raise KeyboardInterrupt
                raise RuntimeError(f"Training failed in {job}")
            marker.write_text("done\n")
            if monitor.wait():
                raise RuntimeError(f"Physical review failed in {job}")
            outcome = "completed"
        except KeyboardInterrupt:
            outcome = "stopped"
            raise
        finally:
            stop(trainer)
            stop(monitor)
            if not marker.exists():
                marker.write_text(outcome + "\n")
            write_json(state, {"status": outcome})
