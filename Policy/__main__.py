"""Train and evaluate a reference-conditioned G1/O6 policy and its world model."""

import argparse
import os
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Prepared policy.json inside the owning run")
    parser.add_argument("--gpu", type=int, default=0, help="Physical CUDA device")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="Check input evidence and both stage configurations"
    )
    mode.add_argument("--resume", action="store_true", help="Continue after a completed stage")
    mode.add_argument(
        "--refine",
        action="store_true",
        help="Refine a verified foundation actor and select the residual scale",
    )
    mode.add_argument(
        "--review",
        type=Path,
        metavar="JOB",
        help="Compare frozen controllers for a completed refinement",
    )
    args = parser.parse_args(argv)
    if args.gpu < 0:
        parser.error("Expected a nonnegative GPU index")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    from .interaction import course, inputs

    try:
        task = inputs.bind(args.dataset)
        if args.refine:
            from .interaction.bound_review import run as select
            from .interaction.refine import refine

            job = refine(task)
            select(job, workers=1, development=True)
        elif args.review:
            from Text2Video.artifacts import write_json

            from .interaction.bound_review import interventions
            from .interaction.bound_review import run as evaluate_scale
            from .interaction.refine_review import review
            from .interaction.repeat_report import recount

            job = args.review.resolve(strict=True)
            base, _, _ = inputs.resolve_inputs(task)
            if (
                job.parent.parent != (base.parent / "repeated-refinement").resolve()
                or inputs.load(job / "request.json")["task"] != task
            ):
                raise ValueError("Refinement does not belong to this dataset")
            comparison = review(job)
            reduced = evaluate_scale(job, workers=1)
            for folder in (comparison, reduced):
                write_json(folder / "repeat-report.json", recount(folder))
                print("Frozen review", folder)
            if task == "pedal":
                interventions(reduced, workers=1)
        else:
            course.run(task, check=args.check, resume=args.resume)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        print("Stopped. Completed checkpoints and trial records were retained.")
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
