import argparse
import sys

from .pipeline import execute


def main():
    if sys.argv[1:2] == ["retarget"]:
        from .retarget import main as retarget

        return retarget(sys.argv[2:])

    if sys.argv[1:2] == ["video2policy"]:
        from .video2policy import main as video2policy

        return video2policy(sys.argv[2:])

    if sys.argv[1:2] == ["native"]:
        from Policy.native.__main__ import main as native

        return native(sys.argv[2:])

    if sys.argv[1:2] == ["review"]:
        from .review import main as review

        return review(sys.argv[2:])
    parser = argparse.ArgumentParser(
        epilog="Use the review subcommand to refit a scene or native to train on paired motor data.",
        description="YanLing: text -> human video -> G1 reference replay -> verified augmentation"
    )
    parser.add_argument("--prompt")
    parser.add_argument("--task-name")
    parser.add_argument(
        "--route", choices=["auto", "all", "search", "generate", "interaction"], default=None
    )
    parser.add_argument("--results")
    parser.add_argument(
        "--resume", help="Resume this end-to-end run without repeating completed stages"
    )
    parser.add_argument("--input-video")
    parser.add_argument("--video-provider")
    parser.add_argument("--config")
    parser.add_argument("--scene-config")
    parser.add_argument("--scene-spec")
    parser.add_argument("--gpu", default="0")
    parser.add_argument(
        "--stop-after", choices=["video", "simulation", "augmentation"], default=None
    )
    parser.add_argument("--augment-count", type=int)
    parser.add_argument("--augment-seed", type=int)
    parser.add_argument("--train-episodes", type=int, help="Train on one accepted dataset")
    args = vars(parser.parse_args())
    episodes = args.pop("train_episodes")
    if episodes is not None and (
        episodes < 1 or args["route"] == "all" or args["stop_after"] in ("video", "simulation")
    ):
        parser.error("Training needs a positive episode count and one augmentation route")
    route = args.pop("route")
    args["routes"] = None if route in (None, "auto", "all") else [route]
    args["automatic"] = None if route is None and args["resume"] else route in (None, "auto")
    if args["stop_after"] is None and not args["resume"]:
        args["stop_after"] = "augmentation"
    run, state = execute(**args)
    print(f"{state['status']} {run / 'README.md'}")
    if episodes is not None:
        datasets = [
            run / entry["report"]
            for stage, entry in state["stages"].items()
            if stage.startswith("data-augment/")
            and entry["status"] == "dataset_ready"
            and stage.split("/")[1] in state["request"]["routes"]
        ]
        if (
            len(datasets) != 1
            or state["status"] != "complete"
            or state["requested_through"] != "data-augment"
        ):
            parser.error("Training requires exactly one complete, verified augmentation dataset")
        from Policy.__main__ import main as train

        train([str(datasets[0]), "--episodes", str(episodes)])
        print(
            "trained_unverified",
            run / "policy" / datasets[0].parent.parent.name / "results/result.json",
        )
    return 0 if state["status"] in {"complete", "partial"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
