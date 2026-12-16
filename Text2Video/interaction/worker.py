"""A fresh process per engine call keeps author runtime changes scoped."""

import json
import sys


def main():
    stage, parameters = sys.argv[1:]
    args = json.loads(parameters)
    match stage:
        case "body":
            from .body import generate

            generate(**args, render_output=False)
        case "grasp":
            from .grasp import optimize

            optimize(**args)
        case "hands":
            from .hands import animate

            animate(**args, render_output=False)
        case "push":
            from .generic_motion import animate

            animate(**args)
        case "render":
            from .render import render

            render(**args)
        case _:
            raise ValueError(f"Unknown worker stage {stage!r}")


if __name__ == "__main__":
    main()
