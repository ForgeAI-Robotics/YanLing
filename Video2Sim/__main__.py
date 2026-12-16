import argparse
import json

from .pipeline import run


def main():
    p = argparse.ArgumentParser(description="YanLing video/animation to G1 reference replay")
    p.add_argument("--route", required=True, choices=["search", "generate", "interaction"])
    p.add_argument("--input", required=True, dest="source")
    p.add_argument("--prompt")
    p.add_argument("--name")
    p.add_argument("--config")
    p.add_argument("--gpu", default="0")
    p.add_argument("--work", help="Resume a stage intermediate directory inside its run")
    p.add_argument("--run-directory")
    p.add_argument("--results")
    p.add_argument("--scene-spec")
    result = run(**vars(p.parse_args()))
    print(json.dumps(result, indent=2))
    if result["status"] == "failed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
