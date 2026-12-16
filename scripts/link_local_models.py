"""Link the existing model installation to the YanLing checkpoint layout."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--human-reference", type=Path, required=True)
    parser.add_argument("--qwen", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    entries = json.loads((root / "config/models.json").read_text())["interaction"]
    sources = {
        "qwen": args.qwen,
        "smplx": args.human_reference / "data/chois/smpl_all_models/smplx",
        "initial_pose": args.human_reference / "data/task_assets/standing_initial_pose.npz",
        "fingernet": args.human_reference
        / "checkpoints/hoifhli/experiments/fnet_release/weights/model-17.pt",
        "clip": args.human_reference / "checkpoints/clip/open_clip_pytorch_model.bin",
        "author": args.human_reference / "upstream/hoifhli",
        "bin_scene": args.human_reference / "data/simulation_assets/scene.xml",
    }
    planned = []
    for name, source in sources.items():
        source = source.resolve(strict=True)
        target = root / entries[name]["path"]
        if target.is_symlink() and target.resolve() == source:
            continue
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Existing model path: {target}")
        planned.append((target, source))
    for target, source in planned:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(source, target_is_directory=source.is_dir())
        print(f"{target.relative_to(root)} -> {source}")


if __name__ == "__main__":
    main()
