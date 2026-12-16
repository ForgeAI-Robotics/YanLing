"""Download the pinned planner model into the configured layer via the HF mirror."""

import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision", required=True, help="Hugging Face commit SHA")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "checkpoints/text-to-video/interaction/planner/Qwen2.5-3B-Instruct",
    )
    parser.add_argument("--mirror", default="https://hf-mirror.com")
    args = parser.parse_args()
    if len(args.revision) != 40 or any(ch not in "0123456789abcdef" for ch in args.revision):
        parser.error("revision must be a 40-character commit SHA")
    if args.output.is_symlink() or (args.output.exists() and any(args.output.iterdir())):
        parser.error("choose an empty destination to preserve existing local weights")
    for key in tuple(os.environ):
        if key.lower() in {"http_proxy", "https_proxy", "all_proxy"}:
            os.environ.pop(key)
    os.environ["HF_ENDPOINT"] = args.mirror
    from huggingface_hub import snapshot_download

    repo = "Qwen/Qwen2.5-3B-Instruct"
    snapshot_download(
        repo_id=repo,
        revision=args.revision,
        local_dir=args.output,
        allow_patterns=["*.json", "*.txt", "*.safetensors", "README.md", "LICENSE"],
    )
    index = json.loads((args.output / "model.safetensors.index.json").read_text())
    names = sorted(
        set(index["weight_map"].values())
        | {"config.json", "tokenizer.json", "model.safetensors.index.json"}
    )
    files = {}
    for name in names:
        target = args.output / name
        digest = hashlib.sha256()
        with target.open("rb") as stream:
            while block := stream.read(8 * 1024 * 1024):
                digest.update(block)
        files[name] = {"sha256": digest.hexdigest(), "bytes": target.stat().st_size}
    (args.output / "download_manifest.json").write_text(
        json.dumps(
            {"repo": repo, "revision": args.revision, "mirror": args.mirror, "files": files},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
