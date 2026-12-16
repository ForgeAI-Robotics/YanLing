"""Register licensed local models and materialize the G1 asset dependencies."""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--wholebody",
        type=Path,
        required=True,
        help="Installed model/environment root, not an application dependency",
    )
    parser.add_argument(
        "--chord-runtime", type=Path, help="JSON describing the installed ViPE and Dyn-HaMR runtime"
    )
    parser.add_argument("--sonic", type=Path, help="Directory containing the pinned SONIC ONNX pair")
    parser.add_argument("--boneseed", type=Path, help="BONES-SEED controller export directory")
    parser.add_argument("--smplx", type=Path, help="Licensed SMPL-X model directory")
    args = parser.parse_args()
    import xml.etree.ElementTree as ET

    from Video2Sim.scene.build import portable_tree

    source = args.wholebody.resolve()
    target = ROOT / "checkpoints/video-to-sim"
    mapping = {
        "body/gvhmr_siga24_release.ckpt": "checkpoints/gvhmr/gvhmr_siga24_release.ckpt",
        "body-models": "checkpoints/body_models",
    }
    for name in ("gvhmr", "hmr2", "vitpose", "yolo", "body_models"):
        mapping["runtime/" + name] = "checkpoints/" + name
    if (source / "checkpoints/sam3/sam3.pt").is_file():
        mapping["objects/sam3.pt"] = "checkpoints/sam3/sam3.pt"
    records = []
    for name, relative in mapping.items():
        src = source / relative
        dst = target / name
        if not src.exists():
            raise FileNotFoundError(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            dst.symlink_to(src, target_is_directory=src.is_dir())
        records.append({"resource": name, "source": str(src), "resolved": str(dst.resolve())})
    asset = target / "assets/g1_o6"
    asset.mkdir(parents=True, exist_ok=True)
    original = source / "assets/fq/robots/g1_o6"
    if not (asset / "robot.xml").exists():
        tree = portable_tree(original / "robot.xml", asset / "dependencies")
        ET.ElementTree(tree).write(asset / "robot.xml", encoding="utf-8", xml_declaration=True)
        shutil.copy2(original / "asset.json", asset / "asset.json")
    if args.chord_runtime:
        manifest = json.loads(args.chord_runtime.read_text())
        for key in ("vipe_executable", "dynhamr_source"):
            path = Path(manifest[key])
            if not path.is_absolute() or not path.exists():
                raise ValueError(f"Invalid CHORD runtime path for {key}: {path}")
        runtime = target / "chord/runtime.json"
        runtime.parent.mkdir(parents=True, exist_ok=True)
        runtime.write_text(json.dumps(manifest, indent=2) + "\n")
        records.append(
            {"resource": "chord/runtime.json", "source": str(args.chord_runtime.resolve())}
        )
    sonic = args.sonic or (
        source.parent / "Hand/CHORD/robotic_grounding/flash_chord/src/flash_chord/assets/policies/sonic"
    )
    if args.sonic or sonic.is_dir():
        for filename in ("encoder_batched.onnx", "decoder_batched.onnx"):
            if not (sonic / filename).is_file():
                raise FileNotFoundError(sonic / filename)
        installed = target / "sonic"
        if installed.is_symlink():
            installed.unlink()
        if not installed.exists():
            installed.symlink_to(sonic.resolve(), target_is_directory=True)
        records.append({"resource": "sonic", "source": str(sonic.resolve())})
    if args.boneseed:
        from Video2Sim.simulation.boneseed import Boneseed

        Boneseed(args.boneseed)
    for name, src, dst in (
        ("boneseed", args.boneseed, target / "boneseed"),
        ("smplx", args.smplx, ROOT / "checkpoints/text-to-video/interaction/body/smplx"),
    ):
        if src is None:
            continue
        src = src.resolve(strict=True)
        if not src.is_dir():
            raise NotADirectoryError(src)
        if dst.exists() or dst.is_symlink():
            if dst.resolve() != src:
                raise FileExistsError(f"Different registered resource at {dst}")
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(src, target_is_directory=True)
        records.append({"resource": name, "source": str(src)})
    (target / "resources.json").write_text(json.dumps(records, indent=2) + "\n")
    print(
        "Registered model references; SMPL-X requires your licensed files at the configured path."
    )


if __name__ == "__main__":
    main()
