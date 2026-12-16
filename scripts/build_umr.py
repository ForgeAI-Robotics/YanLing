"""Package UMR's SMPL-X correspondence/solver dependencies as a namespaced wheel.

Usage: python scripts/build_umr.py --source /path/to/UMR
No runtime source checkout or upstream demo subprocess is needed.
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    manifest = json.loads((ROOT / "environment/umr_source.json").read_text())
    selected = {}
    for name, entry in manifest["modules"].items():
        text = (source / entry["source"]).read_text()
        if hashlib.sha256(text.encode()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Source mismatch for {name} at {manifest['revision']}")
        selected[name] = text
    for resource in ("LICENSE", "assets/smplx_parts_segm.pkl", "humanoid_retarget_defaults.json"):
        digest = hashlib.sha256((source / resource).read_bytes()).hexdigest()
        if digest != manifest["resources"][resource]:
            raise ValueError(f"Resource mismatch for {resource}")
    with tempfile.TemporaryDirectory(prefix="wholebody-umr-build-") as tmp:
        root = Path(tmp)
        package = root / "wholebody_umr"
        package.mkdir()
        (package / "__init__.py").write_text(
            '"""UMR MIT-licensed surface retargeting backend, namespaced for YanLing."""\n'
        )
        for name, text in selected.items():
            for local in selected:
                text = re.sub(
                    r"(?m)^(\s*)from " + re.escape(local) + r" import ",
                    r"\1from ." + local + " import ",
                    text,
                )
                text = re.sub(
                    r"(?m)^(\s*)import " + re.escape(local) + r"(\s+as\s+\w+)?\s*(#.*)?$",
                    lambda m, local=local: (
                        m[1]
                        + "from . import "
                        + local
                        + (m[2] or "")
                        + (" " + m[3] if m[3] else "")
                    ),
                    text,
                )
            text = text.replace(
                "Path(__file__).resolve().parents[1]", "Path(__file__).resolve().parent"
            )
            # Keep namespaced imports isolated; no archive/script path injection.
            text = re.sub(
                r"(?m)^if str\((ROOT|SCRIPTS)\) not in sys.path:\n    sys.path.insert\(0, str\(\1\)\)\n",
                "",
                text,
            )
            text = text.replace(
                "importlib.import_module(module_name)",
                'importlib.import_module(f"{__package__}.{module_name}")',
            )
            if name in (
                "train_correspondence_template_residual_ae",
                "retarget_smpl_to_humanoid_surface_vector",
            ):
                text = text.replace("def parse_args():", "def parse_args(argv=None):").replace(
                    "parser.parse_args()", "parser.parse_args(argv)"
                )
                text = text.replace("def main():\n    args = parse_args()", "def run(args):")
                text = text.replace(
                    'if __name__ == "__main__":\n    main()',
                    'if __name__ == "__main__":\n    run(parse_args())',
                )
            (package / (name + ".py")).write_text(
                "# Source: hanyang9/UMR; MIT. See UMR_LICENSE and source_manifest.json.\n" + text
            )
        shutil.copy(source / "LICENSE", package / "UMR_LICENSE")
        shutil.copy(
            source / "humanoid_retarget_defaults.json", package / "humanoid_retarget_defaults.json"
        )
        (package / "assets").mkdir()
        shutil.copy(source / "assets/smplx_parts_segm.pkl", package / "assets/smplx_parts_segm.pkl")
        (package / "source_manifest.json").write_text(json.dumps(manifest, indent=2))
        (root / "setup.py").write_text(
            "from setuptools import setup\nsetup(name='wholebody-umr',version='0.1.0',packages=['wholebody_umr'],package_data={'wholebody_umr':['*.json','UMR_LICENSE','assets/*.pkl']})\n"
        )
        destination = ROOT / "dist/wheels"
        destination.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [sys.executable, "setup.py", "bdist_wheel", "--dist-dir", str(destination)],
            cwd=root,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        wheel = destination / "wholebody_umr-0.1.0-py3-none-any.whl"
        print(f"{wheel}  SHA256 {hashlib.sha256(wheel.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
