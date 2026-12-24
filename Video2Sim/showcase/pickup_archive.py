"""Pack three independent MJCF scenes and their complete torque and contact histories."""

import json
import os
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZIP_DEFLATED, ZipFile

import mujoco as mj

from .motion import ROBOT
from .pickup import scene
from .pickup_audit import qualified
from .pickup_edit import NEW


def archive(root, output):
    path = output / "InterAct_pickup_replay.zip"
    deps = set()
    with ZipFile(path.with_suffix(".partial"), "w", compression=ZIP_DEFLATED, compresslevel=4) as z:
        for name in NEW:
            audit = root / "calibrated" / f"{name}.json"
            if not qualified(json.loads(audit.read_text())):
                raise ValueError(name)
            xml = scene(name).replace(str(ROBOT.resolve().parent) + "/", "../")
            for node in ElementTree.fromstring(xml).iter():
                if "file" in node.attrib:
                    file = node.attrib["file"]
                    if not file.startswith("../dependencies/"):
                        raise ValueError(file)
                    deps.add(file[3:])
            z.writestr(f"{name}/scene.xml", xml)
            z.write(root / "calibrated" / f"{name}.npz", f"{name}/replay.npz")
            z.write(root / "isaac" / f"{name}.npz", f"{name}/render_mesh.npz")
            z.write(audit, f"{name}/physics.json")
            info = json.loads((root / f"{name}_source.json").read_text())
            info["path"] = "/".join(Path(info["path"]).parts[-4:])
            info["poses"] = "omomo_correct_v2"
            z.writestr(f"{name}/source.json", json.dumps(info, indent=2))
        for file in sorted(deps):
            z.write(ROBOT.parent / file, file)
        z.write(Path(__file__).with_name("pickup_verify.py"), "verify.py")
        z.writestr(
            "README.md",
            f"""# InterAct tabletop pickup

Extract everything together. Run `python verify.py` with NumPy and mujoco=={mj.__version__}.
Use the included MJCF with its adjacent dependency folder. Keep the original G1
and InterAct data terms. These are simulation trajectories for internal review.
Do not upload these commands to a robot.

The verifier initializes qpos once with zero velocity and replays all 41 motor
commands at 500 Hz. Both the base and the item are free. The stand is static.
The replay file contains SI-unit arrays. ctrl is motor input, qpos is sampled
after step round(frame * 500 / 30), reference is the calibrated target at
30 Hz and closure scales the contact preload. The first 25 reference frames
include settling. The last seven qpos entries are payload xyz and wxyz.
normal_forces records per-step contact normals summed by hand and group
(palm, thumb, index, middle, ring, pinky). table_normal_N is the load on the
stand. The grip check uses a 0.05 N threshold per side on the four fingers.
physics.json records the contact timing relative to the source timeline.
Forces are simulated normal contact sums and do not measure net grip force.

The visual mesh has local xyz, normals, RGB and link ID in v. Faces f index
v from zero. Isaac plays the recorded rigid transforms. MJCF uses simple
compound collision proxies and the native G1 visual mesh.
""",
        )
    path.with_suffix(".partial").replace(path)
    print(path)


if __name__ == "__main__":
    archive(Path(os.environ["T"]), Path(os.environ["O"]))
