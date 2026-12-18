# RGB tabletop grasp calibration

This experimental profile covers a standing G1 with an O6 left hand lifting
and returning one upright compact mesh. It was exercised on a single
synthetic RGB view of GRAB S5 waterbottle_lift. The three visible lifts
share one grip because there is no confirmed intermediate detachment.
The profile preserves lift timing and adapts the grasp to O6. It cannot
reconstruct the individual human re-grasps or verify monocular metric pose.

## Setup

Use the Video2Sim runtime with MuJoCo, NumPy, SciPy and trimesh. Obtain
the assets under their dataset licence. Keep meshes and footage local.
Add entries like the following to a copy of the scene configuration.
Use an absolute path, the actual file digest and the metric extents after
rotation. Include the tabletop using its own object and part IDs.
Each binding replaces a single centered primitive. YanLing applies
the human-to-G1 scale to the mesh and records both sizes in assets.json.

```json
{
  "mesh_bindings": [
    {
      "object": "bottle",
      "part": "base",
      "path": "/absolute/path/to/waterbottle.ply",
      "sha256": "<sha256-of-local-ply>",
      "size_m": [0.060220588, 0.060220588, 0.136500001],
      "xyz_deg": [0, 0, 0]
    }
  ],
  "contact_calibration": true
}
```

Set replay.mode to reference. Use director.asset_hints to describe the
available static geometry via object, part, size_m, shape and description.
Do not include paths in hints. Alternatively, reuse an RGB-derived scene
specification containing contact_process and the matching object IDs.
Keep camera registration enabled. Automatic calibration is on by default
for eligible RGB reference replays, including older configurations that
omit the key. Set `"upright_mesh_grasp": false` to disable it. A missing
or ambiguous grasp follows the general contact path. Native animation
and motor replay keep their existing behavior.

The default forward shift moves the object toward the support origin
along +X by at most 0.103 m, with no shift if it already reaches that
depth. The default yaw of -0.06 rad and pitch of 0.25 rad were selected
on this clip. A configuration object can override any of these parameters,
for example `"upright_mesh_grasp": {"shift_x_m": 0, "pitch_rad": 0.2}`.
An explicit shift bypasses automatic placement. The coordinate convention
assumes a forward approach along +X.
The translation moves the object reference before simulation. Recheck
table support and clearance after changing placement. The feature requires
observed left-hand grasps with directly intersecting image rays, an explicit
release onto a fixed support near the end, and both feet planted. A nearby
pixel can seed repair after a ray miss but remains unverified.

## Interpreting a run

The fitter jointly solves six coupled motor targets and the object center
in palm coordinates using the collision hull. A damped waist-to-wrist solve
tracks this transform through the lifts while regularizing against the
retargeted motion. Stance fitting preserves some source yaw and fixes the
feet. The positional preload assumes compliant contacts.

Inspect physics.json for tabletop_return, loaded contacts, hand tracking,
penetration and support. Each grasp interval needs a rise above 25 mm
with the object clear of the support and at least 90% of sampled frames
loading the thumb and one or more opposing fingers. The object must
contact the support before detachment and finish upright on that support.
Inspect contact alignment and the original source evidence checks separately.
A constrained replay can pass the tabletop test and still be rejected by
the complete pipeline. The robot uses soft tracking constraints. Independent
balance, motor control and real-world transfer remain unverified.

Run the CPU regressions with the Video2Sim environment active.

```bash
python -m unittest discover -s tests -p test_mesh_grasp.py -v
```
