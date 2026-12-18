# RGB tabletop grasp calibration

This experimental profile covers a standing G1 with an O6 left hand lifting
and returning one upright compact mesh. Development used synthetic monocular GRAB
bottle and cup clips. The profile preserves observed event windows and adapts
the wrist and fingers to O6. Repeated lifts share one grip if there is no
confirmed intermediate release. The method cannot establish exact monocular
metric pose or recover hidden changes in finger contact.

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

## Evidence and placement

The initial RGB analysis records separation onto a supporting surface as
well as release into a container. For an observed left grasp of a cylinder
with a single candidate support, an image anchor and no release, the scene
director may request one additional review of the last three samples. This
requires asset hints and confidence of at least 0.9. Only a confirmed gap
in the final image identifies an upper bound on release time. Original
analysis and review evidence stay separate. Uncertainty, invalid responses
and timeouts preserve the original analysis. Set
`director.review_tabletop_release` to false to disable that extra request.

A missed pixel ray remains unverified. It may seed an attempt if the
source still provides high-confidence visual enclosure, some hand
observations, a wrist excursion and confirmed release onto a fixed support.
The solver assumes a standing subject facing +X. An unobserved foot needs
a low, nearly stationary ankle. A fixed-foot solve adjusts the nearest sole
pad by at most 30 mm and retries unreachable stances once with the pelvis
12 mm lower. Neither adjustment moves the source contact annotations.

The initial horizontal position blends the G1 grip centre and the initial
object location with weights 0.7 and 0.3, within the standing reach envelope
and at most 0.18 m from the original placement. The solver seats the mesh by
0.05 mm and checks for shallow support contact. A flatter wrist and a higher
grasp provide finger clearance for short objects. Explicit overrides such as
`"upright_mesh_grasp": {"shift_x_m": 0, "pitch_rad": 0.2}` bypass the
corresponding automatic choices. The wrist waits 160 ms after opening
starts before retreating.

The planner discards the object's proposed poses after frame zero. The
vertical wrist excursion supplies the peak time and a bounded lift amplitude
of 55 to 175 mm. The nominal object path in reference.npz is a hand-derived
proxy for kinematic diagnostics. Use the integrated physical trajectory
for object motion. MuJoCo receives the initial free pose and robot targets
without a grasp weld or subsequent object pose writes.

## Interpreting a run

The fitter jointly solves six coupled motor targets and the object center
in palm coordinates using the collision hull. A damped waist-to-wrist solve
tracks this transform through the lifts while regularizing against the
retargeted motion. Stance fitting preserves some source yaw and fixes the
feet. The positional preload assumes compliant contacts.

Inspect physics.json for tabletop_return, loaded contacts, hand tracking,
penetration and support. The object must begin free on its support with at most 3 mm of drift
before hand contact. Each grasp interval needs a rise above 25 mm
with the object clear of the support and at least 90% of sampled frames
loading the thumb and one or more opposing fingers. The object must
touch the hand at the peak, return to support while still in contact
before the next lift or final detachment, and finish upright on that support.
Inspect contact alignment and the original source evidence checks separately.
A constrained replay can pass the tabletop test and still be rejected by
the complete pipeline. The robot uses soft tracking constraints. Independent
balance, motor control and real-world transfer remain unverified.

Run the CPU regressions with the Video2Sim environment active.

```bash
python -m unittest discover -s tests -p test_mesh_grasp.py -v
```
