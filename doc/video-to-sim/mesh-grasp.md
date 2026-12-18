# RGB tabletop grasp calibration

This experimental profile covers a standing G1 with an O6 left hand lifting
and returning one upright compact mesh. Development used synthetic monocular GRAB
bottle, cup and camera clips. The profile preserves observed event windows and adapts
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
observations, a wrist excursion and a fixed support. Upright power grasps
require a confirmed release.
The solver assumes a standing subject facing +X. An unobserved foot needs
a low, nearly stationary ankle. A fixed-foot solve adjusts the nearest sole
pad by at most 30 mm and retries unreachable stances once with the pelvis
12 mm lower. Neither adjustment moves the source contact annotations.

Automatic registration derives horizontal placement from the G1 hand.
The upright profile uses the wrist-derived grip centre within the standing
reach envelope. The transverse profile uses the midpoint between the thumb
pad and the centroid of the other four distal pads at grasp onset. Both
keep the source support height and orientation, seat the mesh by 0.05 mm
and check shallow support contact. An explicit shift_x_m retains the older
manual placement convention with a limit of 0.18 m.

The transverse profile applies to a single compact mesh with world extents
of 25–45 mm along X, 65–105 mm along Y and 40–65 mm along Z. It fits O6
finger closure on the actual hull from above. In the absence of confirmed
separation, a single high-confidence grip, one fixed support, a wrist rise
and return, and observed finger reopening can seed a candidate. The median
four-finger flexion must decrease by at least 0.08 rad. The observed process
remains unchanged. The simulator must demonstrate placement and detachment
by the end of the clip. Check tabletop_return.source_release_observed to
distinguish this reconstruction from an annotated release.

For these overhand candidates, MuJoCo limits positive support contact
time constants to 3 ms and weights modified support geoms with solmix 1000
to avoid settling through thin surfaces. This is a simulation assumption.
Friction, hand-object contact parameters, gravity and object mass stay
unchanged. Use the scene, saved contacts and YanLing rollout together to
reproduce this contact setting.

The planner discards the object's proposed poses after frame zero. The
vertical wrist excursion supplies the peak time and a bounded lift amplitude
of 55 to 175 mm. The nominal object path in reference.npz is a hand-derived
proxy for kinematic diagnostics. Use the integrated physical trajectory
for object motion. MuJoCo receives the initial free pose and robot targets
without a grasp weld or subsequent object pose writes.

## Interpreting a run

The upright fitter jointly solves six coupled motor targets and the object
center in palm coordinates. The transverse fitter uses a nominal O6 approach
offset and solves the six coupled targets against the hull. A damped waist-to-wrist solve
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
