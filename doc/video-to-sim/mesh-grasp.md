# RGB tabletop grasp calibration

This experimental profile covers a standing G1 using either O6 hand to lift
and return one compact mesh. Development used synthetic monocular GRAB clips
of bottles, cups, cameras, mice, toothpaste tubes and stemmed glasses.
The profile preserves observed event windows and adapts
the wrist and fingers to O6. Repeated lifts share one grip if there is no
confirmed intermediate release. The method cannot establish exact monocular
metric pose or recover hidden changes in finger contact.

## Setup

Use the Video2Sim runtime with MuJoCo, NumPy and SciPy. Install the mesh
dependencies with `python -m pip install -e '.[mesh]'`. Obtain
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

## Collision geometry

By default a directly attached free rigid part bound from PLY is checked for
concavity. Closed meshes occupying at least 92% of the convex hull volume
keep the single hull. CoACD proposes up to 24 regions for other meshes.
Original triangles are assigned to the closest proposed region before
building each hull, keeping the original support extents. Degenerate slivers
are merged into a neighbour. A small cavity can still be lost. Inspect
the active collision geometry when a thin feature determines the grasp.

The original surface supplies image-ray intersections, mass and inertia.
The additional collision parts have zero mass, are invisible, and inherit
the contact settings on the same rigid body. A local cache under
`assets/collision/` keys unscaled geometry by vertices, faces, CoACD version
and solver options. The mesh binding records the component count and key.
Set `"convex_decomposition": false` on a binding to reproduce its single
hull. Static supports are unchanged. Multi-part articulated tools are outside
the grasp solver's scope.

## Evidence and placement

The initial RGB analysis records separation onto a supporting surface as
well as release into a container. For an observed single-hand grasp of a cylinder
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
reach envelope, reflected about the sagittal plane for the right hand.
The transverse profile uses the midpoint between the thumb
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

Low resting meshes use the principal horizontal axis of the collision
vertices. The solver checks for a thickness of 22–38 mm, width of 25–60 mm
and length of 73–185 mm in addition to the compact mesh checks. It rotates
the initial mesh on the support to place the narrow dimension across the
opposing pads. For lengths above 120 mm a half-second settling simulation
with the robot out of reach estimates the initial resting orientation and
height. The planner rejects displacements above 10 mm and rechecks contact
at the new location. This changes the initial placement and may differ
from the image. The grip solver and replay use the same static support settings.

For these overhand candidates, MuJoCo limits positive support contact
time constants to 3 ms and weights modified support geoms with solmix 1000
to avoid settling through thin surfaces. This is a simulation assumption.
Friction, hand-object contact parameters, gravity and object mass stay
unchanged. Use the scene, saved contacts and YanLing rollout together to
reproduce this contact setting.

The planner discards the object's proposed poses after frame zero. The
vertical wrist excursion supplies the peak time and a bounded lift amplitude
of 55 to 175 mm (140 mm maximum on the right). Low meshes use
45–100 mm on the left and 45–75 mm on the right.
The nominal object path in reference.npz is a hand-derived
proxy for kinematic diagnostics. Use the integrated physical trajectory
for object motion. MuJoCo receives the initial free pose and robot targets
without a grasp weld or subsequent object pose writes.

## Physical candidate selection

For an eligible RGB reference, the default search tries the observed
placement first. A confirmed return to a fixed support also permits a
single source mesh with MuJoCo half-extents of at least 6 mm, a median
half-extent up to 65 mm and a maximum up to 140 mm. The additional range
does not apply to a missing release. The source hand, event IDs, contact
windows and release evidence stay fixed.

The first phase has nine geometric proposals and up to four feedback proposals.
It considers the original registration, wrist-based horizontal placement,
a lateral approach, and overhand grasps from both ends of a footprint.
It can rotate the object onto another stable face. This may change its
initial appearance substantially. A convex hull test projects the centre
of mass onto candidate supporting facets. A minimum-area footprint guides
the opposing pads. The overhand solve jointly varies six coupled O6 commands
and a three-dimensional offset subject to joint bounds. Its costs include
pad distances, support clearance and a penalty for loading the same side.
Each wrist proposal is tracked along the arm and waist. Some candidates
limit the nominal rise to 68 or 49 mm to reduce slip.

If a feasible grasp fails, a second phase samples the triangle surface
deterministically by area. It searches opposing pairs within the friction
cones, prioritising accessible spans near the centre of mass and any measured
image anchor. The hand solver varies thumb direction, wrist pitch and
finger count. It measures each pad against the entire collision union.
Some alternatives use another balanced side face. Up to 32 additional
geometric fits are considered. Within each pair of feasible proposals a
linear friction-cone load fit ranks the nominal peak. This estimate alone
cannot certify force closure or reject a grip. A fitted candidate can remain
unplayed when its partner passes first.

The next phase tries up to 24 adjustments on the two highest ranked
overhand seeds. It changes finger unloading, clearance on approach and
withdrawal, or the initial horizontal registration by up to 2.4 mm.
A final phase retries up to three promising traces at four feedback weights.
It moves the six O6 drives toward the angles achieved in the integrated replay,
smooths tracking error over time and recomputes coupled joint targets. The
base, object pose and event times remain untouched by this adjustment.
A single pristine tracking scene is compiled per search and cloned before
each replay so that contact settings and robot targets cannot leak.
Each screened proposal gets a separate MuJoCo integration. Only the initial
object pose enters the search replay. A candidate must pass the physical
checks below and have exactly one matching rise peak per observed lift.
If the first proposals fail, the two most promising overhand traces can
seed wrist and finger corrections. Ranking uses opposing load, rise,
penetration and final tilt. Corrections can change the approach clearance,
closure, height and unloading motion. Each correction must pass a new replay.
The existing static tabletop contact setting applies to overhand candidates.
No object weld, per-frame repositioning, or additional hand friction is used.

Inspect the candidate's `grasp_search/selection.json` and numbered trial
folders. The first successful index is recorded as `accepted`. A null index
means that no trial passed. The first feasible proposal remains available
for diagnosis if every replay failed. If all poses are infeasible, the
stage raises an error. The final pipeline still performs independent
source-fidelity and replay checks. A successful search alone cannot
certify a run. For feedback trials, `seed_fit` and the initial idle-arm
clearance describe the proposal before adjustment. Use the physical
trajectory for the executed contact and penetration measurements.

To limit compute, set `upright_mesh_grasp` to an object such as
`{"search_attempts": 5}`. An explicit base budget disables
the extensions unless separate budgets are supplied. The base range is
1–13. Use `region_attempts` (0–32), `refinement_attempts` (0–24) and `tracking_attempts` (0–12) to limit
the additional work independently. Budgets include infeasible proposals.
A value of 1 keeps the previous single-fit path, as do an explicit
horizontal shift, custom pitch, nondefault yaw or specified approach.
The normal downstream replay remains enabled. The search has no provider
dependency. It cannot reconstruct a missing event from ambiguous RGB.

## Local refinement of a reviewed target

For a seed that picks up the object but loses opposed contact during the
return, call the following helper on the existing scene, full robot target
and ordered events. Use a fresh output folder.

```python
from Video2Sim.retargeting.return_search import refine_return

verified = refine_return(model, target, times, events, scene_xml, output)
```

The helper first resimulates the seed. On failed lift windows it can add
a smooth O6 closure pulse and use a damped arm Jacobian to advance or
reduce the vertical wrist excursion. It retains the observed contact
intervals, ignores all subsequent free-object poses and tries at most
24 adjustments. Selection uses the same physical replay checks. A return
value of `None` indicates failure. Read `selection.json` for the chosen
trial and its physical trajectory. This is a separate reviewed-seed
operation. Its results do not count toward the default search rate.

## Reference replay and L2 evidence

For single-hand tabletop lifts, the constrained replay is the L2 check.
A pose preview shows the intended coordination. In L2 the robot receives
soft targets and MuJoCo integrates a free object from its initial pose.
The same whole-clip check applies to a search trial and to the final
reference replay. An independent motor rollout is outside this check.

Read `physics.json` as follows.

- Require `mode == "reference_constraint_physics"`, `tabletop_evidence.level == "L2"`
  and `passed == true`. The level identifies the test even on failure.
  Inspect `acceptance_checks` for tracking, motion, contact and task failures.
- `tabletop_return.free_object` checks the free root and rejects a body
  or site weld or connection involving its rigid assembly. A replay must
  add no object welds and perform no active writes to the object state.
- `tabletop_evidence.peak_frames` lists the highest frame of each contiguous
  rise above 25 mm over the initial root height. The list must match
  the lift windows exactly. An extra pickup anywhere fails this check.
  Each lift needs simultaneous thumb and opposing finger loads above
  0.05 N in at least 90% of its samples. After the last release both
  hands must stay clear. Final height error must be below 10 mm.
- Verify the inferred hand and event count against independent annotations
  separately when available. L2 alone cannot certify agreement with the
  source video. Publication as `reference_ready` still depends on the
  pipeline's observation, repair and selection checks. A static mesh
  binding alone supplies no measured 3D object track.

To recheck a selected target, use a fresh output directory and the original
scene XML, assets, contact events and clock. The following example assumes
a saved target with constant pose columns for the free object. Use only
the integrated trajectory for its observed motion.

```python
import json
from pathlib import Path

import numpy as np

from Video2Sim.simulation.constraints import rollout

case = Path("case")
out = Path("recheck")
out.mkdir(exist_ok=False)
events = json.loads((case / "contacts.json").read_text())
with np.load(case / "target.npz", allow_pickle=False) as target:
    report, states = rollout(
        case / "scene.xml", target["qpos"], target["time_s"], events, out
    )
if report["mode"] != "reference_constraint_physics" or not report["passed"]:
    raise RuntimeError(report["acceptance_checks"])
print(report["tabletop_evidence"])
```

Record whether the target came from the bounded default search or additional
calibration. Replaying a supplied target verifies the chosen motion. It
does not repeat proposal generation or recover the original search budget.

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
before the next lift or final detachment, and finish detached on that support.
The final mesh axis must be within
10 degrees of its initial direction, including for horizontally resting items.
Inspect contact alignment and the original source evidence checks separately.
A constrained replay can pass the tabletop test and still be rejected by
the complete pipeline. The robot uses soft tracking constraints. Independent
balance, motor control and real-world transfer remain unverified.

A reviewed replay can also start directly from estimated contact windows
and known meshes. This skips automatic evidence selection and must be reported
separately from an end-to-end RGB run. In particular, a visually estimated
lift interval does not confirm release. Repeated lifts with an uninterrupted
grip count as multiple returns and one final detachment.

Run the CPU regressions with the Video2Sim environment active.

```bash
python -m unittest discover -s tests -p test_mesh_grasp.py -v
python -m unittest discover -s tests -p test_contact_search.py -v
python -m unittest discover -s tests -p test_grasp_regions.py -v
```
