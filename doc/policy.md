# Train a whole-body interaction policy

Use one training command per prepared scene. The adapter specifies the scene
physics, contacts and success checks. The optimizer, schedule and selection
procedure are shared. See [training and evaluation](interaction-policy.md)
and [native runtime setup](native-policy.md).

## Prepare an input bundle

Start with an accepted, independently replayed motor dataset. Put the files
together in a directory under its owning `results/<task>/runs/<timestamp>/`
with a `run.json` at the run root. Use a separate run for each dataset.
The public release provides the loader and training code. You supply the
scene export, motor replay evidence, reference clips and BONES-SEED weights.
A video, a kinematic review or a chair demonstration bank still requires a
compatible scene export before training.

| File | Contents |
|---|---|
| `robot.xml` | G1 with the O6 joints and collision geometry expected by [the environment](../Policy/interaction/environment.py) |
| `manifest.json` | Ordered `hand_names` for 22 joints, plus the scene settings below |
| `independent.json` | Report from an independent replay of the supplied motor commands |
| `reference_0000.npz`, … | Contiguous, zero-based clips at 50 Hz, with no other NPZ files in the folder |
| `target.xml` | Manipulation object for `jug`, `bag` or `panel` |
| `bin.xml` and `paper.xml` | Articulated bin and free paper for `pedal` |

For manipulation, include `task` matching the adapter, a MuJoCo `timestep`
that divides 0.02 seconds, a list of contact `pairs` for `MjSpec.add_pair`
and a `servo` object with `kp`, `kd` and `effort_limit_nm`. Keep the joint
order, dimensions and named geometry consistent with the scene adapter.
The disposal adapter uses its own bin geometry and hand gains.

The motor report must record `independent=true`, `passed=true`,
`tracker_loaded=false`, an empty `veto` list and a nonnegative
`max_state_velocity_error` below 1e-7. The loader checks these fields and
hashes the supplied files. Indexing does not run a motor replay or certify
the provenance of a report. Use trusted exports and keep referenced meshes
and external dependencies available.

## Reference tensors

Each NPZ contains a scalar `fps` of 50, unique `body_names`, and finite
numeric arrays. T counts frames and B counts named bodies. Use the BONES
body order and MuJoCo quaternion convention. The maximum length is 900
frames. The scene checks require at least 166 frames for the panel, 146 for
the bag and 16 for other adapters.

| Scope | Fields and shapes |
|---|---|
| All clips | `joint_pos`, `joint_vel` (T, 29), `hand` (T, 44) with positions and velocities |
| World coordinates | `body_pos_w`, `body_lin_vel_w`, `body_ang_vel_w` (T, B, 3), `body_quat_w` (T, B, 4) |
| Manipulation | `hand_targets` (T, 12), `object_pose` (7,), `contact` (T,) with an active phase |
| Jug and bag | `target` (T, 13) for free-body pose and velocity |
| Panel | `target` (T, 2) for button displacement and velocity |
| Disposal | `bin_pose` (7,), `hinges` (T, 4), `paper` (T, 13), `grasp` and `press` (T,) |

The current disposal evaluation expects 51 reference clips. The bag adapter
also consumes the annotated grasp event from the 30 Hz source timeline.
The [input validator](../Policy/interaction/inputs.py) defines the exact
file checks. The adapters assume compatible physical assets and event timing.

## Index and run

Set `BUNDLE` to the directory containing the files above. For a jug scene,
create the index once after motor verification.

```bash
source environment/native-policy.sh
export BUNDLE="$RUN/data-augment/interaction/results"
python - <<'PY'
import os
from pathlib import Path
from Policy.interaction.inputs import describe
from Text2Video.artifacts import write_json

data = Path(os.environ["BUNDLE"])
write_json(data / "policy.json", describe(data, "jug"))
PY
export DATASET="$BUNDLE/policy.json"
python -m yanling train "$DATASET" --check
python -m yanling train "$DATASET" --gpu 0
```

Set `RUN` to the existing run directory before using the example. For the
other adapters use `describe(data, "pedal")`, `describe(data, "panel")`
or `describe(data, "bag", grasp=event)`. The bag event has `kind` equal
to `grasp` and `start_frame` from the source annotation.

The check verifies input digests, the initialization and both stage
configurations. Launching training creates a timestamped directory under
`policy/interaction/intermediate/native-course/`. Each stage stores its
request, checkpoints, evaluation records and selection summary.
Use `--resume` at a completed stage boundary with unchanged inputs.
A partial stage is preserved for inspection. A fresh command creates a new run.

## Refine and review

```bash
python -m yanling train "$DATASET" --gpu 0 --refine
# Set JOB to the directory printed after "Refinement".
python -m yanling train "$DATASET" --gpu 0 --review "$JOB"
```

Refinement verifies the latest run and compares the best development
scores from foundation and continuation. A tie keeps the foundation
actor. The job records the source path and its review in `request.json`.
The command prints
the selected controller path under `bound-validation/<timestamp>/selected.pt`.
Pass the refinement job directory to review. Keep its original paths intact
so that review can verify the parent, inputs and candidate checkpoints.

## Calibrate and confirm

Set `VALIDATION` to the directory printed after `Bound validation` by
`--refine`. This is the directory containing `selected.pt`, one level
below `bound-validation/`. Use the same directory for every seed.

```bash
set -e
for seed in 0 1 2; do
    python -m yanling train "$DATASET" --gpu 0 --physical-from "$VALIDATION" --seed "$seed"
done
python -m yanling train "$DATASET" --gpu 0 --confirm-from "$VALIDATION"
```

Each seed uses the same selected actor and 600-step refinement. If the initial
controller meets the early stopping rule, one seed suffices. Add
`--reuse-stages` to a calibration command to resume a unique saved fit per
stage and seed. Keep the original dataset, validation and checkpoint
paths intact. The default is one replay worker. Set
`YANLING_REVIEW_WORKERS` to 2 or 3 if GPU memory allows.

Inside `$VALIDATION`, inspect the following files.

| Output | Contents |
|---|---|
| `calibration/<stage>-search/seed-N/<time>/` | Training draws, complete outcomes, candidate and development evaluations |
| `physical-course/seed-N/<time>/selection.json` | Promotion decisions, validation digest and selected checkpoint identity |
| `physical-course/seed-N/<time>/selected.pt` | Frozen policy and fitted feedback parameters |
| `physical-course/confirmation/<time>/summary.json` | Seed ranking, fresh replay counts, case IDs and evaluation digests |

Confirmation ranks the latest completed run for each seed by development
completion rate, number of cases completed on all three repeats, lowest
repeat score and finally lower seed number. The command reloads the chosen
checkpoint and runs the [evaluation protocol](interaction-policy.md#frozen-review).
Use trusted local checkpoints. The native runtime loads serialized PyTorch objects.
