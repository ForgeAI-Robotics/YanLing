# Third-person G1 and O6 retargeting

Run from the project root after setting up [Video2Sim](models-and-api.md).

## Choose the starting point

| Command | Inputs | Computation | Acceptance |
|---|---|---|---|
| `yanling retarget` | A new video and task description | Human observations, scene inference, joint mapping, contact correction and physical validation | Standard Video2Sim gates |
| `yanling retarget --recorded` | Exact recording, saved human observations, scene proposal and calibration | Refit the proposal, project contacts and joint limits, solve support, check the final motion and render | Kinematic review only |
| `yanling review` | Existing scene reference manifest | Check the export, fit support if needed and sample approaches | Kinematic review only |

```bash
source environment/video2sim.sh
python -m yanling retarget --input-video /absolute/take.mp4 \
  --prompt 'Push the chair under the desk' --gpu 0
```

Fresh inference uses GVHMR and the configured CHORD hand runtime. It estimates
scene geometry and contact events, fits G1 with UMR and a human segment prior,
and maps hand observations to six O6 motors per hand. The other five hand joints
on each side follow their mechanical couplings. Body, hands and scene share a
clock. Contact calibration selects collision surfaces close to the observed
contact. The final projection uses the same surfaces during confident contact,
without extending attraction into the padding or beyond a known opening frame.
The support pass preserves finger motion. Rendering and free-object simulation
are evaluated separately. A new clip never selects a recorded fit by filename.

## Reproduce the December 14 calibration

The three recordings began as independent experiments. Each had already
produced an initial G1 and object trajectory before the joint calibration pass.
Those **proposal trajectories** are required inputs here. They include motion
of the robot and objects, and cannot be reconstructed from the SMPL-X body
alone. This mode does not rerun the original perception models or regenerate
the proposals. Keep it out of video-only benchmark results.

| Profile and take | Historical proposal | Calibration on the 30 Hz recording clock |
|---|---|---|
| `jug` · `carry_bucket.mp4` | UMR body, CHORD hand observations, registered jug, O6 neck fitting and a contact latch during lift and turn | Repair right neck contact from frame 122 and left shell support from 228. Remove inactive constraints and mocap guides before final projection. Check lift and knee contact. |
| `chair` · `push_chair.mp4` | UMR, body-associated hand tracks, registered chair and desk, prior 50 Hz contact replay | Use the verified 325-frame recovery of the damaged recording. Match first bilateral contact and desk arrival, retime the push, refit foot placements and both palms on the backrest. Check final desk contact. |
| `pedal` · `throw_rubbish.mp4` | UMR, HaWoR hand observations, paper, pedal and bin masks, previous scene trajectory | Fit stance and swing, couple lid angle to pedal angle, begin opening the hand at frame 74 and guide the paper toward the bin center. Check foot contact, lid opening, release and final containment. |

The recorded object paths are prescribed. A rising jug or deposited paper in
these movies does not establish free-object grasp stability. The contact limits
measure geometry only. A separate motor rollout is required for execution.

### Local resources

Keep recordings, weights and private scene files outside version control.
The default registry uses links under `checkpoints/video-to-sim/reference/PROFILE/`.
An alternative `--resources /absolute/registry.json` accepts a JSON object keyed
by profile, each value mapping the names below to files relative to the registry
or absolute paths. Original XML mesh dependencies must resolve. The body model
is `checkpoints/video-to-sim/body-models/smplx/SMPLX_NEUTRAL.npz`.

| Resource | Contents |
|---|---|
| `observations` | Source SMPL-X poses and shape in NPZ format |
| `proposal` | Pre-calibration scene qpos and fps in NPZ format |
| `proposal_scene` | Original MuJoCo XML defining proposal joint order |
| `scene` | Calibrated scene XML with the same joint order |
| `prefix` | Chair only, recovered video matching the observations |

```bash
for take in carry_bucket push_chair throw_rubbish; do
  python -m yanling retarget --recorded --input-video "$TAKES/$take.mp4"
done
# Optional review augmentation, one approach per distance band
python -m yanling review "$RESULT/result.json" --per-band 1 --seed 42
```

Set `TAKES` to the original video directory and `RESULT` to a printed results
directory. Use `--no-render` to skip movies. The original recording and every
registered input must match the SHA-256 in `config/reference/`. The template
digest is recorded in the alignment report.

### Solver and audit

1. `Video2Sim/reference/recording.py` rebuilds segment directions and calls
   `retargeting/source_reference.py`. Synchronized clips keep their nominal
   timing. Event anchors or monotone matching handle longer proposals.
   The time map applies to the root, fingers and objects together.
2. `reference/fit.py` applies the recording calibration, ankle targets and
   bounded arm and finger repairs. The historical first arm pass used raw
   closest-point ordering. Only this compatibility pass reproduces that choice.
   The final projection and new clips use oriented closest points.
3. `retargeting/stabilize.py` evaluates support candidates while bounding palm
   drift, overlap, acceleration and changes in body direction.
4. `reference/audit.py` remeasures the final motion. The recorded checks require
   gap at most 3 mm throughout each specified grasp window, peak overlap below
   10 mm, body and finger acceleration at most 35 and 60 rad/s² respectively,
   valid joint ranges, unchanged O6 angles during support fitting and task checks.
   Time intervals include the start and exclude the end.

`intermediate/` keeps the alignment, candidate, calibration, support and geometry
evidence. `results/` contains a portable scene, reference, events, manifest and
optional synchronized comparison. Invalid resources or failed checks terminate
the attempt. Inspect the failure log before starting a new run. No fallback to a
delivered trajectory or a different take is permitted. Compare all motion arrays
and contact events against a separate delivery only after solving.

## Automatic calibration for a new RGB take

For a benchmark, use a separate output root. Supply the original clip and
description. Keep fitted human and object labels outside inference.

```bash
source environment/pipeline.sh
python -m yanling --route search --input-video "$VIDEO" --prompt "$DESCRIPTION" \
  --results "$EXPERIMENT/results" --gpu 0 --stop-after simulation
python -m Video2Sim.reference.compare "$RUN/video-to-sim/search/results/result.json"
```

Set `RUN` to the run directory printed by the first command. A completed
diagnostic replay can be inspected even if the pipeline reports failure.
`comparison.mp4` shows the RGB take, the fitted G1 trajectory and the physical
replay. `comparison.json` binds them to the result manifest. It compares
surface distances inside the same calibration intervals. The 3 mm fraction
counts proximity, including penetration. Check the reported overlap as well.
These diagnostics do not grant training approval.

1. **Hand evidence.** When fewer than half of either hand's frames have global
   observations, the installed CHORD runtime runs one local detector pass
   around confident ViTPose wrists. Two image scales, a body-relative box size
   check, arm direction and one-to-one matching reject inconsistent boxes.
   Detections need a second frame within two ticks. HaMeR estimates MANO
   parameters for the accepted crops. The combined mask preserves verified
   global observations. Local wrist pixels come from the body estimator.
   The run retains raw masks, detector boxes and provenance. Estimated poses
   in hidden frames never count toward observed hand coverage.
2. **Scene calibration.** Contact events determine the active surfaces and
   support phases. For free objects in director proposals, fit one planar
   translation from the median palm residual per supported hand event. Limit
   the displacement to 10 cm. Require 5 mm mean improvement and at most 1 cm
   deterioration per event. This preserves displacements and rotations and
   does not attach the object to the robot. No mobile registration is applied
   to native animation tracks.
3. **Support and retries.** If the first support QP is primal infeasible,
   try a direction at twice and then four times the trust radius. Cap the
   applied step at its original bound. Check root acceleration, body motion,
   hands and balance again. Unresolved support is reported as a failure.
   The scene loop records each attempt, stops on repeated identical input
   errors, and uses the configured time, attempt and stagnation budgets.
   Keep failures in benchmark denominators. After a code fix, use
   `python -m yanling --resume "$RUN" --gpu 0 --stop-after simulation`.
   Stage reuse requires matching input fingerprints and output hashes.
4. **Interpretation.** A SAM3 mask measures image-space visibility. A
   director-proposed mobile trajectory remains an estimate. The current
   training gate requires additional asset verification for an external
   object. A constrained robot replay alone cannot establish motor success.

### Paired recording controls

Run `python -m Video2Sim.reference.controls /absolute/path/to/results/result.json`
after a recorded fit with an unchanged source clock. The command checks both
O6 hands for preservation during support fitting and writes geometry and balance
measurements to the sibling `intermediate/controls.json`. It compares the final
fit against its pre-support candidate and against the same final fit with
the original aligned finger coordinates. The scene trajectory is prescribed.
