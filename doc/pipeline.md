# Run YanLing

## Setup

Use a source checkout with Python 3.10 or newer and `ffmpeg` and `ffprobe` on
`PATH`. Use separate Python environments for simulation, animation and native
training. From an independent checkout, for example:

```bash
export YANLING_SIM_ACTIVATE="$HOME/venvs/yanling-sim/bin/activate"
export YANLING_HOI_PYTHON="$HOME/venvs/yanling-hoi/bin/python"
export YANLING_HOI_ACTIVATE="$HOME/venvs/yanling-hoi/bin/activate"
source environment/pipeline.sh
python scripts/check_runtime.py video
```

These paths must point to existing installations. The CPU workflow in
[delivery](delivery.md) is self-contained after installing its lock.
The [release guide](release.md) lists additional dependencies. A sibling
`BodyHand/` checkout is supported for existing laboratory setups.

| Variable | Override |
|---|---|
| `YANLING_BODYHAND_ROOT` | An alternate location for both environment installations |
| `YANLING_SIM_ACTIVATE` | A shell activation script for the pipeline and simulation interpreter |
| `YANLING_HOI_PYTHON` | An installed animation interpreter used by the unified pipeline |
| `YANLING_HOI_ACTIVATE` | A shell activation script for standalone Text2Video interaction |
| `YANLING_HOI_GL` | Optional OpenGL platform for the local human animation renderer. Defaults to EGL independently of the MuJoCo replay platform. |

Register the [animation resources](text-to-video/models.md) and
[simulation resources](video-to-sim/models-and-api.md) needed by the selected
route. The local video input can be tested through the video stage without
GPU inference or model weights. Install the `download`, `video`, or
`scene` extra into the active environment if the route needs it. See
[Text2Video provider configuration](text-to-video/README.md#video-provider-configuration)
for API credentials.

## Commands

Run from the repository root.

```bash
source environment/pipeline.sh
python -m yanling --prompt 'A person opens a pedal bin and drops a paper ball inside.' --gpu 0
```

- `--route auto` tries routes in task-dependent order and selects the first one
  to pass the requested stage. `--route all` runs all routes in one execution.
- `--route search --input-video /absolute/video.mp4` registers a local video.
- `--stop-after video` or `--stop-after simulation` limits the execution.
- `--augment-count` and `--augment-seed` set the number of variant requests and
  the sampling seed. The default requests four validated variants.
- `--resume /absolute/path/to/run --gpu 0` retries unfinished stages in place and
  reuses completed, verified handoffs. Change the prompt, route or configuration
  in a new run.
- `--results /absolute/output-root` changes the task-storage root.

## Results

```text
results/<task>/
  task.json
  latest.json
  runs/<UTC-timestamp>/
    run.json
    README.md
    events.jsonl
    inputs/
    configuration/
    text-to-video/<route>/{results,intermediate}/
    video-to-sim/<route>/{results,intermediate}/
    data-augment/<route>/{results,intermediate}/
```

The task identity follows the normalized prompt or a supplied task alias.
Each execution gets its own timestamp, input snapshots and stage reports.
Public media and accepted references are in the route's `results/` directory.
Intermediate inference, retry evidence and rejected candidates stay with the
same run. Shared model weights live in `checkpoints/`.

`latest_ready.json` points to a usable stage output. `latest.json` may point
to an attempt that is blocked or rejected. Read the run and stage manifests
before using an artifact for training. Execution reaching the final stage and
a reference passing the quality gate are reported separately.

Stage events bind reports to their upstream report hashes. Resume checks the
published files and their hashes before reuse. Native animation handoffs cover
the SMPL-X trajectory, object trajectory and scene XML. Changing a source
invalidates dependent stage results. `requested_through` records the requested
stage and `completed_through` records the highest stage with an accepted output.
The run also records input and configuration snapshot hashes. Recoverable stage
setup and I/O failures are recorded on that route, so automatic mode can try
its next route.
Use `python scripts/check_run_layout.py <run-directory> --load-scenes` to audit
the recorded links and open the published scenes.

## Capability and safety boundaries

The local interaction route has a pedal-bin deposit operator and a right-palm
push operator for a single slider or hinge. Its push trajectory uses a
compressive contact and fixed timing. Explicit lateral pushes, left-palm pushes
and other unsupported variants produce `unsupported_request`. Automatic mode
can try the other configured routes. Video-only object interaction still needs
measured object tracking before it can publish a robot reference.

Reference replay checks the initial pose and integrated contacts, validates
unit quaternions and rejects numerical divergence or a simulator clock reset.
It uses quaternion-aware interpolation. The constraints used by replay do not
establish autonomous balance or hardware safety.

## Augmentation

The dataset builder requires an accepted Video2Sim manifest. A rigid world
transform changes presentation but preserves relative geometry. For G1,
`DataAugment/planning.py` samples additional approach distance in three
bands (4.5–7.8, 16–39 and 44–86 cm) independently of the scene transform.
Medium and far candidates change lateral offset, stance width and heading.
The scheduler favors bands with fewer accepted samples within a finite budget.
The report also counts accepted positions in 20 cm by 15 degree bins using
measured initial pelvis-relative geometry. Bins describe coverage, not success
on unseen placements.

The planner works backward from the source stance on a level floor. Short
approaches can leave one foot planted. Longer approaches alternate support
and change stride duration, swing height and heading. Bounded leg IK fits
the foot paths. Held free objects move with the initial torso before the
unchanged interaction suffix. This is a kinematic approach to the demonstrated
stance. It does not solve new in-contact routes or plan around obstacles.

For a known target and calibrated head RGB camera, a sparse first-hit ray
test rejects zero visible hits. Missing camera evidence is recorded as null.
Each proposal must pass the existing constrained replay. With `augmentation_motor_check` enabled, the
builder records independent BONES-SEED diagnostics for 41-actuator G1
scenes. In the default `replay.mode=reference` setting, failures in this
diagnostic cannot reject a reference or retime its commands. Motor mode
also requires a successful independent replay. See the candidate motor report for loaded
contacts, balance and task checks. Diagnostics from unaccepted reference
clips remain separate from training manifests.

### Approach variants for reference review

Run `python -m yanling review "$SOURCE" --route search --per-band 4 --seed 42`
to create a new run from an exported reference. See the
[handover guide](delivery.md) for accepted input schemas and checks.
The lower-level `python -m DataAugment.review "$SOURCE"` operates in place
on an existing review run with a supported source and an empty augmentation
output directory. It
varies the G1 start relative to the scene and keeps object placement fixed.
Only the approach is fitted. The planner retries longer swing durations and
limits leg acceleration. The source poses and relative timestamps remain
unchanged from `prefix_frames` onward. Each sample contains `reference.npz`
and shifted `contacts.json`. A source frame of -1 marks an added frame.

The preview planner shifts the pelvis toward the next support foot before
toe-off. It uses a linearized inverted pendulum response, recomputes the
required ground wrench with MuJoCo inverse dynamics, and refits the legs
for up to five iterations. Swing duration retries leave both foot anchors
fixed. The final 0.33 seconds blend toward the source entry velocity.

The approach and the first interaction frame must pass three geometric
tests. The projected robot center of mass stays inside the double support
polygon during double stance. The estimated zero moment point stays inside
the current ground support polygon. The linear inverted pendulum capture
point stays inside the hull of available contacts over the next 0.55 seconds.
A sole sphere counts within 6 mm of the floor. The friction demand limit
is 0.55 and the join velocity change limit is 0.08 m/s for the pelvis and
center of mass. These are screening parameters, not hardware measurements.

The interaction audit uses knee contacts during deep crouches, carried
object inertia, chair inertia with a nominal rolling resistance coefficient
of 0.02, and the pedal and linked lid hinge torques. The press estimate
estimates vertical loading at the annotated point and accounts for the pedal stop when detected. The capture check uses planned contacts
and does not prove that the motors can reach them. Both the review command and the verified dataset
builder require the approach screen and full-clip support audit. The verified
builder also runs physical replay. Review approval covers inspection only.

The checks cover head camera visibility at startup, joint ranges, motion
acceleration, up to 5 mm of horizontal support sole drift and up to 10 mm
of geometric overlap during approach. Inspect counts and failures in
`result.json`. An unfilled band yields `incomplete`. A full set yields
`kinematic_review`. Motor probes are separate diagnostics. Neither status
authorizes training or establishes dynamic balance, grasp forces or task
success under motor control.

### Measured approach handoff

With the G1 motor check enabled, the builder first replays the unmodified
source with BONES-SEED. Check `seed_motor` for failures already present in the
skill. Each variant must pass its own final validation even when the seed passes.
The approach provides a nominal path. The tracker receives the complete command
sequence, including future samples, from the first step. An offline prefix probe
finds the best three-frame interval within the first 1.2 seconds of the source,
stopping before a contact transition or a lifted foot. A source that starts
at a transition is checked at frame zero with the preceding approach samples.

For each interval, the largest normalized error determines the score. Trial
limits are 4 cm pelvis position, 5 degrees heading, 3 cm per ankle, 5 degrees
per foot heading, 4 degrees torso tilt difference, 0.10 m/s pelvis velocity
difference and 8 degrees RMS over 29 body joints. Positions and headings use
the target root frame when available. Sole height is a geometric precheck.
The full replay checks force at planned sole sphere locations for support
phases. Other contacts retain their explicit local point targets.

If nominal timing misses, the builder tries duration factors 0.88 and 1.12.
A quintic taper returns to the original rate at the nominal matched frame.
Sample indices, poses, grasp timing relative to contact and the interaction
suffix stay intact. Read `time_s` for these nonuniform references. At no
point does the probe overwrite a running simulation or splice in a measured
pose. Each trial starts from the initial state. In motor mode the final replay must confirm
the selected frame and pass the full task checks. See `handoff.trials`
and `confirmed_handoff` in the candidate report. This is offline selection,
with no online controller switch or external model call.

### Grasp transfer

For an isolated single-hand grasp of a free object, the pickup branch samples up
to 2 cm per horizontal axis independently of the robot. A quintic blend offsets
the approach and recovers the original placement by opening. A terminal carry
retains its offset. Arm IK preserves palm orientation and the finger schedule.
Multiple holds or shared targets skip this edit. The same candidate can
include both a pickup adjustment and an approach. All grasp proposals use the configured O6
motor limits and require strict hold and replay checks. Explicit opening events
also require a measured contact loss. The body remains reference-constrained.
Each accepted sample includes the command in `reference.npz` and the integrated
state in `replay.npz`. See [policy training](policy.md) for the separate
free-base collection loop and the optional `--train-episodes` argument.

### Paired control

Use [Video2Policy](video2policy.md) to generate paired motor data for the calibrated chair scene.
Use [the native training entry](native-policy.md) after paired physical demonstrations
are available. Pass the upstream run with `--run` to keep calibration evidence and
policy attempts together. The original `--train-episodes` option selects the compact
diagnostic. It cannot create the recovery demonstrations needed by the native route.
