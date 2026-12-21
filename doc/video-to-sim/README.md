# Video2Sim

See [RGB tabletop grasp calibration](mesh-grasp.md) for automatic O6 mesh grasp calibration.

Video2Sim converts a human demonstration into a G1 + O6 simulation reference.
Use the [unified pipeline](../pipeline.md) or start from existing media.

```bash
source environment/video2sim.sh
python -m Video2Sim --route search --input /absolute/video.mp4 \
  --prompt 'A person lifts a parcel onto a table.' --gpu 0
python -m Video2Sim --route interaction \
  --input results/TASK/runs/TIMESTAMP/text-to-video/interaction/results/result.json --gpu 0
```

See [model, asset and director setup](models-and-api.md) for runtime resources.
The search and generate adapters consume an existing video or manifest.
The interaction adapter consumes the structured human body, fingers, objects
and scene from Text2Video. `--work` resumes a stage inside its run.
`--scene-spec /absolute/scene.json` supplies an explicit scene proposal.

## Video motion smoothing

For search and generated videos, stage `02_human` saves `human_motion_raw.npz`
before resampling and `human_motion.npz` for downstream use. The native
animation route keeps its supplied motion. Configure `perception.smoothing`
in `config/video2sim.json`. The defaults use a centered 40 ms Gaussian
standard deviation for translation and sign-aligned body quaternions,
with step limits of 3 m/s and 12 rad/s. These are reconstruction settings,
not hardware limits. Set `enabled` to `false` to bypass the temporal filter.

Each hand uses its own observation mask. When the original HaMeR log is
available, interpolated and repeated boxes are excluded from global detections.
An independent local RGB detection can still supply the pose. A legacy cache
without this log uses its supplied visibility mask. Resampling keeps each
hand sample paired with its mask.

| hand_observed | hand_held | Interpretation |
|---|---|---|
| true | false | Update local finger rotations with a 25 ms time constant and a 15 rad/s limit. |
| false | true | Keep the last filtered fingers and hand shape. The wrist follows the body. |
| false | false | No detection yet. Neutral finger rotations are placeholders. |

The O6 fitting stage smooths each observed segment separately and copies the
last fitted controls across gaps. No held frame counts as contact evidence.
An occluded release cannot be recovered by holding the last hand pose.
Later contact optimization may change the fitted robot motion.

## Batch RGB retargeting

Create a JSON list with a unique ID, an existing video and a task prompt
for each job. A job may also specify a Video2Sim scene configuration,
including static mesh bindings. Resolve the video and configuration paths
relative to the plan file. Use lowercase letters, digits, underscores and
hyphens in IDs, starting with a letter or digit, up to 48 characters.

```json
[
  {"id":"cup-01", "video":"clips/cup.mp4", "prompt":"Lift and replace the cup."},
  {"id":"bottle-01", "video":"clips/bottle.mp4", "prompt":"Pick up the bottle and put it back.", "scene_config":"configs/bottle.json"}
]
```

From the repository root, activate the usual model and director setup and
choose physical GPU indices available on the host.

```bash
source environment/pipeline.sh
python -m yanling.batch_retarget jobs.json --results results/rgb-batch --gpus 0 1
```

Each GPU runs one process at a time. Each clip follows the same search route
as a single supplied video and stops after simulation. The batch starts no
augmentation or training. Supply a new output directory. Each ID gets its own
pipeline.log, job.json and results tree even when prompts match. The final
runs.json lists run directories in input order. Failed or rejected jobs do
not cancel later jobs. The command returns 2 if any job did not complete.
Keep the original reference readiness decision when using any output.

## Reference review and motor evaluation

The shipped configuration sets `replay.mode` to `reference`. A controller
is optional for pose fitting. The normal pipeline uses constrained body
tracking and free scene objects for physical validation. Contact, source
orientation, object movement, grasp and release checks remain in place.
Use `motor` to run the SONIC and independent motor workflow described below.
Older configurations that specify actuation without a mode keep motor behavior.

For existing calibrated scenes, the cached review path below produces a
kinematic reference. Inspect the comparison video, geometry metrics and
contact windows. A `kinematic_review` manifest contains prescribed scene
poses and can retain failed physical diagnostics. Only a separately
validated `reference_ready` manifest enters the dataset builder.

## Reconstructing the three recorded interactions

Use the [recording protocol](recordings.md) to start before contact calibration
and support fitting. The standard fresh-video path keeps the detected hand
surfaces active during trajectory projection. An opening frame ends surface
attraction. The retrospective recording protocol preserves its original fit
parameters for numerical comparison.

## Processing

| Stage | Responsibility |
|---|---|
| Perception | Preserve video timestamps. For search and generate, estimate body with GVHMR and hands with the public CHORD ViPE and Dyn-HaMR front end. For interaction, read the animation's recorded SMPL-X fingers. Preserve per-hand visibility. |
| Contact analysis | Record the source effector, object part, interval and point before computing the G1 pose. Native animation provides synchronized surfaces. Video uses visible evidence before the scene pass assigns object-local points. |
| Scene construction | Preserve native assets and object tracks. For external video, Astra proposes bounded geometry and independently marks visible parts such as pedals, hinges, or handles. Registration fits grounded asset yaw and XY in the GVHMR camera and checks held-out frames before retargeting. |
| Retargeting | Use UMR for whole-body correspondence. Align the CHORD hand tracks to the GVHMR person's wrist projections and fit O6 to the palm-relative fingertips on that timeline. Preserve follower couplings and refine body alignment around contacts. |
| Replay and validation | Check contact and motion quality with constrained robot tracking and free objects. Motor mode adds independent free-base execution with 29 G1 motors and 12 O6 motors. |

For external video, scene proposals are hypotheses. Available image tracks
retain visibility and timing, while metric 3D object motion still requires an
observed trajectory backend. External object interactions without that
evidence produce diagnostics. Native animations provide their recorded object
motion and geometry.

Image orientation runs for grounded objects on the search and generate routes,
including explicit scene proposals. `source_orientation.enabled=false` skips
the network request for offline diagnostics. Occluded, rotationally ambiguous,
and inconsistent landmark fits are marked unverified. `source-orientation.json`
records the ViTPose camera check, fit status and held-out error. The proposed scene and the response
with source frame names remain in the intermediate stage. The native route
uses the supplied geometry and synchronized object poses as its source.

Contact constraints use supported observed or inferred events with confidence
at least 0.7. Native constraints also require corresponding geometric
evidence. Frame sampling is configurable with
`director.contact_sample_fps` and `director.max_contact_frames`.
Occlusion remains explicit. A task may involve a hand, a foot, both or
neither.

For source-confirmed native hold and release, O6 contact repair can adapt a
closed pose to the object's collision geometry. The six independent motor
targets stay constant during the observed hold. Passive joints follow the O6
asset's couplings. The repair decays the finger and wrist corrections during
the recorded opening and restores the source-driven targets by detachment. It preserves
the source object trajectory and the other hand. If sampled human mesh
contacts confirm palm support with opposing fingers, a retry prioritizes the
palm and targets two opposing long fingers. The repair loop also tries thumb
opposition. Candidates undergo a static gravity screen and free-object replay.
Candidate ranking also samples the held trajectory's rigid-body wrench demand
at the object's center of mass. An optimization fits that force and moment
with the O6 collision patches at 70% of the asset friction and reports the
unmet load and required compression. The ranking combines load support with
the existing geometry and gravity screen. A fixed-hand proxy also reports
drift under the moving object's equivalent inertial load. It is diagnostic.
The final free-object replay uses only scene physics
and the selected robot commands.

The physical report records contact coverage and the first lost-contact frame,
per-region normal force, actual and required object-frame wrenches, and object
translation in the O6 palm frame. The
optional `replay.o6_motor_probe` setting uses the same submitted reference
with torque-limited simulated O6 motors and produces
`08_physics…/o6_motor_probe/physics.json`. Example configuration:

```json
{"sides": ["right"], "kp": 4.0, "kd": 0.08, "effort_limit_nm": 0.6}
```

These values are exploratory simulation parameters. The default
`replay.actuation` uses bounded G1 and O6 motor commands. The optional O6 probe
retains constrained body tracking for isolated finger experiments. Both
integrate free object motion through contact. The public `physics.json`
records the replay mode, balance, motor tracking and loaded contact-point
coverage for each phase.
Setting `wrench_gain` between zero and one enables experimental
feed-forward motor torque on observed single-hand holds. It maps feasible
contact forces through the O6 point Jacobians and follower couplings. It
stops at the source opening and stays within the same motor cap. The
reference-pose servo remains active throughout. See
[CHORD](https://nvidia-isaac.github.io/video_to_data/chord/) for the
object-centric wrench representation that motivated this approach.

For profiles that use low stiffness to maintain a grasp, optionally set
`release_pd` to `{"kp": 4.0, "kd": 0.08}` to track the source opening with
a separate position and velocity servo. It takes effect after the observed
opening for the corresponding side and resets when another hold starts.
The same effort limit applies. Select the release gains using measured hand
tracking at both opening and detachment.

## Task acceptance and motion fidelity

Video-derived contacts stay attached to the same points in object-local coordinates. Grounded assets are registered with the observed bearing and heading relative to the actor's pelvis in the source. For foot presses, repair translates the whole asset in both horizontal axes toward the motor landing while preserving asset yaw. A stable displaced sole can also supply a horizontal placement proposal when the swing is too low. Only a new motor replay establishes loaded contact and mechanism travel. The default distance adjustment limit is 0.22 m (`repair.object_alignment_max_m`). Child parts and hinges move together. Height, scale, source timing, and local anchors are preserved. Registration and selected translations are written to `results/scene-alignment.json`.

At each contact boundary the motor audit compares two angles to the source.
The first is the asset's orientation relative to the actor's heading. The
second is the bearing from the actor to the asset. The default error limit is
25° (`replay.max_relative_object_heading_error_deg`). `physics.json` records
both errors and whether the source orientation was verified. Relative
orientation is required in addition to the contact, mechanism, and balance
checks.

For a source-observed release into a receptacle, the receiving opening supplies an arm target at detachment. The arm withdraws horizontally before lowering toward its resting pose. Candidates vary arm clearance while retaining the observed O6 targets. The motor audit checks the palm relative to the opening at measured detachment and checks collisions during withdrawal.

Compare the completed retarget and its physical replay with the synchronized
human motion. The diagnostic measures body landmarks, palm-relative
fingertips, free-object translation and fingertip displacement during
opening. It reports discrepancies under `replay.fidelity`, including the
default 20 mm release-displacement tolerance.

Publication requires a safe reference and a completed simulated task.
Physical checks retain the collision, robot joint tracking, reference
acceleration and mechanism requirements. Each carry requires at least 90%
hand contact coverage with no continuous gap longer than 100 ms before hand
opening. A deposit needs a measured release in the expected window, the
required mechanism travel at release and final object containment. Exact
fingertip matching, reference-relative payload drift, the estimated flight
projection and palm orientation remain in the reports to guide debugging.
A completed deposit can pass despite a projected miss.

After contact refinement, the arm clearance solve uses the robot collision
geometry to separate idle limbs from nearby geometry. It changes only the
idle shoulder, elbow and wrist angles and preserves each active contact
window with a transition buffer. The solve targets 3 mm of clearance with
bounded joint changes. After smoothing, it projects again and checks both
keyframes and interval midpoints. The report lists unresolved clearance and
penetration frames in `contacts.idle_arm_clearance`. Idle-arm penetration above
the 0.2 mm numerical tolerance rejects the candidate. Contact target residual
and pose deviation remain diagnostic after physical task validation. Missing
contact evidence, joint-limit violations and unsafe motion still reject it.

An attempt that fails the acceptance checks triggers the next local refinement
within the configured retry budget. The same gate runs again before
publication. If no attempt passes, the run publishes a failed manifest and
diagnostic artifacts. Each attempt stores `physics_screen/motion_fidelity.json`.
The selected run exposes `motion-fidelity.json` with the failure codes,
worst release frame and finger, and target versus realized detachment angles.
Thresholds for the source comparison are configured in `replay.fidelity`.

## Outputs

The route publishes `result.json`, assessment, and any accepted replay,
reference trajectory and portable scene under `video-to-sim/<route>/results/`.
The sibling `intermediate/` contains observations and retry evidence. Video
routes publish `hand-observations.json` with the input digests, matched tracks,
and observed-frame counts. A
preview can exist for a rejected run. Check the final manifest before using
its artifacts for augmentation or training.

### Human-command synthesis and independent G1 replay

With motor actuation enabled, each candidate has two free-base simulations. The
first uses the SONIC human encoder with 24 SMPL-X joint positions, two wrist
commands per axis and live pelvis orientation at 50 Hz. Observed foot presses
trigger bounded swing trials using measured toe-to-anchor displacement. The
trial selection favors a complete upright rollout, then loaded contact
coverage. The second simulation starts from the selected initial state and
uses the G1 encoder to follow the synthesized body trajectory. Both use the
source O6 targets and passive object dynamics. Independent replay retains
the original mechanism targets for evaluating task completion.

The selected trial and per-contact force coverage are in
`results/motor-synthesis.json`. The integrated first-pass states are in
`results/motor-synthesis-trajectory.npz` and the independent replay is in
`results/physical-trajectory.npz`. A failed synthesis or failed independent
contact check blocks reference publication.

The nominal stance uses both observed ankles and the source pelvis heading
before scene placement. A failed press can adjust the human motion command offline. The body motors follow SONIC without an additive foot controller or swing joint bias. The final G1 replay
receives body tokens and robot proprioception alone. Bounded offline tracking
corrections may adjust the 29 body command channels near observed contacts.
Each candidate is replayed from reset. The O6 command sequence and recorded
mechanism targets are preserved throughout.

When a calibrated source camera is available, a supplied contact pixel is
back-projected onto the declared part before robot scene placement. The local
anchor and its binding status are recorded in the contact event. A missed
surface is unresolved evidence and enters the scene repair loop.

For a controlled comparison with a previously registered WholeBody experiment,
run the following after activating the Video2Sim environment:

```sh
python -m Video2Sim.evaluation.command_parity --video "$SOURCE_VIDEO" \
  --bundle "$REGISTERED_MOTOR_BUNDLE" --results "$RESULTS_ROOT"
```

The video digest must match the bundle. YanLing consumes its calibrated scene,
initial state, adjusted human commands and O6 commands. It re-executes all
motors in MuJoCo, then runs a second SONIC controller on the resulting body
trajectory. The two videos and per-pass contacts are diagnostic outputs. Use
the standard Video2Sim CLI to reconstruct a new video's scene and commands.


Before fitting a grounded tread or a receiving opening, the optional motor route
runs G1 on the floor without task objects. It measures downward sole crossings
at the surface height and observed O6 opening above the rim. Placement fits one
horizontal translation per object to the available contact footprints, with
unchanged yaw. Missing crossings and incompatible constraints are recorded in
`scene-alignment.json` and fail the placement gate. The subsequent loaded replay
tests whether the object actually responds. The robot-and-floor sweep, body
synthesis and independent replay all rely on SONIC for balance.

For a source-observed foot press or opening over a receiving region, scene assembly
measures sole and palm positions during the corresponding event window. If a
single object translation cannot satisfy the events, it tries bounded, smooth
changes to the relevant limb landmarks in the SONIC human command. Each candidate
runs on the floor again. A completed sweep must reduce the number of infeasible
objects to replace the baseline. The selected command changes are also used in
the scene with collisions. See `scene_alignment.json` under the scene attempt for
each measured position, candidate adjustment and selected trial. A feasible
placement alone does not establish that the mechanism opens in independent replay.

The real-reference paper-drop recording uses the measured WholeBody bin in
`Video2Sim/assets/pedal_bin_real_reference.xml`. The mapping under
`measured_objects_by_video` in `config/video2sim.json` binds a recording digest
and object ID to that asset. The MJCF is kept at metric scale while the video
determines horizontal registration and yaw. The closed tread top is 0.100 m
and the closed lid top is 0.570 m above the floor. Swing clearance is evaluated
against the unloaded tread before its hinge moves. Larger shortfalls trigger
additional knee-flexion and swing-duration candidates for motor replay.

### Independent BONES-SEED replay

In motor mode the measured-bin recording requires a second motor evaluation using the frozen
BONES-SEED 100k export. Link the export directory containing `controller.ts`
and `manifest.json` at the configured `boneseed_bundle` location.
The verifier derives new 50 Hz goal windows from the candidate G1 motion.
It executes the same scene with body motor targets from BONES-SEED and the
existing O6 control, and checks pedal load, linkage movement, timed hand
detachment, containment and balance. It records the independent report and
video alongside the primary physics results. When SONIC passes and BONES-SEED
misses the tread, the retry can use the measured second replay to update the
approach. The video, report and mechanism target track identify a failed replay
without exporting it as a qualified reference.

When the measured tread and opening regions cannot share a feasible rigid
translation, the retry fits a bounded translation together with separate
changes to the pressing foot and releasing wrist. The source contact schedule
continues to define the audit window. The solver's geometric feasibility is
only used to propose another dynamic replay.

For foot presses, `reference_press_assist_n` enables bounded forces on the
swing foot and limited pelvis balancing forces during reference synthesis.
The guide lifts the toe, brings it over the tread, and then loads the physical
mechanism. Reports store forces and impulses and distinguish the assisted
diagnostic from independent SONIC and BONES-SEED evaluations. Independent runs
use the motor and contact model without the reference guide.


#### Reading a free-base motor report

In the shared physical rollout, read `balance_diagnostics` alongside
`acceptance_checks`. The legacy `free_base_balance` flag means that no fall
was detected. A low pelvis is expected during a kneel. A height below 52 cm
must also be more than 14 cm below the contemporaneous reference for 100 ms
to flag height loss. Excess pelvis tilt must exceed both 41.41 degrees and
the reference tilt by 15 degrees for 100 ms. A collapse below 22 cm, a tilt
over 70 degrees or active head, torso, waist, hip or pelvis contact with
the floor is flagged immediately. Feet and knees can support the robot.

At each grasp onset the report measures horizontal pelvis error and signed
heading error. Check actual hand contact separately in
`holding_continuity_passed`. For a quiet standing ending, `terminal_stance`
also requires a mean horizontal speed at most 0.12 m/s, excursion at most
6 cm, heading range at most 10 degrees, height error at most 8 cm and
pelvis tilt at most 20 degrees over the final roughly 0.6 seconds. These
are screening heuristics for simulated G1 replay. They do not certify
load sharing or hardware stability. Motor diagnostics do not change a
kinematic reference or its publication status.

### Body refinement and acceptance

Stage 04 keeps the original UMR solve in `surface_output.npz`. The public
body proposal for the next stage is `robot_body.npz`. Inspect
`provenance.json` → `human_prior` for the decision and all attempted steps.
The source is the shaped SMPL-X skeleton in pelvis coordinates. The solver
uses nine unit segment vectors, their time derivatives, and the second
differences of the 29-joint correction over the clip. It leaves root and
O6 channels unchanged. This stage cannot correct a misplaced object.

The solver tries up to five decreasing steps. Exact forward kinematics must
improve mean angular error, limit p90 regression to 0.1 degree and limit
direction-rate RMS regression to 1%. Joint corrections must stay within
limits and 6 degrees. Palm-base and ankle-frame drift must stay within 2 mm
and 1 degree of UMR at every frame. These are engineering tolerances.

With `retarget.motor_probe=true`, actuation and a configured BONES-SEED bundle, stage 04 also compares
independent baseline and candidate motor replays on a plane. The first
complete pair satisfying the same direction and rate checks wins. Otherwise
the stage keeps UMR. A missing configured bundle is an error. Without a
probe the report explicitly says kinematic_only. The probe starts from
reference frame zero at rest, runs physics at 500 Hz and tracks goals at
50 Hz. It includes no task objects and cannot certify contact or stability
under load. Keep the later hand, collision, contact and task checks active.
The SONIC path uses coordination cost to rank comparable motor trials.

### Contact calibration in the standard workflow

Stage 06 reads the top-level `contact_calibration` flag in `config/video2sim.json`.
The shipped configuration enables calibration. Older configurations without
the flag retain their previous behavior. Changing it invalidates stage 06.
The stage saves the incoming finger targets in `source_hand_targets.npz`.
It smooths upper-body angles before contact fitting. A hand with a dedicated
native grasp fit keeps that fit and its release schedule.

The post-fit pass uses detected events with confidence at least 0.7 and
duration at least 0.2 seconds (minimum five samples). It uses the local
contact point to select nearby collision surfaces. Attraction is active
only during the contact interval. Collision corrections taper across a
short surrounding window. The arm and linked O6 motors are optimized
together. Near-level ground support can be stabilized from sole geometry.
Swings, pedal presses and ambiguous ground contacts are excluded from
the ground lock. This pass does not infer missing steps or relocate props.

Inspect `contact_report.json` for per-event trials, the maximum hand change,
and post-calibration contact residuals. The saved reference feeds both
preview and subsequent verification. Near-surface coverage includes gaps
up to 3 mm. It does not certify grasp force, continuous contact or balance.

### Source-aligned interaction review

Use `retargeting.source_reference.fit_interaction` for a cached interaction
proposal. The caller provides the original video, its recorded SHA-256,
a compiled scene, pelvis-local SMPL-X joints, the source rate, the proposal
qpos and its rate. Load qpos and the scene from the same run. Verify any
recovered video separately against its original. The function checks the
provided source digest but the caller is responsible for linking the
observations and scene to that source.

Supply `anchors` as increasing source-frame and proposal-frame pairs from
contact evidence, including the first and last source frames. A monotone
cubic samples all moving bodies on one clock, with quaternion interpolation
for free joints. Without anchors, equivalent durations use elapsed time.
Different durations use open-ended segment-direction alignment. Inspect
the selected endpoint, especially if contacts are occluded.

Optional `placement` takes an object root, a list of effector prefixes,
collision geometry names and active frame sets, and a search radius in metres.
The radial search shifts the robot on its original bearing and retains the
baseline if no candidate improves the objective while preserving every
contact fraction and peak penetration. Supply attached-object address and
weight schedules when items move with the robot. Optional `grips` specify
a side, object root, grip geometry names and an active mask. Arm corrections
keep finger values fixed unless digit adaptation is requested. Inspect the final collision depths separately.
A gap within 3 mm includes penetration and cannot establish force closure.

This explicit review entry point returns qpos, proposal frame indices and
a diagnostic report. It does not publish a validated training dataset.
Kinematic review can proceed without a motor policy. Keep downstream
independent physics and task checks for policy training.

#### Optional calibration of cached G1 references

In `retargeting.source_reference.fit_interaction`, enable `smooth_motion` to
filter upper-body motion before contact repair. Pass `ankle_targets` as a
mapping from left or right to one world-space ankle pose per source frame.
Use `support.swing_path` with observed swing intervals, positions in metres,
and yaw in degrees. Foot orientation is level. For moving support surfaces
supply the changing surface height in the targets. Unreachable poses raise
an error. The caller supplies validated event times and scene placement.

Within each grip, `adapt_digits=True` allows bounded corrections to the O6
motors and applies the linear linkage slopes to dependent joints. The
input must already obey those linkages. A surface distance within 3 mm
counts as near even if separated. Inspect per-frame contacts and penetration
separately. These options are for kinematic review and do not establish
force closure, balance or successful motor tracking.

### Bounded geometric refinement

For a cached proposal set `refine_geometry=True` in `fit_interaction` to run
`reference_fit.refine_reference` after contact calibration. It projects the
independent motor trajectories onto joint and acceleration bounds, applies
linear O6 couplings, and uses MuJoCo contact Jacobians to reduce overlap.
Optional hand surface masks identify when and where to close small gaps.
Keep these masks within the observed contact period. The solve does not
change root pose, object coordinates, frame count or clock. Recheck the
new contact distances and task outcome after fitting. Report any separate
scene or prop calibration before exporting the reference.

### Whole-body support fitting before augmentation

Install the pinned solver with `python -m pip install clarabel==0.11.1` in
the Video2Sim environment. Reference mode with contact calibration enabled
runs `retargeting.stabilize.fit_supported` after arm clearance and before
contact residuals are measured. For cached motion, pass the synchronized
event list as `contact_events` to `source_reference.fit_interaction`, or use
the following call on a calibrated uniform-clock G1/O6 clip.

```python
from Video2Sim.retargeting.stabilize import fit_supported

q, report = fit_supported(model, qpos, time_s, events)
if not report["passed"]:
    raise ValueError("Unresolved interaction support")
```

Each sparse quadratic solve fits pelvis translation and body hinges across
the clip. O6 coordinates, pelvis rotation, and event times remain fixed.
Palm and sole Jacobians penalize deviations from the contact targets.
Near-ground knee and forefoot geometry constrain kneeling. A pushing
motion may use shorter swing windows and a narrower stance. A nearly
depressed, linearly coupled pedal can use its last 0.01 rad of travel.
Additional vertical support requires a physical contact point at the upper
joint limit. The audit also includes estimated push resistance and payload
inertia. It assumes a level floor, downward gravity and a floating pelvis.

The solver uses soft support margins internally. After each iteration,
MuJoCo recomputes the ground wrench, ground support polygon and capture
point preview. A corrected candidate must also satisfy the joint acceleration,
overlap, body direction, palm displacement and pelvis displacement checks.
The original proposal is retained on a failed fit and the failure blocks
verified publication. Inspect `support_fit` in the contact report and repeat
the task-specific contact and physical replay checks on the selected motion.
Passing these screening tests leaves torque limits, grasp forces and closed-loop
execution unverified.
