# YanLing in Motion

From the YanLing root, activate the Video2Sim environment. Install ModernGL with EGL support and FFmpeg with libx264. Use the registered G1/O6 robot and SMPL neutral model in checkpoints/video-to-sim. Register [BEHAVE](https://virtualhumans.mpi-inf.mpg.de/behave/) under checkpoints/behave with Date01_Sub01_* folders from the 30 fps parameter archive (smpl_fit_all.npz and object_fit_all.npz) and the corresponding objects/<category>/*_f*.ply scans. Use the [research license](https://virtualhumans.mpi-inf.mpg.de/behave/license.html).

```bash
source environment/video2sim.sh
export MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m Video2Sim.showcase --devices 0 1 2 3
```

A single GPU works with --devices 0. The module writes to results/yanling-in-motion/runs/<timestamp>/video-to-sim/behave/results. The MP4 is silent. Each motion contains MuJoCo qpos with a free root (wxyz), object_xyz in meters, object_rot matrices, two hand proximity weights, palm_error vectors in meters and fps. Object coordinates use the mean-centered scan scaled by 0.785.

Motion uses shaped skeleton forward kinematics, floor alignment, proximity targets and bounded damped least squares with temporal smoothing. Geometry bakes MuJoCo transforms for EGL rendering. Stage reuses 14 takes with time offsets and rotations. The last shot reveals 118 prearranged stations with cyan floor lights. The first three shots each use 157 stations. Actors do not walk into a formation.

The result report measures palm target residuals on the four foreground clips where proximity weight exceeds 0.65. The contact score is a geometric estimate. Foot slip, interpenetration, finger closure and dynamics are not certified. No policy training or motor simulation runs here.

## Calibrated edition

With W set to the existing BEHAVE intermediate directory and O set to its sibling results directory, run the following in the same environment with DejaVu Sans Bold installed. The 32 original trajectories and baked robot levels are upstream inputs.

```bash
set -e
mkdir -p "$W/physics" "$O/calibrated"
cp "$W"/robot[012].npz "$W/physics/"
export W="$W/physics" CALIBRATED=1
python -m Video2Sim.showcase.physical
python -m Video2Sim.showcase.audit
for i in 0 1 2 3; do python -m Video2Sim.showcase.render "$i"; done
cp "$W/../shots.txt" "$W/"
ffmpeg -y -f concat -i "$W/shots.txt" -c copy -movflags +faststart "$O/YanLing_calibrated.mp4"
python -m Video2Sim.showcase.closeup
```

The calibrated edition restricts eight takes to bimanual transport in a planted stance. It maps BEHAVE relative object reach, lift and heading to a bounded workspace. It replaces scans with lightweight compound box proxies and fits O6 wrist poses about their upper edges. Each sample starts in grasp. A floating G1 runs 41 bounded torque channels at 500 Hz. Gravity and friction act on a free payload. There is no weld, external root assistance, learned controller or CHORD policy. The motor replay includes one second of settling before visible frames. Repeated instances are independently arranged copies of validated trajectories. They do not share one physics solver.

The calibrated directory stores initial qpos, applied torques, reference, actual sampled qpos and per-step metrics. Metrics columns are pelvis height, minimum contact distance, payload position residual, left and right touch, pelvis tilt and minimum payload contact distance (SI units). The audit repeats the torque history, checks both hands exceed 0.1 N after settling and tests G1 visual mesh vertices against all payload boxes at each visible frame. This test cannot exclude every triangle intersection. The 475 finale positions and the floor lights use the same raster of YanLing.

## Mixed interaction edition

Use the W and O directories from the first edition, with S pointing to the research SuperMimic directory containing the 20261216 motor recordings and their frozen scene XML files. Only run YanLing code. The research folder supplies data and model assets. Use a fresh ensemble folder when changing inputs.

```bash
set -e
mkdir -p "$W/ensemble/fast/calibrated"
cp "$W/physics"/robot[012].npz "$W/ensemble/"
ln -sfn "$O/motions" "$W/ensemble/fast/motions"
export W="$W/ensemble" CALIBRATED=1 ENSEMBLE=1 CARRY_RATE=1.46
O="$W/fast" python -m Video2Sim.showcase.physical
O="$W/fast" python -m Video2Sim.showcase.audit
python -m Video2Sim.showcase.library
for i in {0..6}; do python -m Video2Sim.showcase.render "$i" --width 2880; done
printf "file 'shot%s.mp4'\n" {0..6} > "$W/cuts.txt"
ffmpeg -y -f concat -i "$W/cuts.txt" -c copy -movflags +faststart "$O/YanLing_interactions.mp4"
```

The eight carries use accelerated targets before motor simulation, then the standard YanLing grasp manifold and load support solver at 5 Hz. The three task families use recorded 50 Hz trajectories, sampled at their original speed for a 30 fps film. The library recomputes contacts from saved poses. The jug and paper records used assisted grasp. They are not independent no-assistance grip tests. For these recordings the showcase filters robot-object overlap at 9 mm for chair, 5 mm for pedal and 3 mm for jug. These tolerances belong to this presentation only. The source trials, sampled residuals and shot casts are in trials.json, support.json and cast*.json. The repeated stations do not interact with each other.

## Reviewed reference edition

Start with the original intermediate directory W, output directory O and existing ensemble library above. Set REFERENCE_DIR to the reviewed contact_calibration_20261214 directory containing the three MP4, XML and *_fitted.npz triplets. This edition reads 30 Hz poses directly. Forward kinematics preserves the recorded joint and prop motion. Only the camera and each station's global transform change. The grip view tracks the jug neck. These shots provide visual review and carry no new claims of dynamic validation.

```bash
set -e
export W="$W/archive" CALIBRATED=1 ENSEMBLE=1
python -m Video2Sim.showcase.archive
for i in {0..6}; do python -m Video2Sim.showcase.render "$i" --width 3200; done
printf "file 'shot%s.mp4'\n" {0..6} > "$W/cuts.txt"
ffmpeg -y -f concat -i "$W/cuts.txt" -c copy -movflags +faststart "$O/YanLing_retarget.mp4"
python -m Video2Sim.showcase.render 7 --grip --width 2560
mv "$W/grip.mp4" "$O/O6_jug_original.mp4"
printf "file '$REFERENCE_DIR/%s.mp4'\n" throw_rubbish push_chair carry_bucket > "$W/originals.txt"
ffmpeg -y -f concat -safe 0 -i "$W/originals.txt" -c copy -movflags +faststart "$O/Original_retargets.mp4"
```

## Diverse interaction reel

Use the original intermediate W and output O after the archive edition. Set D to the licensed InterAct root containing imhd, neuraldome and omomo canonical sequences and objects. Only ground-truth motion arrays and meshes are read. The packaged ChoreoGrip inference weights are unused.

```bash
set -e
export W="$W/variety" ENSEMBLE=1 CALIBRATED=1
python -m Video2Sim.showcase.variety
python -m Video2Sim.showcase.interact
for k in 23 0 3 24 8 28 2 25 1 27 4 29 26 9 6; do
  python -m Video2Sim.showcase.render "$k" --width 2880
done
printf "file 'shot%s.mp4'\n" 23 0 3 24 8 28 2 25 1 27 4 29 26 9 6 > "$W/cuts.txt"
printf "file 'shot%s.mp4'\n" 23 24 28 25 27 29 26 > "$W/gtcuts.txt"
ffmpeg -y -f concat -i "$W/cuts.txt" -c copy -movflags +faststart "$O/YanLing_HOI.mp4"
ffmpeg -y -f concat -i "$W/gtcuts.txt" -c copy -movflags +faststart "$O/InterAct_GT_G1.mp4"
```

The edit targets a fixed list of takes from the sorted local dataset snapshot. InterAct records in interact.json retain the original input paths. The second reel isolates InterAct foreground shots with a mixed background. Body axes and finger flexion come from 52 joint positions. Tennis, dumbbell and pan clips use an additional grip-axis target, a closed O6 posture and a smoothed positional correction to the handle. For hand interactions the selector requires inferred proximity in at least 65 percent of frames and a 95th percentile active palm residual of at most 4 cm. Sitting uses pelvic descent. These kinematic diagnostics do not establish collision-free execution, load support or motor tracking.

## Contact-reviewed edit

Start from the diverse reel's W and O, with the original HOI_sources.json shot receipt and W/order containing the shot numbers in edit order. Keep the archived and ensemble pose arrays. Open3D is required. The contact solver samples the O6 display mesh, fits a coupled arm and hand correction against the object in its local frame and smooths corrections in time. The source object transforms stay fixed. A hand-specific schedule preserves paper release and the chair uses palm support at the top rail. The review thresholds apply only to this edit. Smallest ankle displacement is a screening heuristic without measured foot force. Open scans can give unreliable penetration estimates.

```bash
set -e
export C="$(dirname "$W")/contact"
mkdir -p "$C"
printf '%s\n' '23 0 3 24 8 28 2 25 1 27 4 29 26 9 6' > "$W/order"
python -m Video2Sim.showcase.contact 0 1 3 5 6 7 9 10
python -m Video2Sim.showcase.edit
for k in 23 0 24 28 2 25 27 4 6; do
  W="$C" ENSEMBLE=1 CALIBRATED=1 python -m Video2Sim.showcase.render "$k" --width 3200
done
ffmpeg -loglevel error -y -f concat -i "$C/cuts.txt" -c copy -movflags +faststart "$O/YanLing_selected.mp4"
```

## Pickup from rest with dynamic fingers

This is the current Isaac edit. Use a reviewed gallery workspace from the earlier sections for the G1 render meshes and the YanLing wordmark. The new action clips are computed from source annotations. All visible stations start with unloaded hands. The last camera shot uses a wider view of the monitor trial.

### Inputs and processing

1. Set `D` to the processed InterAct root containing OMOMO, `SD` to the original InterAct root containing `omomo_correct_v2`, and `T` to `intermediate/pickup` in the same run. Use the local authorized archives under the applicable InterAct and OMOMO terms. The sequence IDs are sub11_monitor_047, sub14_suitcase_007 and sub8_smallbox_026. Use `Y` from the standing edit for the common visual assets, `O` for results and `J` for the RTX frame workspace.
2. Register the existing neutral UMR correspondence at `checkpoints/video-to-sim/retarget/g1_o6/slots.npz` with `template.npz` containing the matching gender and betas. This run used the prior wholebody_hybrid_20261114 unitree_g1_o6 map with SHA256 `0f77f747ef770454f706d56f1e6e7b25bbddf7ab2958daad806363810698aa91`. The robot joint axes, limits, link frames and mesh vertices were checked against the YanLing model. Frozen mode rejects an incompatible map. No fitting network is trained.
3. The pickup adapter selects windows with free hands, bilateral contact, lift, return to the original support height and release. Corrected v2 supplies the finger rotations missing from the plain OMOMO poses. The adapter checks the object time series against the contact archive. It bypasses RGB estimation and feeds the same body.retarget and fingers.fit functions used by Video2Sim stages 04 and 05. The body uses the fixed neutral correspondence shape. Finger landmarks are decoded from the corrected source with the subject shape.
4. The pickup-specific solver fixes the desired stance, limits the workspace, uses UMR arms as posture priors and solves the wrists at each side of the item. It uses the individual fitted O6 finger differences plus a common calibrated flexion and timed arm preload. The resulting reach, lift, return and release use recorded phase and height evidence. Distances, support heights and payload masses are adapted to G1. The resulting controller is a two-foot PD tracking experiment with 41 motor commands, a free base and a free item. There is no object weld, force on the root or scripted object motion in the dynamics loop.
5. The independent 500 Hz simulation audit runs the saved torque sequence from the reset state. It checks initial clearance, actual MCP excursion, per-side finger load before liftoff, return of support load before unloading, release, final displacement, torso tilt and sampled mesh penetration. The table-contact interval and a separate high-lift interval over 35 mm are reported separately. The minimum closure metric takes the smaller of the two hands' mean index-to-little MCP changes from approach to the median elevated pose. These checks apply to the chosen lightweight simulation assets. They do not certify real hardware.

### Reproduction

```bash
source environment/video2sim.sh
export MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export T="$(dirname "$Y")/pickup"
python -m Video2Sim.showcase.pickup_sources
for name in monitor luggage parcel; do
    python -m Video2Sim.showcase.pickup_retarget "$name"
done
python -m Video2Sim.showcase.pickup_audit
python -m Video2Sim.showcase.pickup_edit export
python -m Video2Sim.showcase.pickup_archive
```

Copy `$T/isaac/*` and the Isaac worker files into the RTX workspace as described under the archived gallery. Run the worker and queue shots 1, 3, 5 and 6 with `tag` set to `final` and `subframes` set to 4. Use a dedicated workspace to prevent a stale frame from passing the final count check.

```bash
for k in 1 3 5 6; do
    printf '{"shot":%d,"tag":"final","subframes":4}\n' "$k" > "worker$gpu/$k.tmp"
    mv "worker$gpu/$k.tmp" "worker$gpu/$k.job"
done
```

After all jobs have finished, stop the worker and run `python -m Video2Sim.showcase.pickup_edit publish` from YanLing with `J` pointing to the shared frame root. Each cast window is checked against the approved motion. Foreground bodies, supports and props use the same USD rigid-transform update path. Isaac Sim renders independent trial replays placed in one gallery. No cross-station dynamics are simulated. Shots use hard cuts to avoid blended robot poses. Use `verify.py` inside the extracted ZIP to repeat the physical replay on CPU.

## Archived InterAct standing carries in Isaac Sim

This seven-shot edit adds a monitor, a suitcase and a keyboard. Both foreground and crowd use the same G1/O6 colour scheme. Only the audited carry categories and the retained pedal, jug and desk-chair trials may enter the cast. This edit needs the verified robot meshes and the approved carry tracks from the prior gallery. It does not load any refrigerator motion or trial.

Set `D` to the local processed InterAct root, containing `omomo` and `neuraldome`. Use the original datasets under their respective terms. Set `W` to the verified gallery workspace, `O` to the run's results folder and `J` to an empty RTX staging folder. Keep the original workspace available for the retained takes. Run from the YanLing root.

```bash
source environment/video2sim.sh
export MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export Y="$(dirname "$W")/standing"
python -m Video2Sim.showcase.standing
python -m Video2Sim.showcase.standing_edit export
python -m Video2Sim.showcase.standing_edit archive
```

The optional `--scan` ranks alternative intervals. For reproducibility the three chosen 30 Hz sequences and offsets are pinned in `standing.py`. The source fit uses 52 joint locations, fingertip contact labels and rigid object poses. Calibration preserves the timing of lift and turn while adapting reach, the two side contacts and trunk motion to a planted G1. These windows start with the object between the hands. They cover transport, with no approach, walking or grasp acquisition. Object mass and shape are lightweight approximations. The suitcase is supported at both sides.

MuJoCo runs a floating base and a free payload with 41 joint actuators at 500 Hz. The audit replays the saved commands from reset. After one second of settling, each hand must apply over 0.1 N of normal force on at least 99.5 percent of samples simultaneously. The audit also checks command replay, robot tilt, object tracking, wrist acceleration and sampled visual mesh vertices against the payload collision boxes. The mesh check does not bound all triangle intersections. The resulting ZIP includes standalone MJCFs and a CPU verifier. Extract it and run `python verify.py` with NumPy and MuJoCo 3.3.7.

Stage `$Y/isaac/*` and the three Isaac scripts listed below into `$J`. Use the RTX worker commands in the next section with **shots 0 through 6 only** and four subframes per output frame. When all jobs finish, stop the workers and run the following from YanLing with the shared frame root in `J`.

```bash
python -m Video2Sim.showcase.standing_edit edit
```

The edit verifies transforms on each featured standing take and decodes the two outputs. `YanLing_InterAct_Isaac.mp4` is the complete film. `InterAct_standing_Isaac.mp4` contains only the new carries. `result.json` records the source intervals and per-take checks. The other tasks reuse prior recordings. Isaac renders rigid transforms. The crowd is a composition of independent simulations. No new policy is trained.

## Archived Isaac Sim gallery

This edit uses the same white G1 shell, dark joints, a lined visor and silver O6 hands throughout. The most detailed mesh is shared by all foreground robots. The archive includes a left wrist camera body that shifts the right arm indices by one. Background robots use simplified meshes. The closing shot raises the camera above 475 robots, with the purple YanLing lettering on the floor.

The refrigerator sequence has two adjacent stations. The first replays a door manipulation trial from sample 320 at 50 Hz, selecting every other state. The second starts at output frame 300 and replays all 585 dual-can samples at 25 Hz, starting from a pre-opened door. The camera tracks between the two. The 30 fps edit shows this section at 1.2× speed. Each station uses a constant translation for the entire scene. The can USD uses its recorded body-to-model transform. The render does not attach objects to hands, run a policy or claim continuous end-to-end execution. Physics is disabled on the referenced USD assets to prevent double integration. The source state checks use MuJoCo forward kinematics and collision detection.

### Export and verify

Use the same W (verified working directory), C (contact directory) and O (results directory) as the previous edit. Set A to the standing door trial root, R to the dual-can evaluation root. Both source pose files and trial evidence are recorded in result.json. Keep source data and USD assets on authorized internal volumes. The exporter needs the video2sim environment with mapbox-earcut, OpenCV, trimesh, MuJoCo and scipy. FFmpeg with libx264 is required for delivery.

```bash
source environment/video2sim.sh
export ENSEMBLE=1 CALIBRATED=1
mkdir -p "$W"
python -m Video2Sim.showcase.isaac_export
python -m Video2Sim.showcase.isaac_audit
```

### Render on the RTX host

Stage the exported npy, npz and json files from `$W/isaac` together with `Video2Sim/showcase/isaac_{worker.py,worker.sh,scene.py}` in a fresh job directory J. Set RENDER_ASSETS to the render package with both `old/assets/fq/haier_bcd402/refrigerator.usda` and `assets/assets/fq/tabletop/isaac/coke.usd`. Use an RTX host with the Isaac Sim 4.5.0 container, Docker and NVIDIA CDI. The worker runs with the caller's UID, a read-only asset mount and no network. The launcher uses the NVIDIA license acceptance settings for an authorized installation.

```bash
cd "$J"
gpu=0
export RENDER_ASSETS
mkdir -p "worker$gpu"
bash isaac_worker.sh "$gpu" > "worker$gpu.log" 2>&1 &
for k in {0..7}; do
  printf '{"shot":%d,"subframes":4}\n' "$k" > "worker$gpu/$k.tmp"
  mv "worker$gpu/$k.tmp" "worker$gpu/$k.job"
done
```

Use one queue per GPU for parallel shots. A job can specify `frames`, `width` and `tag` for previews. Verify all jobs end in .done and inspect the worker log for .failed jobs. Stop an idle worker by creating its queue's stop file. On the editing host, set J to the mounted output directory containing full0 through full7. Run the following commands from the project root.

```bash
python -m Video2Sim.showcase.isaac_edit --fridge
python -m Video2Sim.showcase.isaac_edit
```

The edit checks frame availability and decodes both H.264 videos before publishing them. Eight frames overlap between neighboring shots. Fridge_Isaac.mp4 contains the uninterrupted camera move. YanLing_Isaac.mp4 contains the complete edit. Group shots contain kinematic references and do not imply full motor validation of the crowd.
