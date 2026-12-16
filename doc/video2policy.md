# Video2Policy pilot

Run from the YanLing root. The pilot tests one chair video and its paired
interactions. It consumes a calibrated G1/O6 scene with a free chair, a fixed
desk and the 41-actuator order used by BONES-SEED. The profile in
`config/chair-calibration.json` contains reach, withdrawal, scene translation
and per-layout calibration parameters fitted to the 325-frame chair example.
It contains no saved actions or policy weights. New clips may need a new
calibration profile and scene adapter. The native trainer also accepts existing
pedal and jug banks. Those tasks have no automatic end-to-end profile here.

## Run

Use the [simulation environment](video-to-sim/models-and-api.md) with CPU
MuJoCo, Torch, FFprobe and the [native CUDA runtime](native-policy.md).
Register the tracker and pretrained model before starting. Set
`YANLING_NATIVE_ENV` and `BONES_SOURCE` to use independent installations.
The CLI starts training in a separate interpreter to isolate MuJoCo versions.
The following example uses a private reconstruction cache.

```bash
export MUJOCO_GL=disable OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source environment/video2sim.sh
python -m yanling video2policy "$VIDEO" --reference "$REFERENCE" --workers 4 --gpu 0
```

The input video must match the pose-extraction SHA-256 recorded in the
reconstruction, or the original SHA-256 for footage without repairs. The CLI
decodes presentation timestamps, checks source-frame coverage, verifies assets
and reruns support fitting. This path reuses the scene and retargeted motion.
It skips body and finger inference. Omitting `--reference` requests fresh
Video2Sim inference with the search adapter and requires its full dependencies.
The pilot has only been validated with the matching reconstruction cache.

## Generation and gates

1. Validate the approach review against the source when using the cache. The
   near, medium and far approach variants stay separate from the motor bank.
   For the native student, sample the interaction at 50 Hz and create the
   original scene plus twelve local translations and heading changes.
2. Run a frozen BONES-SEED tracker with O6 position control. Keep the inner
   target limiter and torque-reserve limiter histories separate. Both intents
   share the pre-decision preview. Measured chair travel selects the retreat
   at tick 145 if travel is below 12 mm. Only the simulator and evaluator
   know which trial has elevated resistance.
3. Replay all 41 recorded targets from the same initial conditions without
   the tracker. Check contact, movement, release, stability, speed, joint
   range and the two-second tail. Require state error below 1e-7. Reject a
   missing motor reaction. A rejected pair can try up to three other nearby
   parameter seeds. Unverified cases cannot form a training bank.
4. Store motor and state arrays under `policy/motor-chair/intermediate`.
   Read `policy/motor-chair/results/result.json` for the active attempt.
   Each of the 13 layouts contributes a normal and a recovery-only episode.
   Canonicalize the desk frame and verify hashes and motor order before use.
5. Run 32 simulation environments with batch size four, ten policy updates
   and ten dynamics batches per update. Run a normal and an obstructed
   scalar evaluation with a fresh seed and motor replay. A completed pilot
   can contain a failed task. This diagnostic does not establish generalization.

Read `video2policy.json` in the printed run directory for the checkpoint and
evaluation paths. The two pass flags are ordered normal, then blocked.
The native checkpoint also needs its matching prior and configuration.
The pilot never approves hardware deployment. To generate only the bank
from a published run, use the exact same video and its run-local reference.

```bash
python -m Policy.demonstrations "$RUN/video-to-sim/search/results/result.json" --video "$VIDEO"
python scripts/check_run_layout.py "$RUN" --load-scenes
python -m unittest discover -s tests -p 'test_video2policy.py' -v
```
