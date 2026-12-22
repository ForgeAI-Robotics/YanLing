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
   parameter seeds before bounded cross-entropy search. Unverified cases
   cannot form a training bank.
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

## Frozen motor recovery

The chair generator now runs cross-entropy optimization automatically when the
nearest layout seeds fail. It keeps every requested layout fixed. For each
failed pair, sample 12 corrections about the best measured seed, retain four
elites including the incumbent when competitive, and update the mean and
standard deviation. The initial scales are in `Policy/native/calibration.py`.
The search clips deviations to three initial standard deviations and retains
20% of the initial scale per update. It stops searching a layout once both
conditions pass, with a budget of five rounds. If the normal push passes but
withdrawal fails, a second search varies only retreat duration and height.
Every candidate uses forward simulation with a floating G1. Final selection
reruns both conditions and independently integrates the saved 41 motor targets.

Inspect `initial.json`, `cem_*.json`, optional `withdraw_*.json` and `final.json`
in the attempt directory. A failed trial can inform the next search. Only a
complete verified set of 13 normal and 13 obstructed trials can be indexed.
The blocked motion uses the measured response, never a fault flag as input.

### A single nominal interaction

The scalar API also supports a free-object lift and set-down (`carry`) and
the previously calibrated `pedal` and `jug` scenes. Use this inside the owning
run with the scalar environment, a registered BONES-SEED 100K tracker and a
new output directory. The following example takes a reviewed manifest path
in `source` and an unused attempt path in `output`.

```python
import json
from pathlib import Path

from Policy.demonstrations.single import recover_one
from Video2Sim.review import load_reference
from Video2Sim.simulation.boneseed import Boneseed

config = json.loads(Path("config/video2sim.json").read_text())
_, model, arrays, events = load_reference(source)
result = recover_one(
    "carry", model, arrays, events, Boneseed(config["boneseed_bundle"]),
    config["replay"]["actuation"]["o6"], output,
)
print(result["screen"], result.get("motor_path"))
```

Use 2 ms MuJoCo steps, 29 body and 12 O6 torque actuators. The input arrays
contain `time_s` and `qpos`. The optimizer resamples at 50 Hz, uses a static
initial XY placement and adjusts the reference before each trial. It never
moves the object during integration. With `carry`, supply a single free body
after the 58 G1 coordinates. Each annotated hand grasp needs a local contact
point, a start, an opening and an end frame. The lift must exceed the initial
height by at least 5 cm and return near its starting height. The audit checks
loaded contact, sustained lift, placement within 5 cm, detachment, penetration,
support, joint limits, speed and the two-second standing tail. A missing
stance measurement rejects the carry. This adapter does not interpret other
mechanisms or multi-object tasks.

For `pedal` or `jug`, supply the task-specific calibrated MuJoCo model. An
optional `command` is a 50 Hz reference in scene coordinate order. An optional
`shift` gives the nominal object XY translation in metres. The search adds up
to 4.5 cm per axis to that translation. Existing task timings assume the
original recordings. The two scenes require an initially disabled weld from
`right_o6_hand_base_link` to the corresponding free object. Only the named
pair is allowed in its matching mode.

| Task | Weld | Physical assumption |
|---|---|---|
| pedal | `right_o6_pregrasped_paper` | Start with `reference_paper` held. Release after two successive ticks of commanded and measured opening. |
| jug | `o6_jug_no_slip` | Capture `task_water_jug` only after two ticks of opposing contacts and measured closure. Opening releases the measured anchor. |

The jug helper imports Warp. Neither rule supplies external body support.
The carry adapter has no retention weld. A single replay records its search
and audit in `result.json`. Only a passing independent replay produces
`motors.npz`. It includes the measured poses, velocities, motor addresses and
41 targets at 50 Hz. This is a nominal simulation diagnostic. It cannot
publish a paired bank, approve training or qualify hardware.

For fixed-layout augmentation and preflight on a free rigid object, see
[Contact-driven motor recovery](fixed-layout.md).

Use `--results /absolute/output/root` to isolate a pilot. For a cached fit,
supply the exact video used in pose estimation. If Text2Video transcoded a
supplied video, use the original in the run's inputs directory when its hash
matches the source record. A transcoded preview has a different identity.
