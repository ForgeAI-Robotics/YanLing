# Retargeting and augmentation handover

Run commands from the extracted YanLing directory. The text, local video,
and simulation workflows use English task names. Keep input footage and
licensed assets in authorized storage.

## CPU review

This workflow starts at a scene-bound G1 motion. It requires no GPU, API
key, model checkout or rendering server. The lock was tested with CPython
3.10 on x86-64 Linux. Use a fresh interpreter and an approved package mirror.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r environment/review.lock
export MUJOCO_GL=disable
python scripts/check_runtime.py review
python -m unittest discover -s tests -p 'test_review_delivery.py' -v
python -m yanling review /absolute/path/to/result.json --route search --per-band 4 --seed 42
```

The command prints the absolute path to the new run manifest. To check its
artifacts, use the directory containing that file.

```bash
python scripts/check_run_layout.py /absolute/path/to/run --load-scenes
```

The review accepts two inputs.

- A `yanling.reference-review.v1` export with successful geometric checks,
  a flattened `scene.xml`, local `assets/`, `contacts.json` and `reference.npz`.
- A `yanling.video2sim.v1` export with `reference_ready` and passed kinematic
  quality. The review reads the scene, kinematic reference and original
  contacts from its file index. It does not use an integrated replay as a
  replacement for the command motion.

Use the route that produced the reference. It can be inferred from an
original route directory. A standalone export needs an explicit route.
Use `--results DIRECTORY` to change the result root. Each invocation creates
a new task run and leaves all earlier outputs untouched.

## Output and acceptance

Each run has a README and a machine-readable run.json. The two stages
share the same route and run identifier.

```text
results/<task>/runs/<UTC timestamp>/
  video-to-sim/<route>/intermediate/support.json
  video-to-sim/<route>/results/{result.json,scene.xml,assets/,reference.npz,contacts.json}
  data-augment/<route>/results/result.json
  data-augment/<route>/results/<band>_<index>/{reference.npz,contacts.json}
  verification/layout.json
```

The support solver refines the body within limits while preserving the O6
schedule. If the supplied reference passes support checks, fitting is skipped.
The source provides the scene and task-specific geometric evidence. A refit
does not repeat human pose extraction or prove that a grasp supports weight.
The approach planner varies starting distance, angle and stance. It measures
initial head-camera visibility and screens the whole trajectory. The audit
reopens the arrays, checks file hashes, compares the complete interaction
suffix and its timing, and checks contact shifts including an object already
held at the start. `source_frame=-1` identifies new approach frames.

A complete review has `kinematic_review` status and exit code 0. Incomplete
coverage returns 2. A failed fit records an error in the run. Inspect
`samples` for rejected proposals and `verification/layout.json` for failed
handoffs. Review runs never set training approval or dynamic verification.
The review path emits numerical trajectories. Video rendering is a separate
step in the full reconstruction workflow.

## Full video and training workflow

Use the [GPU installation and models](video-to-sim/models-and-api.md) and
the [pipeline setup](pipeline.md#setup). The CPU lock only covers review.
Video reconstruction requires the licensed body and hand models, robot
assets, the UMR and GVHMR runtimes, ViPE and Dyn-HaMR, and configured scene
analysis. Register controller exports as required by the selected replay.
The runtime check reports missing resources and version differences. Its
success does not imply successful inference.

```bash
source environment/pipeline.sh
python scripts/check_runtime.py video
python -m yanling --route search --input-video /absolute/demo.mp4 \
  --prompt "Push the chair under the desk." --augment-count 12
```

The media importer rejects corrupt packets during transcoding. A shortened
clip must be supplied explicitly as a separate input. Retain the original
recording and record the usable duration when reporting any recovered take.

The full workflow gates augmentation on `reference_ready`. Only the verified
builder can publish `dataset_ready`. Read the recorded replay mode and
dynamic verification flag before interpreting physical results. Reference
tracking with prescribed support does not establish autonomous control.
Do not edit manifest statuses to bypass a failed gate.

## Code ownership

| Module | Responsibility |
|---|---|
| `yanling/` | Route selection, stage ordering, review dispatch and run state |
| `Video2Sim/perception/` and `scene/` | Body and hand observations, scene and contact reconstruction |
| `Video2Sim/retargeting/` | Motion fitting, contact calibration, support correction and motion quality |
| `Video2Sim/review.py` | Import, verify and republish portable reference scenes |
| `DataAugment/approach.py` | Shared approach fitting, continuity checks and retry timing |
| `DataAugment/review.py` and `verification.py` | Review output and independent file checks |
| `DataAugment/pipeline.py` | Physical replay and verified dataset publication |
