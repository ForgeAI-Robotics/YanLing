# Object-conditioned G1 policy

For the three paired motor tasks use [native BONES-SEED training](native-policy.md). The commands below describe the earlier compact pipeline check.

Use the simulation environment in [pipeline setup](pipeline.md#setup). Tested versions are recorded in `environment/video2sim-versions.json`. Run from the repository root. The verified export of [BONES-SEED 100k](https://github.com/CuboiLeo/SuperMimic-Reproduced/releases/tag/e8-boneseed-100k) must be registered under `checkpoints/video-to-sim/boneseed/` as `manifest.json` and `controller.ts`. The loader in `Video2Sim/simulation/boneseed.py` pins both the source weight and export hashes. Use the upstream license terms for the tracker and its motion data. Do not commit weights or local links.

## Run

Append `--train-episodes 8` to a single-route or automatic YanLing request for a short pipeline check. Training starts only after one complete dataset is available. Use the standalone command to select an existing dataset or adjust optimization. Replace the task, timestamp and route below with the published run.

```bash
source environment/pipeline.sh
run="results/<task>/runs/<timestamp>"
MUJOCO_GL=disable python -m Policy "$run/data-augment/<route>/results/result.json" \
  --episodes 8 --updates 64 --warmup 32 --horizon 4 --seed 42 --device cpu
python scripts/check_run_layout.py "$run"
```

The episode count is a budget, not a convergence criterion. Samples are visited in publication order and cycled. Set at least one episode per sample for coverage. The seed controls model initialization, minibatch selection and exploration. The optional CUDA device affects neural network updates. MuJoCo and the frozen tracker run on CPU.

## Training contract

- `dataset.py` verifies the current run, upstream manifests and sample hashes. Older datasets missing `replay.npz` require a new augmentation run. A partial dataset or failed reference cannot enter training.
- `simulation.py` samples at 50 Hz with ten MuJoCo steps. The actor sees 41 motor positions and scaled velocities, projected vertical, scaled base angular velocity and pelvis height (89 entries). Each sorted top-level `object_*` body adds pelvis-relative XYZ in metres and the first two columns of its heading-relative rotation, flattened in row order. Each sorted object hinge or slide adds one signed position (rad or m). The bin plus free item and two hinges therefore yield 109 total state entries. The same layout is required throughout a run. No camera estimator is included.
- The next goal combines commanded motor positions with the remaining state measured in constrained replay. Real transitions for the dynamics fit come from separate free-base simulation. BONES-SEED receives its native body history and goal window. The residual receives current state, next goal and 41 nominal targets. The hand order is left then right, six motors each. Followers remain mechanically coupled. Both the simulator and the imagined updates clip position commands to joint limits.
- `learning.py` fits state increments from executed noisy targets. After the initial dynamics warmup, each update also minimizes discounted robot and object tracking error and a residual penalty through short predicted trajectories. The base stays frozen. Imagination holds the nominal command sequence from the sampled rollout fixed. The local model starts from scratch. This is a compact adaptation of [SuperMimic](https://arxiv.org/abs/2610.28480), without its distributed training infrastructure.
- `policy/<route>/results/result.json` indexes the attempt, dataset digest, observation and motor order, and checkpoint. The attempt contains one `candidate.pt` (residual and dynamics weights plus metadata) and `metrics.jsonl`. A new invocation starts a new attempt. The pretrained tracker is required separately. Status `trained_unverified` indicates optimizer completion only. A full-length run or a low imagined loss does not establish contact success, balance, or transfer to hardware.

## Evaluation boundary

Split sources before augmentation. Measure free-base task success and per-phase failures independently of training losses. Compare the frozen prior, a robot-only residual and the full controller using matched starts. Camera-based state estimation needs calibration, time alignment, occlusion handling and independent validation. VLA and WAM training are future options. Both require synchronized robot-view images, language and executed actions from successful rollouts.

### BONES motor parameters

Use `Video2Sim.simulation.boneseed.boneseed_motors(joint_names)` for both
tracking and learning with BONES-SEED. Pass the actual actuator joint order.
The helper rejects missing or duplicated joints. Apply the model's control
limits after the controller effort limits. The generic G1 profile has different
ankle, waist and wrist settings. O6 control is configured separately.

### Paired motor replay

The default `boneseed` profile retains the previous simulation gains. Select
`Boneseed(bundle, motor_profile="native_pd")` for policies trained with the
compiled BONES-SEED 100K hip pitch and wrist pitch/yaw gains. Record the profile
with the checkpoint and use it for both inference simulation and independent
motor replay. This option keeps effort caps, inertias, foot geometry and O6
controls unchanged. It does not establish hardware compatibility. Test each
task separately before switching profiles.
