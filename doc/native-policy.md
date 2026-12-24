# Paired BONES-SEED training

The native trainer accepts verified paired motor banks for pedal, chair and jug.
The [Video2Policy pilot](video2policy.md) builds a new bank for the calibrated
chair scene. Pedal and jug still require an existing bank. A video, a kinematic
review or a DataAugment manifest on its own cannot supply a recovery branch.

## Setup and commands

Use a clean shell at the YanLing root. The tested native environment uses Python 3.12, Torch 2.14.1+cu126, MuJoCo and MuJoCo Warp 3.16.0, Warp 1.18.0+cu12, NumPy 2.5.5 and SciPy 1.18.1. Set `YANLING_NATIVE_ENV` to its virtual environment and `BONES_SOURCE` to the src directory from [the BONES reproduction](https://github.com/CuboiLeo/SuperMimic-Reproduced/tree/3602aed6a397b3202ac052d688d47300f443a3ea). The activation script has local defaults. Do not prepend the older scalar MuJoCo installation to this process.

Register the [100K checkpoint](https://github.com/CuboiLeo/SuperMimic-Reproduced/releases/tag/e8-boneseed-100k) as `checkpoints/policy/e8_boneseed_ckpt_0100000.pt` and its pinned tracker as `checkpoints/video-to-sim/boneseed/controller.ts`. The loader checks both digests. Use the upstream terms for models and motion data. Keep calibrated scenes, recordings, datasets and weight links private.

Set `BANK` to the task folder containing `staging/index.json`, `XML` to its calibrated scene, and `RUN` to the existing task run. Omit `--run` to infer it from the bank or allocate a standalone run for external data.

```bash
source environment/native-policy.sh
task=pedal
python -m yanling native check "$task" "$BANK"
CUDA_VISIBLE_DEVICES=0 python -m yanling native smoke "$task" "$BANK" \
  --xml "$XML" --run "$RUN" --count 32 --batch 4
CUDA_VISIBLE_DEVICES=0 python -m yanling native train "$task" "$BANK" \
  --xml "$XML" --run "$RUN" --count 2048 --batch 768 --steps 6040
```

The program prints the exact attempt directory. Set `WORK` to that path. Use `--choice latest` for smoke checks. Choose an unused seed for an independent panel. Add `--pair-only` for a diagnostic with no panel score.

```bash
python -m Policy.native.checkpoint "$WORK" "$BANK" "$XML" --choice best --seed 15731
python scripts/check_run_layout.py "$RUN"
```

### Independent evaluation of a trusted research export

Use a receiving attempt with the same task, calibrated XML, motor profile and verified bank. Supply a trusted local TorchScript policy and a same-stem JSON sidecar with task, digest, motor_profile and memsize. Legacy BONES profiles default to boneseed. The 41 motors must follow the receiving actuator order. The policy takes state, previous body action, history, first-frame flag, previous command, previous body target and internal memory. It returns the next command and updated recurrent state. The sidecar does not establish that the policy respects observation restrictions. Audit the policy source separately.

```bash
python -m Policy.native.checkpoint "$WORK" "$BANK" "$XML" --exported "$POLICY_TS" --seed 53171 --pair-only
```

Omit `--pair-only` to run all 36 trials. Reports are indexed by model and sidecar hashes under the receiving attempt. Never use a tuning seed as final acceptance evidence. The receiving simulation varies the robot relative to a fixed fixture. A laboratory panel that moves the fixture can differ under the same seed because sensor errors and impulses are applied along world axes.

### Missed-grasp recovery experiment

For the calibrated jug bank (542 commands, 543 states including the initial pose), add `--jug-recovery` to smoke or train.
The same setting must be used for warm starts. The optional branch uses the
student's stored miss estimate. From tick 300 it blends the 68 body features
over 120 ticks toward a stationary pose fitted from both ends of the recovery
demonstrations. The preview includes the derivative of this blend. Hand intent
and successful lift intent stay unchanged. The transition timing and blend
weights came from a simulation sweep. The directional grasp corrections in
the experimental export remain separate from this option.

## Data and control

1. Calibrate the original and 12 relative layouts with `calibration.layout`, `proposal` and `refine`. The current offsets cover ±1 and ±3 cm along each horizontal axis and ±3 and ±8 degrees. The cross-entropy search only retries failed layouts, with 12 candidates and four elites for up to five rounds. Its joint masks and times are specific to these clips. Reapply the selected targets in a fresh simulator before recording an audit.
2. Each case in the index has a unique offset, integer case ID 0–12, measured changed_motor_frames and ordered normal and recovery_only records. Each record supplies file, motor_path, sha256, motor_sha256 and audit. Paths may be relative to the index. Provide decision and withdrawal_bound for pedal cases. Legacy calibrated banks also support the source report.json. The two files contain encoded physical states and native actions, and the original command, qpos, qvel, addresses, targets and grasp history, respectively. The admission check in bank.py validates the stored replay evidence, motor mapping and at least five task-specific responses over 0.03 rad. It does not rerun the original teacher. Qualification is independent per task.
3. The internal intent is fitted from paired motor demonstrations. Initial relative pose weights the temporal factors. A learned separator reads the observed object response at a configured decision time and blends normal and recovery motion. The student includes this motion prior and timing logic. No external trajectory file or failure flag enters the actor during an episode. The direct observation includes 117 proprioceptive and prior-command values plus the object fields below. The actor also receives its 41 internal nominal targets. Its residual is bounded by 0.07 rad. The BONES base and intent coefficients stay frozen.

| Task | Relative scene input | World state width | Initial actor rate |
|---|---|---:|---:|
| pedal | bin XYZ, heading axis XY, pedal and lid angles, paper XYZ | 138 | 3e-6 |
| chair | chair XYZ, heading axis XY, swivel angle, desk XYZ | 130 | 1e-6 |
| jug | jug XYZ and upright axis XY | 128 | 3.5e-7 |

4. The dynamics in world.py inherit the BONES body model and extend its inputs and outputs for 22 O6 joints and object motion. The control vector has 29 body and 12 active hand motors. The simulator uses ten 2 ms substeps per command. Measured thumb and finger opposition may engage a no-slip jug constraint. Paper starts attached and detaches after two consecutive opening ticks. These assumptions are simulation rules. Object measurements come from noisy simulation poses. Camera estimation requires separate validation.
5. Collect a full horizon with randomized starts, pre-decision resets, causal history, friction, mass, sensor noise and body disturbances. Full starts alone count for course advancement. Body disturbances begin at 5% and use a 2500-update ramp. The three levels cap ramp progress at 20%, 50% and 100%. Simulation prefill and recovery collection do not advance the ramp. Promotion resumes the ramp without a jump. Each joint update fits ten eight-step dynamics batches, then differentiates 32 imagined steps for the actor and fits a critic with GAE targets. The 6040-step budget adds 2400 actor updates after prefill. Motor tracking, task response, joint limits, slew, posture, speed and recovery enter training. Privileged labels stay in simulation, rewards and critic targets.
6. Every ten updates the actor rate responds to the 95th percentile of the per-sample maximum residual change. Each 100 updates and at the end, compare two development panels using seeds 8416 and 9330. Regression on either panel restores the actor, world, critic and optimizer states and reduces the rate ceiling. After rollback the replay sampler excludes previous transitions, including history frames. Course statistics restart at the current difficulty. Collect a full task horizon before resuming optimization. These extra simulation ticks preserve the actor update budget. The built-in scalar evaluator runs on CPU. Allow time for 72 complete trials plus independent motor replay per candidate. An optional executable supplied via `--validator` receives snapshot, seed and output path and writes a JSON object with sha256, seed and rows.

## Evidence and limits

Read `policy/native-<task>/results/result.json` under the run. The manifest indexes the active attempt and hashes. In that attempt, prior.pt contains the fitted student, latest.pt the latest joint update and best.pt the best development snapshot. To warm start a new attempt, pass `--warm-start /absolute/path/to/best.pt` with its original config and prior alongside. This starts a fresh curriculum and optimizers. Development rollback within a run also restores Adam state. Monitor schedule.jsonl and full_course.jsonl. Smoke mode performs one update. Pilot mode performs ten updates and saves latest.pt. Neither mode selects a best candidate.

A held-out panel requires at least 22/24 normal completions and 12/12 recoveries with no incomplete or quality-vetoed trial. It tests locked-lid retention after at least five pedal contact frames, blocked-chair withdrawal and missed-grasp recovery. Each rollout includes two extra seconds and a separate replay of the 41 commands. No score authorizes hardware. A warm start from a different research-only controller architecture needs a separate compatibility check. The native defaults fit the shared paired prior and exclude experimental task-specific correction heads.

## Paired pedal diagnostic

Use a verified pedal bank and its calibrated XML in the native environment.
Each command allocates a separate attempt. Keep evaluation seeds distinct from development seeds.

```bash
python -m Policy.native.study "$BANK" "$XML" --results "$RESULTS"
python -m Policy.native.study "$BANK" "$XML" --results "$RESULTS" --blind-dynamics
python -m Policy.native.study "$BANK" "$XML" --results "$RESULTS" --blind-actor
python -m Policy.native.study "$BANK" "$XML" --results "$RESULTS" --blind-actor --blind-dynamics
```

For each printed attempt directory set WORK and run the following commands.

```bash
python -m Policy.native.study "$BANK" "$XML" --evaluate "$WORK" --choice initial
python -m Policy.native.study "$BANK" "$XML" --evaluate "$WORK" --choice latest
python -m Policy.native.forecast "$WORK" "$BANK"
```

The fixed schedule uses seed 42, 128 environments, batches of 64 and 100 actor updates.
The actor mask fixes the central layout and nominal branch, hiding live object channels
from both the prior and residual. The dynamics mask zeros object features of the learned
delta network. Both retain the state integrator, domain parameters, critic and rewards.
The default panel pairs 16 normal starts with 16 blocked starts. Strict outcomes include
the native quality checks and a 100-sample terminal test. Forecast errors on the motor
bank describe training trajectories. These diagnostics do not authorize hardware use.

### Compare residual optimizers at equal simulator budgets

Use an independently verified motor bank and matching scene for each task. Run both
commands with the same seed, then repeat for each desired seed. Record the first
path printed by each training command as WORK for the corresponding panel.

```bash
python -m Policy.native.study "$BANK" "$XML" --task pedal --seed 42 --algorithm world
python -m Policy.native.study "$BANK" "$XML" --task pedal --seed 42 --algorithm ppo
python -m Policy.native.panel "$WORK" "$BANK" "$XML" --choice initial
python -m Policy.native.panel "$WORK" "$BANK" "$XML" --sensing live delay hold bias
```

The Linux CPU panel pairs 16 nominal trials with 16 faults per sensing mode.
Use trusted checkpoints. For jug, select the jug bank and XML, pass
`--task jug` during training and use live sensing. The pedal stress tests delay
the measured object state by ten ticks, repeat tick 74 for ticks 75 through 124,
or add 3 cm along world X. Proprioception and physics continue normally.

The default world learner prefills its buffer and updates the policy through
32-step predictions. The internal PPO comparator samples Gaussian residuals
before bounding them and trains directly on simulated transitions, including
the initial collection period. Both consume 85,248 transitions on pedal or
101,248 on jug. Compute time and optimizer step counts differ. Report contact
milestones, strict completion and fault recovery separately. A fitted prior
already supplies task-specific commands and response logic.

### Check visibility separately from reconstruction

In the installed perception environment run
`python -m Video2Sim.evaluation.visibility clip.mp4`. The audit samples at 30 Hz,
tracks one person and counts confident in-frame ViTPose detections for both
wrists, both ankles and all twelve limb landmarks. Camera motion estimation
and 3D fitting are independent downstream checks.

For the separate 51-reference fine-tuning study, see [Reference-conditioned interaction training](interaction-policy.md).
