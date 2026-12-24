# Contact curriculum

This simulation experiment is isolated from dataset publication and the production controller. Use the [capacity pilot](residual-capacity.md) environment and its completed intermediate directory as CAPACITY. All tasks use a frozen motion encoder. Only a private copy of the final BONES-SEED body layer and the small object-conditioned residual are optimized during PPO. The three tasks have independent weights. No camera estimator or hardware tests are involved.

## Reproduce

Run from the checkout. The first command prints an intermediate directory. Set C to that path for the remaining commands. Use a fresh run for a new dataset. Finish collection before fitting. The temporary MuJoCo binaries can be removed after evaluation. The source XML is used if those files are absent.

```bash
source environment/video2sim.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=disable
python -m experiments.curriculum.data "$CAPACITY"
export TMPDIR="$C"
for mode in lift pull gentle; do
    python -m experiments.curriculum.data "$CAPACITY" --resume "$C" --"$mode"
done
python -m experiments.curriculum.world "$C"
for seed in 17 42 73; do
    for task in pedal jug chair; do
        python -m experiments.curriculum.online "$C" "$task" --workers 5 --seed "$seed"
    done
done
python -m experiments.curriculum.probe "$C"
python -m experiments.curriculum.evaluate "$C"
python -m experiments.curriculum.forecast "$C"
```

The reported run used 24 initial collection workers and parallel task/seed jobs. Pedal and chair dynamics used CPU. Jug dynamics were refitted on A800 device 2 after the extra pulling samples arrived, using the world command with `--gpu-task jug`. This option uses the first device visible through CUDA_VISIBLE_DEVICES. The six-stage exploratory runs under ppo_17 predate the final protocol. Only joint_17, joint_42 and joint_73 are included in the comparison. Their protocol files record the world and starting policy fingerprints. The final policy_11.pt requires the original base and corresponding task specification.

## Data and verification

- Each of nine training approaches supplies 48 local simulation branches per task, with up to 4.5 cm shift per horizontal axis, up to 0.1125 rad yaw, motor noise and randomized launch time. The jug adds 66 branches per approach with different right-arm gravity and load compensation targets. Additional variants share some initial states. The random offsets change the relative robot/object pose. Objects evolve freely after reset. No external force or weld is applied to the jug. Counterfactual motor targets are clipped and integrated through the scene actuators. High-speed pulling examples are for learning dynamics only.
- Each branch spans 30 decisions at 50 Hz. The first three transitions, resets exceeding 15 mm penetration, and four-step windows containing over 12 mm penetration are excluded. Windows overlap. Contacts recorded after reset can reflect a pre-existing grasp or an open lid. The report separately counts starts with lid angle below 0.1 rad followed by right-foot contact and opening, and 15 consecutive samples of opposing digits with jug root height at least 15 cm above reset.
- All 04 approaches are held out of fitting. One source video per task limits inference about generalization. In particular the near, middle and far approaches can share the entire contact suffix.
- The world MLP (384/256/128) predicts increments from robot and object state, the previous state difference and 41 commands. Training combines the pilot's full episodes with filtered contact branches. Each model receives 4,800 AdamW updates at batch size 128. The final third predicts four steps with recorded commands. The previous model used a smaller memoryless network. Attribution to augmentation alone would require an additional architecture control.
- The online experiment starts with the pilot residual at 0.1 gain. Eleven batches each use nine MuJoCo rollouts. Start time moves from just before contact back to the original start. Motor-target interpolation toward the reference falls from 55% to zero. This fixed schedule intentionally tests withdrawal even when contact is poor. The PPO likelihood uses the sampled action before deterministic guidance and clipping. The actor objective adds a frozen one-step world-model tracking cost and a KL penalty. Four optimization passes per batch use 192-sample minibatches. The head and residual learning rates are 8e-7 and 2e-5. This is a short training comparison. No convergence claim is implied.
- Independent evaluation starts at the original frame without command assistance, resets or exploration. Task and stance criteria match the capacity pilot. The separate diagnostic uses stage 8, seed 17, two reset offsets and two guidance levels with the same policy. Its event counts measure contact availability only. Forecast checks compare both models on the same recorded commands from the final closed-loop policies, at one and four steps. These tests cannot establish longer-horizon accuracy.

## Local recovery

Run the two optional follow-ups after the main comparison.

```bash
python -m experiments.curriculum.recovery "$C" pedal
python -m experiments.curriculum.recovery "$C" jug
```

These training probes use seed 17 from joint stage 2, fresh optimizer state and nine training approaches per batch. Require two consecutive batches with at least six local passes before reducing assistance or extending the approach. Stop a stalled phase after six attempts. Preserve the exact tested checkpoint at each pass in recovery_17/gates.json. A local pass requires ten consecutive samples of open lid after foot contact or opposition with a digit touching the jug neck and completion of the sampled segment. It does not check the full release or lift sequence. The three distance bands share a suffix, and the reset has up to four ticks of timing jitter. No local checkpoint replaces an autonomous controller.

## Paired scalar replay checks

Run `python -m experiments.curriculum.paired_eval "$PANEL"` on a complete JSON
array from one candidate, one task and one seed. Use one panel per file. Each
panel contains 24 normal starts. Repeat the first 12 under a physical fault
with the same stance perturbation, observation bias and push. The jug miss
test moves the jug out of reach. Do not pool different seeds or substitute
the best fault results from another checkpoint.

The checker reports normal, fault and paired passes. A panel needs 22 normal
passes, all 12 fault passes and zero quality vetoes. Incomplete simulations
fail, including cases with missing evidence. Physical replay error must be
below 1e-7. The two-second recovery, contact details and motor provenance must
also be verified at the source. The checker consumes simulator evidence and
does not run the robot or authorize deployment. A high-friction retention
constraint on a grasped object must be disclosed separately.

### Joint placement and heading changes at reset

The experimental helper in `experiments/curriculum/reset_geometry.py`
rotates the robot around the interaction pivot by the inverse fixture yaw.
Use XY pivots in metres, yaw in radians and MuJoCo free-joint poses in
scalar-first order. Apply the same transform to carried objects before the
first physics step. World linear velocity rotates with the pose. Local angular
velocity stays unchanged. For a free upright jug, rotate its own orientation
with `yaw_quat` instead. Never move either body during the rollout to enforce
contact. The helper does not train or qualify a policy.

### Adaptive actor rate in the online student experiment

The experimental trainer uses the decisions in `experiments/curriculum/adaptive_rate.py`.
The production Policy CLI is unchanged. Keep one optimizer per task. Every
ten actor updates, run a fixed set of proprioceptive and relative object
observations with the same nominal commands. For each frame, take the largest
absolute change across the 41 residual channels in radians. Pass the 95th
percentile across frames to `next_rate`. Write its result to the existing Adam
parameter group so that the moments survive ordinary rate changes.

Every 100 updates, evaluate the candidate on two complete development panels
with `paired_eval.assess`. Supply both summaries to `verdict` in the same seed
order for the incumbent and candidate. A worse normal or recovery count, more
incomplete trials or more quality vetoes on either panel triggers rollback.
Restore the accepted actor, dynamics, critic and their optimizer states together.
The training scheduler then reduces the ceiling. Keep the development panels
separate from the final independent evaluation.

These helpers only decide rates and compare summaries. The research simulator,
checkpoint manager and physical evaluations run separately.
