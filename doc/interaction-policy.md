# Reference-conditioned interaction training

This research configuration fine-tunes a reference-conditioned BONES-SEED actor alongside a learned dynamics model. The paired motor-bank experiment in [native-policy.md](native-policy.md) freezes its tracker and learns residuals. Keep their datasets, update counts and intervention tests separate. Both are simulation protocols.

## Inputs

Use the BONES-SEED checkout, native Python environment and trusted 100K checkpoint specified in [native-policy.md](native-policy.md). Set `RUN` to the absolute path of an allocated run and `BANK` to the parent of the two archived data directories. This interface does not convert arbitrary demonstrations. Each directory holds 51 sorted `reference_*.npz` files sampled at 50 Hz plus the articulated `bin.xml`. Both tasks require body poses, joint positions and velocities, bin pose and hinge trajectories. The paper directory adds hand channels, paper state, grasp and press flags, `manifest.json` with hand joint names, `robot.xml` and `paper.xml`. Keep licensed models, recordings and local data outside source control. Load only trusted PyTorch checkpoints.

The pedal actor controls 29 motors. Its ten added inputs are bin translation in the heading frame, relative yaw as cosine and sine, pedal and lid angles, and the relative pedal top. The paper actor adds paper xyz in the same frame, finger state, reference motor targets and phase flags. It controls 29 body and 12 O6 motors. The reference fixes the left hand and supplies the right grasp target. Learned right-hand corrections ramp in after the reference opens. The dynamics predictor sees additional motion features including hinge rates. New decoder input columns start at zero, allowing the existing body policy to initialize the larger input.

## Fixed-budget comparison

Run from the repository root. Each arm uses a fresh output directory. Set `TASK` to `pedal` or `paper`. Set `ARM` to `world`, `ppo2`, `noactor` or `nodyn`. The following Bash example assumes a single visible GPU and a writable run on a data volume.

```bash
source environment/native-policy.sh
: "${BANK:?}" "${RUN:?}" "${TASK:?}" "${ARM:?}"
DATA="$BANK/$TASK"
JOB="$RUN/policy/checkpoints/$TASK"
flags=()
case "$TASK" in
  pedal) count=4096; flags+=(--bin-actor-observation-dim 10) ;;
  paper) count=2048; flags+=(--compact-objects --grasp-safe --policy-delay-updates 0
             --env.episode-length-s 18 --pedal-alignment --adaptive-reward) ;;
  *) exit 2 ;;
esac
rate=0.00005
if [[ "$ARM" != world ]]; then JOB="${JOB}_$ARM"; fi
case "$ARM" in
  world) ;;
  ppo2) flags+=(--algorithm ppo --wm-trainer.compile None --policy-trainer.compile None)
        rate=0.000002 ;;
  noactor) flags+=(--mask-actor) ;;
  nodyn) flags+=(--mask-dynamics) ;;
  *) exit 2 ;;
esac
test ! -e "$JOB/training" || exit 2
mkdir -p "$JOB"
python -u -m Policy.interaction.monitor "$TASK" "$JOB" "$DATA" > "$JOB.watch" 2>&1 &
watch_pid=$!
rc=0
python -u -m "Policy.interaction.$TASK" --log-root "$JOB" --run-name training \
  --data.npz-dir "$DATA" --source-checkpoint checkpoints/policy/e8_boneseed_ckpt_0100000.pt \
  --env.num-envs "$count" --wm-trainer.batch-size 2048 --policy-trainer.batch-size 2048 \
  --policy-trainer.lr "$rate" --schedule.total-iterations 24000 \
  --schedule.checkpoint-interval 1000 --schedule.log-interval 50 "${flags[@]}" \
  > "$JOB.log" 2>&1 || rc=$?
echo "$rc" > "$JOB.exit"
rc=0
wait "$watch_pid" || rc=$?
echo "$rc" > "$JOB.watch-exit"
```

Each tick advances all environments. The budget is 98,304,000 pedal or 49,152,000 paper transitions per arm. The world method fits eight-step windows and optimizes a 32-step imagined rollout. PPO uses simulation rewards, 25-tick rollouts, four passes, 4,096-sample minibatches, fixed policy noise of 0.10 and ratio clipping at 0.20. A mean KL above 0.02 stops actor updates for the remainder of that rollout. Its value function is trained separately. The arms match simulator ticks, actor initialization, task and evaluation clips. Compute, policy updates, optimizer settings and exploration differ. PPO snapshots retain an unused initial dynamics state for loading compatibility.

The actor ablation zeros the current task-object observation. The dynamics ablation zeros the object features in the learned state encoder. Both preserve hand proprioception, the body reference, reward computation and simulator physics. Explicit state integration still carries previous object state. These interventions do not remove indirect information about the scene.

## Evaluation and interpretation

Monitor every 1,000 ticks. The evaluator retains the selected and final checkpoints separately. It retries one failed launch and reports missing panels. Check the training and evaluation motor digests. A legacy run lacking a training digest can use a documented matched configuration as a proxy. Do not relabel that proxy as a contemporaneous measurement.

For pedal, record contact, subsequent opening at 0.65 rad, and tracking termination. The separate one-step diagnostic also requires a single direct step, left ankle travel within 6 cm, at least eight consecutive pedal contact frames and 15 final stable frames. For paper, separate the palm event with prior opening and final balance from physical deposit. A blocked lid uses a soft hinge limit of 0.03 rad. The optional continuous interlock waits for three consecutive readings at or above 0.65 rad before permitting the reference release. It affects six right-hand commands only. Report guarded and raw rollouts separately.

```bash
python -m Policy.interaction.reference_audit "$DATA" "$JOB/reference-audit.json"
python -m Policy.interaction.evaluate_pedal --data "$BANK/pedal" \
  --checkpoint "$RUN/policy/checkpoints/pedal/final.pt" --one-step \
  --output "$RUN/policy/step.json"
python -m Policy.interaction.evaluate_paper --data "$BANK/paper" \
  --checkpoint "$RUN/policy/checkpoints/paper/final.pt" --report-only \
  --blocked --continuous --output "$RUN/policy/blocked-guarded"
python -m Policy.interaction.progress "$RUN/policy"
CUDA_VISIBLE_DEVICES='' python -m unittest discover -s tests -p test_policy_interaction.py
```

The optional continuation uses a separate paper run initialized from a trained checkpoint at 21,000. Use `--resume` in place of the source, add `--response-course --schedule.restart-lr-on-resume`, use actor and dynamics rates of 5e-6 and 2e-5, and evaluate every 500 ticks with `monitor --course`. The feedback emphasizes pressing and balance until both reach 85%, then emphasizes reaching and releasing until 41 aligned stable outcomes. The interlock is only an evaluation condition. Keep this warm start outside the fresh comparisons. All nominal scores measure performance on training references. Neither a shifted reset nor a blocked lid establishes generalization to unseen tasks or hardware safety.
