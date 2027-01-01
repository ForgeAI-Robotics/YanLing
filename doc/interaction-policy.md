# Interaction learning and evaluation

[Prepare a scene and run the trainer](policy.md) using the
[native environment](native-policy.md). The implementation builds on
SuperMimic and the world-model training described in the
[YanLing report](https://arxiv.org/abs/2612.41243). The separate contact
refinement and repeated selection procedure are engineering extensions.

## Joint learning

BONES-SEED initializes the actor. Proprioceptive history and reference
motion are augmented with object state, hand state, hand targets and task
phase. The actor controls 29 body motors directly and produces bounded
corrections to 12 hand targets. Simulated transitions update the world
model throughout training. The actor and critic use 32-step imagined
rollouts. Physical evaluation measures task completion and terminal stance.

| Stage | End tick | Evaluation interval | Actor learning rate | World-model learning rate |
|---|---:|---:|---:|---:|
| Foundation | 21,000 | 1,000 | 5e-5 | 2e-4 |
| Continuation | 24,000 | 500 | 5e-6 | 2e-5 |

Continuation starts from the verified final foundation checkpoint and
restarts the learning-rate schedule. The [worker](../Policy/interaction/worker.py)
configures 2,048 environments, batches of 2,048, a 40-tick warmup and
0.4 updates per environment step. Each world-model update uses ten batches
of eight-step windows. The policy update ratio is one per world-model
update. The critic uses five epochs and four minibatches with a discount of 0.99.

The [reward implementation](../Policy/interaction/interaction_reward.py)
combines motion and interaction signals. [Curriculum feedback](../Policy/interaction/reward_curriculum.py)
uses physical evaluation to adjust the emphasis on interaction phases.
The scene adapters define contact geometry, reset conditions and task
events. A high training return alone cannot select a successful controller.

## Contact refinement

`--refine` uses the [same selection rule](../Policy/interaction/course_review.py)
as joint training. It verifies both stages and compares their best
development scores. A tie keeps the foundation checkpoint. Final replay
scores do not enter this decision. A conflicting course summary or an
incomplete continuation stops refinement. For older runs with neither a
continuation nor a course summary, the reviewed foundation checkpoint
remains eligible.

Refinement freezes the
selected actor and trains a bounded correction using relative wrist and
object motion, contact groups, normal forces and relative velocity.
The contact estimator learns from simulation replay and supplies contact
features for imagined motion. The critic and dynamics continue learning.

The [refinement loop](../Policy/interaction/refine.py) runs 600 ticks,
with development checks at 0, 200, 400 and 600. Each check repeats the
same cases three times. The [selection rule](../Policy/interaction/repeated_course.py)
requires at least two additional completions and at least a 3% gain over
all trials, with improvements in at least two sorted repeat counts. The
numbers of consistently and majority-successful cases must also hold up.
Two consecutive large regressions trigger rollback while retaining the
contact estimator.

A [scale comparison](../Policy/interaction/bound_review.py) evaluates
the retained controller against the last raw proposal with its correction
bounds reduced to 25%. The same development rule applies. Ties retain the
incumbent. The selection summary records the decision and checkpoint hashes.

## Physical calibration

[Run calibration](policy.md#calibrate-and-confirm) after refinement. The
[search](../Policy/interaction/phase_search.py) freezes the networks and
uses the cross-entropy method to fit a small feedback controller. Every
candidate in a batch sees the same initial states. Full task completion
determines its score. Ties favor smaller corrections.

The [scheduler](../Policy/interaction/physical_course.py) retains the
initial controller when at least 95% of development attempts succeed
and at least 80% of cases succeed on all three repeats. Near this level
it first tries wrist feedback. Otherwise it fits grip offsets, contact
load feedback and hand timing, then combines these with
[palm alignment](../Policy/interaction/wrist_servo.py). A damped inverse
Jacobian maps palm errors to bounded arm commands. The simulator moves
an initially held payload with the hand at reset and then evolves it
under the scene physics.

Balanced search gives 70% weight to overall completion and 30% to the
weakest reset group. Additional stages can test measurement bias and
load-dependent finger closure. For these stages a paired check compares
the proposal with its parent on three fresh batches of 42 cases. Each
case averages 16 simulator replicas per controller. Promotion requires a
mean gain of at least three percentage points, improvement in at least two
batches and no group loss over two points. The development rule still
applies, with ties allowed against the retained parent when completion,
majority and consistent counts all hold.

## Frozen review

`--review JOB` compares frozen controllers and writes trial records and
`repeat-report.json` summaries. The review does not update the controller.
For jug, bag and panel scenes, the [51-case protocol](../Policy/interaction/conditions.py)
covers nominal execution, layout and start variations, and interventions
such as bias and pushes. Development layouts are separate. For disposal,
the 51 clips are reused across development and review, with additional
interventions reported separately. Those repeats measure consistency on
the supplied references.

Inspect each trial's goal, vetoes and terminal state. Keep the full trial
denominator and distinguish repeated successes from distinct successful
cases. A motor replay, a trained free-base rollout and a hardware test
answer different questions.

## Simulation results

These measurements used the earlier foundation-only selection rule,
calibrated scenes and a separate model per task.
Each selected model was reloaded and evaluated three times on 51 cases.
The last column counts cases completed on all three attempts.

| Task | Calibration runs combined | Selected seed | Confirmation | Success rate | All three |
|---|---:|---:|---:|---:|---:|
| Carry a water bucket | 346/459 | 0 | 123/153 | 80.4% | 35/51 |
| Step on the pedal and deposit paper | 380/459 | 2 | 135/153 | 88.2% | 41/51 |
| Bend and lift a bag | 153/153 | 0 | 153/153 | 100.0% | 51/51 |
| Press an elevator button | 454/459 | 0 | 152/153 | 99.3% | 50/51 |

The combined column uses the latest completed run per calibration seed.
Seeds 0, 1 and 2 shared the same refined network for a given task. Bag
lifting met the initial stopping rule and retained one controller. The
foundation checkpoints used here came from ticks 3,000 for the bucket
and button, and 12,000 for disposal and the bag. The schedule above
describes the full training budget.

These measurements track consistency on our internal simulation
benchmark, which was reused during iteration. For disposal,
the selected controller also completed 33/51 paired hand and paper
resets, 0/51 independent perturbations and 0/51 locked-mechanism controls.
The table counts standard replays separately from those interventions.
Scene exports and trained weights remain local.
