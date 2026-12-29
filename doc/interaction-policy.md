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

`--refine` takes the best physically evaluated **foundation** checkpoint.
The continuation remains a separate comparison. Refinement freezes the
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

A final [scale comparison](../Policy/interaction/bound_review.py) evaluates
the retained controller against the last raw proposal with its correction
bounds reduced to 25%. The same development rule applies. Ties retain the
incumbent. The selection summary records the decision and checkpoint hashes.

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
