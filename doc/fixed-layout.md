# Contact-driven motor recovery for fixed layouts

Use this research API for a G1/O6 clip with one free rigid object, hand
contacts and a stationary support. It covers two-handed backrest pushes,
right-handed turns and two-handed pickups. The original
[paired chair pilot](video2policy.md) remains available for policy training.
The output of this API is a set of simulation demonstrations. There is no
policy training or hardware authorization.

## Prepare a source

1. Use the [Video2Sim](video-to-sim/README.md) reconstruction and contact
   stages. Store contact points in the object's local frame. The event clock
   and the command clock must agree. Record reviewed anchors, human edits,
   scene scale, collision proxies, contact parameters and camera assumptions.
2. Assemble a 50 Hz reference and a separate tracking command with the same
   initial state and object intent. For a standing interaction,
   `Video2Sim.retargeting.interaction_prior` provides an optional coupled
   standing prior, an arm reach fit and a proposal based on measured robot
   states. The latter needs a prior physical rollout. Recheck each new
   proposal with the shared constrained physical replay (L2). Passing a
   previous proposal does not certify a modified reference.
3. Run the source motor preflight before generating a bank. Use the frozen
   [BONES-SEED export](policy.md) and the registered O6 position controller.
   A contact event needs an effector, a body ID in the compiled model, a
   local 3D point in metres and half-open frame bounds. Grasp events also
   need an opening frame. Keep the reference and L2 report together. The
   caller is responsible for checking that they originate from the same run.

The model must have 65 position coordinates (58 robot, 7 object), 41 motors
and a 2 ms time step. The first 29 targets follow `JOINT_NAMES`, followed by
the 12 independent O6 joints. Joint couplings remain active. No weld,
external wrench, root constraint or object pose write is used in motor replay.
The chair adapter expects the named backrest, chair root, desk and desk top
used by the task metrics. Supply a world-fixed support body or explicitly
pass `support=None` for a support-free scene.

## Run the Python API

Activate `environment/pipeline.sh` from the repository root. This example
uses an already loaded model, its aligned arrays, contact events and L2
report. Use a new directory under the owning run's intermediate directory.
Keep the files outside version control.

```python
import json
from pathlib import Path
from DataAugment.fixed_layout import layout_panel
from Policy.demonstrations.progressive import recover_series
from Video2Sim.simulation.boneseed import Boneseed

cfg = json.loads(Path("config/video2sim.json").read_text())
policy = Boneseed(cfg["boneseed_bundle"])
policy.torch.set_num_threads(1)
servo = cfg["replay"]["actuation"]["o6"]
profile = dict(task="chair", events=events, torque_fraction=0.95)
result = recover_series(
    model, reference, command, profile, policy, servo,
    layout_panel(241220), output, physics=physics_report,
    seed=607, epochs=2,
)
```

For a one-off layout call `Policy.demonstrations.fixed.recover_fixed`.
The zero-change layout is `Layout("source", 0, 0.0, 0.0, 0.0)`.
Use a successful source archive to construct an optional wrist prior
before calling the series API, for example

```python
import numpy as np
from Policy.demonstrations.contact_path import WristPrior
from Policy.demonstrations.strategies import Backrest

with np.load(verified_source_archive, allow_pickle=False) as trace:
    prior = WristPrior.from_trace(model, trace, ["left", "right"])
strategies = [Backrest(prior), Backrest(prior, fit_approach=True)]
```

Pass the list via `strategies=strategies`. For a right-hand turn use
`task="pivot"`, a right-only prior, and `Backrest(prior, pivot=True)`.
The optional `brake=True` bounds ankle targets during the support change.
Its timing and side are specific to this turn. It can also hurt balance.
For `task="carry"`, supply `palm_paths` to the default strategy and optionally
use `Pickup(approach, palm_paths, step=True, fit_stance=True)`. Each side
needs a world position path, 3 by 3 palm frame and activation weights that
start and finish at zero. Define the raised waypoints with
`Policy.demonstrations.clearance.Approach` using the observed heading and
support height. The two-step option needs a stationary initial pose and
at least 73 ticks before contact. All gains and time windows require
validation on a new scene.

## Search and acceptance

Each case keeps the complete robot start fixed. The object, goal and support
transform together. Only robot commands and controller parameters may vary
inside search. Invalid starting penetrations over 10 mm count as failures.
A Latin hypercube samples 30, 40 and 30 cases with radial ranges 0–5,
5–15 and 15–30 cm and yaw limits of 5, 15 and 30 degrees respectively.
A successful earlier band can seed parameters of the same strategy. Each
new layout requires a fresh rollout.

The bounded cross-entropy search draws 12 samples, retains four elites
and prioritizes a hard pass over the ranking score. Screening cannot publish
targets. The selected proposal must repeat with the tracker removed and
all 41 targets replayed from reset, including a two-second tail. The maximum
state and velocity error must be below 1e-7. The task checks include loaded
contact around the anchors, object motion and release. Whole-body gates
include tilt, joint speed, torque, support and stance checks. See
`Policy/native/metrics.py`, `Video2Sim/simulation/contact_audit.py` and
`Policy/demonstrations/carry.py` for the exact predicates.

Read `series.json` for the immutable request list, attempted cases and
outcomes. A blocked source produces no augmented demonstrations. Completion
of the series includes rejected cases. For each strategy inspect
`initial.json`, optional `neighbor.json`, `evaluations_*.json` and
`result.json`. Only accepted results have a `motors.npz` with a digest.
Retain every failed attempt when comparing methods.

## Scope of the HOI-M3 development experiment

Four RGB clips from three recordings were calibrated with agent review of
contact timing, geometry and grasp construction. The experiment used
existing scan meshes with simplified collision geometry. The frozen panel
used seeds 241220, 242220, 243220 and 244220. The direct, source-command,
event-search and cumulative recovery results were 14, 50, 206 and 325
passes out of 400. These are paired requests with different computation
budgets. The cumulative run included task-specific proposals, repeated
searches and partial-rollout screening. The default API example alone does
not reproduce the development schedule. Every accepted stream was also
reintegrated in a separate process. The right-handed turn passed only
46 of its 100 cases. These measurements describe simulation feasibility
on the development panel. They do not establish performance on new videos,
a deployable policy or hardware safety. Dataset media, calibrated scenes,
weights and raw trial records remain outside the source release.
