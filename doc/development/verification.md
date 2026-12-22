# Verification and release checks

From the repository root:

```bash
source environment/pipeline.sh
MUJOCO_GL=disable python -m unittest discover -s tests -v
ruff check Text2Video Video2Sim DataAugment Policy yanling scripts tests
git diff --check
```

The suite covers route dispatch, media handoff, resume, contact and scene
contracts, motion fidelity, free-object physics and augmentation. Full GPU
inference and live provider calls require separate integration runs.

## Smoke test and run audit

Create a temporary video, pass it through the ordinary CLI and audit the run.

```bash
smoke=$(mktemp -d)
ffmpeg -v error -f lavfi -i testsrc2=size=160x120:rate=12 -t 1 \
  -c:v libx264 -pix_fmt yuv420p "$smoke/input.mp4"
python -m yanling --route search --input-video "$smoke/input.mp4" \
  --prompt 'Verify the local video handoff.' --stop-after video --results "$smoke/results"
run=$(find "$smoke/results" -name run.json -exec dirname {} \;)
python scripts/check_run_layout.py "$run"
```

To validate a retained simulation run's scene and asset layout, add
`--load-scenes` to the audit command. Layout results go to
`verification/layout.json` in the audited run.

## Quality and current limits

- Human animation checks the held mesh, finger wrap, wrist motion, clearance
  through release and final containment. Cylinders allow a wider aperture
  than paper while still requiring opposing sidewall contacts and a 3 mm
  penetration limit.
- During transport and through detachment, `geometry_assessment.json` compares
  the original wrist goal against the final SMPL-X shoulder, elbow and wrist.
  The two-link reach interval allows 10 mm of slack, and the default wrist
  tracking tolerance is 30 mm. The report logs failed frame indices, minimum
  elbow flexion and peak torso inclination. These are engineering tolerances
  and geometric diagnostics. The audit does not estimate tissue loads or
  human balance. Older artifacts without the saved target cannot be scored
  by this check.
- The reach optimizer can adjust pelvis position, pelvis yaw, spine,
  shoulder, elbow, wrist and lower-limb angles while tracking both original
  feet. Wrist acceptance separates flexion/extension, radial/ulnar
  deviation and residual forearm-axis rotation in the neutral SMPL-X
  anatomical approximation. The MyoArm range file supplies a soft
  optimization prior when installed.
- Palm-push generation parameterizes elbow flexion and forearm twist
  separately. The complete clip is checked for backward elbow bend, off-axis
  elbow swing, wrist limits and excessive torso inclination. Contact
  coverage is checked over the planned contact interval. Intrusion and
  contact loss feed back into the reach solve along the face normal.
  This check uses the SMPL-X joint axes and scene collision proxies.
- Deposit screening fits the rigid object's force and moment demand with
  nonnegative combinations of friction-cone edges at observed hand patches.
  It uses the asset mass and inertia, gravity and motion derivatives.
  Nominal infeasibility rejects a candidate. A second run at 70% of nominal
  friction records robustness. Contact normal forces are estimated under
  the model and lack hardware or tissue calibration. Paper uses a rigid
  proxy.
- A linked pedal bin clears the floor across its passive hinge travel. The
  lid uses its hinge limit as the closed seat. Scene compilation preserves
  lid contacts with the payload and robot. The replay reports the measured
  polynomial linkage error and checks the mechanism at detachment.
- For cylindrical payloads, the carrying palm faces the opposite shoulder.
  A smooth level yaw transition can orient the held object to fit the
  opening. Retargeting aligns the object footprint to the destination during
  opening and detachment and keeps the original free-object timeline.
  Physical replay projects the actual collision geometry along gravity at
  measured detachment and checks the rim and the opening amount together.
  The measured release velocity predicts translational drift to the rim.
  A bounded replay-guided retry can compensate for a miss after stable
  holding. Full simulation still checks actual settling inside the bin.
- Robot validation checks synchronized source body landmarks, individual
  fingertips, object states, motion continuity and physical replay. Hand
  fidelity is assessed per finger. Mechanisms and free objects respond to
  simulated contact while the robot follows the reference under constraints.
- External video requires measured object motion to qualify interacting
  references. Deformable paper, calibrated hardware contact and autonomous
  balance remain outside the current verification.
### Recount a paired panel

`python scripts/paired_report.py --matched matched.csv --videos panel`
reads one row per unique case with binary outcomes for yanling, grail and
gmr at suffixes _1, _3, _9, _13 and no suffix for full search. The separate
acquisition panel uses a line per request in prompts, catalog/N/catalog_candidates.json,
results/request-N for interaction runs and wan-results/request-N for generation
and downstream observations. N starts at 1. The tool checks returned file hashes,
counts retries per prompt and excludes held hand estimates. Private panel inputs
are not distributed.
