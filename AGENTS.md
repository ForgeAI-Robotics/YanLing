# YanLing development

`Text2Video/` implements the first pipeline stage. Route entry points live in
`routes/`, the local interaction engine lives in `interaction/`, and
`artifacts.py` owns the shared result contract. Keep configuration in `config/`,
download scripts in `scripts/`, and documentation in `doc/`. Keep all execution artifacts in `results/<task>/runs/<timestamp>/`, including
Text2Video and Video2Sim stages, intermediate files and final results. Use the
`yanling` orchestrator and `Text2Video/artifacts.py` allocation functions; do not
create a separate `.work` tree. Store local
model and asset links in `checkpoints/`.

Use English for documentation, prompts, diagnostics, and run names. Label API
responses and partial results accurately. Review searched and generated videos
before using them for robot reconstruction. Report the kinematic checks that
interaction animations actually pass. Import the pinned third-party models from
local checkouts and keep their writable files in the active run. Reuse the
HumanReference environment and record model and asset provenance and licenses.
Keep credentials, weights, source footage, and run outputs out of Git.

Run `ruff check Text2Video Video2Sim DataAugment Policy yanling scripts`
and `git diff --check` from the repository root. Document live GPU runs and API
verification separately.

`Video2Sim/` owns the video-to-G1 reference workflow. Its three adapters consume
Text2Video results. See `doc/video-to-sim/README.md`. Reuse the existing WholeBody
Python environment only for installed inference/retarget libraries via
`source environment/video2sim.sh`; do not import WholeBody application modules.
Keep reference previews and debug stages inside the same upstream pipeline run
under `video-to-sim/<source>/results/` and `intermediate/`. Keep model references under
`checkpoints/video-to-sim/`. Run `ruff check Video2Sim`.
Never describe a prescribed-qpos render as dynamically validated simulation.

See `doc/pipeline.md` for the unified CLI, resume, retry and directory contracts.
Check `yanling` with Ruff alongside the stage modules.

Hand and trajectory quality checks: see `doc/development/verification.md`.
For compact-object power grasps, reject open-but-near proposals; check enclosure
and multiple digit contacts on the animated mesh, not only optimizer metadata.
Retain raw FingerNet proposals and identify any repaired release trajectory.
Audit speed/acceleration and recheck contacts/collisions after temporal filtering.
Do not promote smooth-but-geometrically-rejected previews as accepted references.

Video2Sim uses the CHORD ViPE and Dyn-HaMR front end for search and generate, and recorded SMPL-X fingers for native animation. Associate each visual hand with the tracked person and preserve visibility and timing. Source-confirmed hold/open interactions may adapt the closed pose to O6 collision geometry. Preserve the source hand, object trajectory and opening schedule. Physics validation cannot modify the supplied reference. See `doc/video-to-sim/README.md` for current reconstruction responsibilities and limitations. Publish each route to one stable `results/`, never under a retry workspace.

Parity scope clarification: align task-completion logic and tool responsibilities with WholeBody. Do not normalize task-specific physics parameters, materials or thresholds merely to make their numbers equal.


`DataAugment/` consumes an accepted Video2Sim manifest. Keep scene-space
augmentation, approach planning, and dataset publication separate. Validate
candidates with the shared physical replay, and store rejected candidates only
under the owning run's intermediate directory. See `doc/pipeline.md`.

`Policy/` consumes the current verified dataset. See `doc/policy.md`. Keep
the motion prior frozen and record observation and action ordering with every
candidate. Treat constrained replay, free-base training and deployment tests
as separate evidence. Keep the report in `technical_report/` aligned with
implementation and place experiment results in `technical_report/sections/04-experiments/`.

For review delivery use the CPU lock and commands in `doc/delivery.md`.
Keep both publication modes on the same approach fitter. Reopen review
outputs with `scripts/check_run_layout.py --load-scenes`. Review never
publishes a training dataset. Keep private report media outside source releases.

For the chair Video2Policy pilot see `doc/video2policy.md`. Keep measured
normal and recovery trials separate in `Policy/demonstrations/`. Require
independent 41-target replay before publishing a native bank.
A completed pilot can fail its paired diagnostic.

For source distribution, review the explicit inventory in `release/source.sha256`.
Run `python scripts/build_source.py` from a clean checkout with no existing
`dist/YanLing-source.zip`. Update a checksum only after reviewing that file.
Extract into a fresh directory, verify `sha256sum -c release/source.sha256`
and run the CPU checks in README.md. The source archive excludes Git history,
recordings, checkpoints, lab notes and non-pipeline experiments.
