# Residual capacity pilot

Run from a source checkout with the Video2Sim environment, PyTorch, the pinned BONES-SEED bundle and a verified review snapshot containing one run per task. The CPU pilot used Python 3.10, PyTorch 2.7 and MuJoCo 3.3.7. The snapshot supplies pose goals and geometry. Dynamics targets come from separate free-base rollouts. Review status stays unchanged. Simulator state is available directly.

```bash
source environment/video2sim.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=disable
python -m experiments.capacity collect "$SNAPSHOT_RESULTS"
# Set E to the intermediate directory printed on the first line.
python -m experiments.capacity fit "$E" --workers 12
python -m experiments.capacity evaluate "$E" --workers 12
# Recompute scores from existing traces without another simulation.
python -m experiments.capacity report "$E"
```

Each task uses separate weights. The frozen tracker supplies 29 body targets. The reference supplies 12 O6 targets. The world model predicts the increment of the 89 robot features and the object state jointly. This adds 20 features for bin, paper and hinges, 9 for the jug and 19 for chair, desk and swivel. See [policy](policy.md) for frames and units. The residual sees current state, next goal and all nominal targets. Each task folder contains the feature order, source path and digest in `spec.json`, the normalized dynamics checkpoint in `world.pt` and individual actor state dictionaries under `<size>_<seed>/residual.pt`. A deployment package requires additional components and validation.

The first three variants of each distance band supply three rollouts each at command noise standard deviations 0, 0.012 and 0.025 rad. Variant 04 in each band is held out. Each task comes from one video. All candidates share a normalized 256/128 dynamics MLP trained with 2,200 Adam updates at 0.0003 and batch size 128. The actors use SiLU, zero initial output and matching minibatches per seed (17, 42, 73). Each receives 640 Adam updates at 0.00003 with 64 four-step windows. The discounted cost adds mean robot error squared, mean object error squared and 0.1 times mean squared correction. Discount is 0.97. Nominal targets remain fixed within imagined windows. This pilot omits PPO and further collection rounds.

The baseline uses zero correction. The first evaluation allows 0.32 rad body and 0.15 rad hand corrections. A follow-up on the same cases scales the trained output by 0.1 before joint clipping. Report both passes. The secondary checks use one seen near start and a 20 N world-Y pelvis force for 0.1 s beginning 0.4 s before the expected interaction on the middle held-out start. Per-seed repeats share geometry. The CPU microbenchmark times one residual call after 50 warmups, using the median of 300 single-threaded calls.

## Simulation criteria

All checks sample at 50 Hz. Safe in the table means the trace finished without a detected fall or monitored floor impact. The final 0.6 s must also satisfy the terminal stance check, with pelvis speed up to 0.12 m/s, height at least 0.65 m and tilt up to 20 degrees. Success requires both stable completion and the interaction below.

- Pedal. Detect right-foot contact, then a lid angle of at least 1 rad. The first halfway opening of the measured right fingers must occur within 0.30 s of the reference marker with the lid still open. Estimate the palm center halfway between hand base and middle knuckle and require it inside the rim above 0.553 m. Paper landing is excluded.
- Jug. Detect right O6 contact and at least 0.3 s of continuous contact with the jug root raised over 0.15 m. Require that condition through the last 15 samples.
- Chair. Both hands must touch the backrest during the rollout. Require chair-to-desk contact, at least 75% of reference travel along the target direction and final center error up to 0.20 m. Both hands must be clear of the backrest for the final 0.30 s. This measures disengagement only. It does not verify an exact arms-down pose. Also report 0.15 m and 0.17 m tolerances.

The selected size and gain use these same held-out cases, so a fresh source and new starts are needed to estimate generalization. A missing target contact in collection limits what can be inferred about network size. Simulation thresholds do not authorize hardware use.
