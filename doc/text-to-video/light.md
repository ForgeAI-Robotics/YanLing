# Text-conditioned rigid-object animation

The interaction route has two levels of output. Pedal deposits and palm pushes
use the existing scene solvers. For single-object motion, LIGHT predicts the
body, hands and object together. This branch produces reviewable 4D motion.
It does not issue a native SMPL-X and MuJoCo scene handoff to Video2Sim.

## Run

Use the usual Text2Video environment for the CLI and rendering. Install LIGHT
separately as described below. Select a CUDA device before invoking the CLI.

```bash
source environment/pipeline.sh
export CUDA_VISIBLE_DEVICES=0
python -m Text2Video --route interaction --task-name lift-stool \
  --prompt 'A person lifts a stool with their right hand and sets it down.'
```

Add `--plan-only` to inspect the selected asset without sampling. The English
noun resolver in `Text2Video/interaction/light_route.py` covers 20 BEHAVE
object categories. A generic chair, box or table selects a wooden chair,
medium box or square table. Multiple recognized categories are rejected.
The resolver uses names, not visual asset retrieval. The original caption
conditions the model. No demonstration poses, subject parameters or test
segment durations enter text-only sampling.

## Optional runtime

Set `YANLING_LIGHT_ROOT` or use `checkpoints/text-to-video/interaction/light`.
The following paths are relative to this root. Local asset links are supported.

| Relative path | Contents |
|---|---|
| `upstream/light/` | [LIGHT](https://github.com/wzyabcas/LIGHT) revision `62f43cda66e6494e9c4ddf65974d3e9fcb73ec4b` with InterAct statistics |
| `checkpoints/light/interact_pretrained/` | LIGHT release files `model000248000.pt` and `args.json` |
| `data/behave/interact_work/assets/` | InterAct basis `bps_basis_set_1024_1.npy` |
| `data/behave/interact_work/data/behave/objects/<id>/` | Centered InterAct mesh `<id>.obj` in meters |
| `data/behave/interact_work/data/behave/objects_bps/<id>/` | Matching InterAct descriptor `<id>_1024.npy` |
| `data/behave/interact_work/models/smplh/` | Licensed neutral SMPL-H file `SMPLH_NEUTRAL.pkl` |
| `.venv/bin/python` | Worker interpreter, overridden by `YANLING_LIGHT_PYTHON` |

Use the upstream LIGHT requirements and the InterAct object preprocessing
conventions. With NumPy 1.26 replace the obsolete `np.float` alias in LIGHT's
`common/quaternion.py` with `float`. Cache `distilbert/distilbert-base-uncased`
in the worker's Hugging Face cache before running offline. The tested worker
used Python 3.10, PyTorch 2.7.0, PyTorch3D 0.7.9, Transformers 4.46.3,
NumPy 1.26.4, SciPy 1.15.1, SMPL-X 0.1.28, trimesh 5.2.1 and
fast-simplification 0.1.13. Use trusted sources for executable dependencies,
weights and pickle files. The code release does not redistribute LIGHT,
BEHAVE, DistilBERT or SMPL-H assets. Obtain each under its own license.

## Inspect the output

A six-second request samples five trajectories at 30 Hz with seed 1 and
classifier-free text guidance of 2.0. The selector ranks floor consistency,
hand proximity and applicable action cues. Scores rank candidates within
one prompt. They do not measure task success. SMPL-H fitting uses predicted
joints, finger rotation magnitudes and temporal regularization. With
`--input-video`, registered visible landmarks also constrain the body fit.
Video conditioning extends the horizon as needed up to 300 frames.
It requires successful upstream camera and pose estimation. The manifest
flags mean visible joint discrepancies above 20 cm for manual review. This
heuristic warning does not prevent preview rendering.

The run contains `human.mp4`, an object-centered `hand-detail.mp4` and
`result.json`. Follow `preview_motion` for the Z-up mesh sequence, 52 joints,
axis-angle pose, translation and synchronized rigid transforms. The object
rotation maps the original asset frame to world coordinates. See `inputs.json`
for asset hashes, `selection.json` for candidate scores and `fit.json` for
joint residuals and nearest finger-joint distances to mesh vertices.
Nonfinite results, degenerate rotations and mean joint residuals over 8 cm
fail the preview check. Residuals compare the fit with generated predictions.
They do not measure accuracy against captured motion. Verify event order,
grasp, penetration and support separately. A playable preview can omit an
action or contain contact errors. Its validation status is `smplh_fit_only`.
