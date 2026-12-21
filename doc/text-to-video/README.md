# Text2Video

| Route | Input and execution | Output |
|---|---|---|
| `search` | Licensed media catalog, an OpenAI web-search API, the signed-in Codex CLI, or an explicitly supplied local clip | Ranked candidates and a playable human video when available |
| `generate` | Task-conditioned prompt sent to a configured video API | Third-person full-body video when the provider completes the job |
| `interaction` | Task solvers or [LIGHT](light.md) | Body and detail videos, synchronized motion and branch-specific validation |

Use the [unified CLI](../pipeline.md) to continue automatically into
Video2Sim. For standalone video creation:

```bash
source environment/pipeline.sh
python -m Text2Video --route search --prompt 'A person lifts a parcel onto a table.'
python -m Text2Video --route search --prompt 'A person lifts a parcel.' --input-video /absolute/source.mp4
```

Search ranks action match and visibility of hand, foot and object contacts.
A playable result appears in `text-to-video/<route>/results/human.mp4`.
Candidate metadata, provider responses and model diagnostics stay in
`intermediate/`. The stage's `result.json` records the handoff paths.

## Local interaction

For rigid-object actions such as lifting, carrying or transferring an item,
see [LIGHT setup and output](light.md). This branch returns a kinematic
SMPL-H preview for review. Only the two specialized solvers below publish
the native scene and SMPL-X handoff required by Video2Sim.

The deposit operator starts
from standing with paper, a bottle or a can, then operates the pedal bin and
releases the object. The palm-push operator starts from standing and drives a
single fixed-base slider or hinge with the right open hand. Qwen extracts
intent for either family. `--plan-only` produces the task and asset artifacts.
Unsupported requests and rejected candidates are recorded in the manifest.

```bash
source environment/activate.sh
CUDA_VISIBLE_DEVICES=0 python -m Text2Video --route interaction \
  --prompt 'A person opens a pedal bin and drops a crumpled paper ball inside.'
CUDA_VISIBLE_DEVICES=0 python -m Text2Video --route interaction \
  --prompt 'A person pushes a small sliding panel forward with the right open palm, then withdraws.'
```

The animation uses geometry checks for enclosure, collision, wrist motion,
release clearance and containment. Cylindrical grasps check palm support and
opposing fingers on the sidewall. Reach refinement solves root, legs, trunk and
the reaching arm together while penalizing changes to both feet. Palm-push
validation checks the finite contact surface, body penetration and foot anchors.
The palm-push solver uses a one-axis elbow hinge and separate forearm rotation.
It checks signed elbow flexion, off-axis elbow swing, forearm twist, wrist
angles and torso inclination on every frame, including reach and withdrawal.
If the posed mesh penetrates the target or loses palm contact, the solver
adjusts the reach target along the contact normal and evaluates a new pose.
Deposit validation also screens the required rigid object loads against sampled
contact positions and friction. The native handoff includes body, hand and
object state for retargeting.

For a requested slider or hinge missing from the asset library, the local
compiler builds a procedural panel with declared geometry and dimensions.
A registered URDF can supply an existing mechanism instead. See
[model and asset setup](models.md#registered-articulated-assets) and
[verification](../development/verification.md#quality-and-current-limits).

## Video provider configuration

The default provider is `openrouter`. Set the model and provider options in
`config/models.json` and load a local copy of `config/api.env.example` explicitly.

| Provider | Credential |
|---|---|
| `wan` | `DASHSCOPE_API_KEY` |
| `openrouter` | `OPENROUTER_API_KEY` |
| `veo` | `GEMINI_API_KEY` |
| `runway` | `RUNWAYML_API_SECRET` |
| `luma` | `LUMAAI_API_KEY` |

```bash
cp config/api.env.example config/api.env
# Fill the key for the selected provider.
set -a
source config/api.env
set +a
python -m Text2Video --route generate --video-provider openrouter \
  --prompt 'A person opens a pedal bin and drops a paper ball inside.'
```

For [Wan 2.6](https://help.aliyun.com/zh/model-studio/legacy-wan-text-to-video-api-reference),
use a Beijing DashScope key. Export it or store it in a user-owned
`~/.config/yanling/dashscope.env` (mode 600) as a plain `DASHSCOPE_API_KEY=value`
line without quotes. The environment takes precedence. The file also accepts
`YANLING_WAN_MODEL=wan2.6-t2v`. Only the Wan route reads the file.

The following command submits a billable 10-second 720p single-shot request.
Keep the task short enough for the 1,500-character limit including the camera
instructions. The adapter records the task ID and status without the signed URL.

```bash
python -m Text2Video --route generate --video-provider wan \
  --prompt 'A person pushes a chair under a desk with both hands.'
```

Missing credentials produce a blocked manifest. A signed-in Codex CLI can
assist search and scene analysis. The generation route uses the selected
provider's credentials. Inspect a saved `operation.json` before resubmitting
a pending paid job.

## Generate an interaction from a partially visible third-person recording

Provide the task instruction and the available view. A recording can span the
whole interaction while showing only the upper body. Keep its timing intact.
The supported native action families are pedal-bin deposits and right-palm
pushes. Both interpret the first input frame as task time zero.

```bash
source environment/pipeline.sh
python -m yanling --route interaction --input-video /absolute/partial-view.mp4 \
  --prompt 'A person presses the pedal bin and drops a paper ball with the right hand.' \
  --gpu 0 --stop-after video
```

GVHMR estimates 3D body joints at 30 Hz. ViTPose scores and image bounds
determine which shoulders, elbows, wrists, hips, knees and ankles contribute
to the animation objective at each frame. Detections within a small border
margin are discarded. Registration uses visible shoulders and hips together
when available, or a bilateral shoulder or hip pair. A clip with no reliable
pair cannot establish orientation in the scene. The body prior, instruction
and contact constraints determine unobserved motion. Confidence gating can
miss an in-frame occlusion if the detector is confidently wrong.

The source manifest reports coverage by joint. Landmark weights of zero
indicate missing evidence. Fit statistics compare only visible, registered
joints. Finger articulation, object pose and mechanism state come from the
task solver. The kinematic checks also evaluate the generated contacts.

For video-conditioned pedal deposits, SMPL-X forward kinematics is optimized
over joint rotations and root translations with Adam. When the hips are visible
and the ankles are unreliable, the fit gives more weight to pelvis-relative
horizontal pose. A segment-mass approximation penalizes projected body mass
outside the planned support polygon. During swing only the stance foot provides
support; on the pedal only sole samples above the pedal count. Scene-space
video fit is recorded as a diagnostic. Acceptance depends on task completion
and the existing contact, geometry, and motion checks.
This fixed-stance deposit solver has no approach-step planner or force-balance
simulation. A demonstration that walks toward the bin can still be rejected.
