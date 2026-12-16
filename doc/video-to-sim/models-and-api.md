# Models, assets and scene API

Source `environment/video2sim.sh` to select the installed inference runtime.
The default uses the WholeBody environment for dependencies and host EGL
compatibility. See [pipeline setup](../pipeline.md#setup) for overrides.
Model and asset paths are in `config/video2sim.json`.

| Component | Registered resource |
|---|---|
| Body | GVHMR `gvhmr_siga24_release.ckpt`, HMR2, ViTPose and YOLO runtime resources |
| Hands | ViPE cameras, Dyn-HaMR with HaMeR initialization and its hand detector, and licensed numeric MANO |
| Geometry | Licensed male/female/neutral SMPL-X at `checkpoints/text-to-video/interaction/body/smplx` |
| Retarget | Installed `wholebody_umr`, upstream revision `d1cdaedaf67a827198da71c5fa831f48b2e51f91`; 500 correspondence epochs by default |
| Motor replay | SONIC encoder and decoder ONNX weights registered with `--sonic /absolute/sonic` and ONNX Runtime in the simulation environment |
| Robot | Asset library G1 + O6, asset version 0.1.8; mesh/camera dependencies materialized under YanLing |
| Scene SDK | `openai==2.54.0`, Responses API |

Register a local BONES-SEED export with `--boneseed /absolute/controller`.
The script checks the TorchScript export and joint contract before linking it.
Pass `--smplx /absolute/smplx` for the licensed SMPL-X directory when
the animation resource installer has not already registered it. Run
`python scripts/check_runtime.py video` after registration.

Existing model links avoid duplicating large licensed weights. Resource registration can be repeated with:

```bash
source environment/video2sim.sh
python scripts/register_video2sim_resources.py --wholebody "${YANLING_BODYHAND_ROOT:-../BodyHand}/WholeBody"
```

The script does not download SMPL-X or circumvent licenses. G1 metadata retains the source asset's private/unverified upstream-license status and uncalibrated physics. Correspondence models are cached by robot XML and mesh hashes, human shape/gender, solver settings and backend revision; different human shapes can create additional cache entries. Delete unused identity caches only when no run uses them.

## CHORD hand front end

The video adapters automatically run ViPE followed by Dyn-HaMR for each new
video. Use the public hand front end's installed ViPE executable and Dyn-HaMR
checkout with HaMeR, the detector, and MANO resources in the upstream layout.
YanLing's Dyn-HaMR runtime uses the ViPE camera configuration, inherits the
selected GPU and runs without rendering. The validated Dyn-HaMR revision is
`9d92bf432c214846f3713dc9308192e6accd06af`. See the
[public CHORD hand software](https://github.com/nvidia-isaac/video_to_data/tree/main/reconstruction/modules/v2d_ego_hand_reconstruction).

Create a local JSON manifest using absolute paths and pass it to
`scripts/register_video2sim_resources.py --wholebody /absolute/WholeBody --chord-runtime /absolute/chord-runtime.json`.

```json
{
  "vipe_executable": "/absolute/vipe-environment/bin/vipe",
  "vipe_work_directory": "/absolute/vipe",
  "vipe_torch_home": "/absolute/model-cache/torch",
  "vipe_hf_home": "/absolute/model-cache/huggingface",
  "dynhamr_source": "/absolute/Dyn-HaMR/dyn-hamr",
  "dynhamr_pythonpath": []
}
```

ViPE can use its own installed executable. Dyn-HaMR runs with the active
Video2Sim Python interpreter, with any additional installed dependency paths
listed in `dynhamr_pythonpath`. Both tools must be able to resolve their model
resources with the configured offline environment. During a run their writable
outputs live under `intermediate/02_human/chord/`.
When Dyn-HaMR's automatic selection drops all short tracks, YanLing retries
with the detected track IDs that have temporal evidence. Clips without
usable tracks retain unobserved masks.

For replay or debugging, an optional `perception.chord.result_directory` in
the Video2Sim config reuses an upstream result containing the identical
source video, ViPE `pose/` and `intrinsics/`, and Dyn-HaMR
`logs/**/smooth_fit/` with `track_info.json`. This adapter currently expects
a single-shot result on the full source timeline. The input digest and camera
frame indices are checked before retargeting. Native animation inputs use their
recorded finger parameters and go directly to O6 retargeting.

## Astra transport

Default `director.provider: codex-cli` uses the already signed-in `codex exec` with its default model. Set `YANLING_DIRECTOR_MODEL` to select an available multimodal model. Images and body world-coordinate anchors are sent for scene analysis. Credentials are never read from the login cache or repurposed as API keys.

Video orientation uses a separate bounded image request. Astra reports named
visible landmarks from the proposed asset catalog. The pipeline checks their
frame IDs and image coordinates and fits the object pose against held-out
frames. Transport errors yield an unverified orientation report and preserve
the diagnostic scene. Structured native animations use their recorded scene
and object poses for orientation.

To use the requested OpenAI SDK, copy `config/video2sim.json` to a local configuration, change `director.provider` to `openai-sdk`, and set:

```bash
export YANLING_SCENE_BASE_URL='https://your-compatible-endpoint/v1'
export YANLING_SCENE_API_KEY='your-key'
export YANLING_SCENE_MODEL='vision-model-supported-by-your-endpoint'
python -m Video2Sim --config /absolute/local-config.json ...
```

`config/api.env.example` provides placeholders. The endpoint must support Responses image inputs and JSON output. The CLI model alias is **not assumed to be a public API model name**. SDK request construction is unit-tested; a real SDK request requires the user's configured endpoint/key. CLI Astra scene analysis has a separate live validation record.

Schema failures are returned to the director for bounded repair attempts. The pipeline retains proposals, feedback and tool logs. Post-render quality failures currently produce diagnostics rather than an unbounded generative repair loop.

`environment/video2sim-versions.json` records the verified package versions. Run `uv pip check --python "$(command -v python)"` to check the selected environment.


## O6 asset limitations

The FQ G1/O6 asset uses six active and five passive finger joints per hand.
The audited asset has about 0.114 kg of summed hand-link mass per hand, while
the official URDF sums to approximately 0.370 kg. The asset also uses a
different left thumb pitch limit and passive coupling. The current masses,
friction and effort limits are simulation parameters. Reconcile them with the
deployed hardware before motor-controlled transfer. [Official O6 URDF](https://github.com/linker-bot/linkerhand-urdf) ·
[Official simulation assets](https://github.com/linker-bot/linker-sim-assets)

## Build the UMR adapter independently

The surface solver uses a namespaced package built from
[UMR](https://github.com/hanyang9/UMR). Use a separate checkout with the
upstream resources present. The builder verifies all selected modules and
resources against [the inventory](../../environment/umr_source.json) before
packaging. It changes imports, resource paths and CLI entry points for library
use. Install dependencies from the upstream project in the simulation runtime.

```bash
git clone https://github.com/hanyang9/UMR.git ../UMR
git -C ../UMR checkout --detach d1cdaedaf67a827198da71c5fa831f48b2e51f91
python -m pip install setuptools wheel
python scripts/build_umr.py --source ../UMR
python -m pip install dist/wheels/wholebody_umr-0.1.0-py3-none-any.whl
```

The wheel contains upstream resources. Keep it local. This step does not
install the perception models, CUDA libraries or body model files.
