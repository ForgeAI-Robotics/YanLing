# Models and assets

[config/models.json](../../config/models.json) is the resource registry. It records
provider and model identifiers, credential environment variables, and resource
override variables. Set API credentials in the environment.

```text
checkpoints/text-to-video/
└── interaction/
    ├── planner/Qwen2.5-3B-Instruct/
    ├── body/smplx/
    ├── body/standing_initial_pose.npz
    ├── hands/FingerNet/model-17.pt
    ├── hands/CLIP/open_clip_pytorch_model.bin
    ├── hands/hoifhli-runtime/
    └── assets/pedal_bin/scene.xml
```

The API routes use provider-hosted weights. The Qwen weights require approximately 5.8 GiB.
Supply SMPL-X, FingerNet, CLIP, an initial standing pose and scene assets separately.
Use the registry's `override_env` fields to configure
alternative trusted locations. Follow the upstream software, model, and asset
terms. [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) ·
[SMPL-X project](https://smpl-x.is.tue.mpg.de/) ·
[HOIfHLI author repository](https://github.com/zhenkirito123/hoifhli_release)

Install Qwen from the mirror with a pinned 40-character Hugging Face commit and
an empty output directory.

```bash
source environment/activate.sh
python scripts/download_qwen.py --revision <model-commit-sha> \
  --output "$HOME/models/yanling-qwen"
export YANLING_QWEN="$HOME/models/yanling-qwen"
```

The downloader clears proxy variables, uses `hf-mirror.com` by default, and
records file sizes and SHA-256 digests. The planner loads Qwen offline. Run
artifacts record provenance for Qwen, scene assets, the newly solved grasp, and
FingerNet. Use an animation environment with the upstream dependencies.

With HumanReference and Qwen installed, create the local resource links as follows.
The script verifies the sources and exits if a destination is occupied by a
different file or link.

```bash
python scripts/link_local_models.py \
  --human-reference "${YANLING_BODYHAND_ROOT:-../BodyHand}/HumanReference" \
  --qwen "$YANLING_QWEN"
```

## Registered articulated assets

Set `YANLING_INTERACTION_ASSETS` to a local JSON registry keyed by the asset
label in the planner's `intent.json`. Relative URDF paths are resolved from
the registry. Only register local assets with a known source and license.

```json
{
  "panel": {
    "urdf": "assets/panel/mobility.urdf",
    "joint": "panel_slide",
    "contact_geom": "panel_face",
    "contact_body_m": [0.0, 0.0, 0.0],
    "normal_body": [0.0, -1.0, 0.0],
    "start": 0.0,
    "direction": 1,
    "provenance": "URL or pinned dataset asset identifier",
    "license": "License of the specific asset"
  }
}
```

The palm-push importer accepts a fixed base and one slide or hinge joint.
Its moving link requires a named box collision face and a local surface
contact point. Collision validation uses box proxies. Resolve relative
mesh references locally before registration. PartNet-Mobility and
Articulate-Anything assets can enter through this URDF contract after
conversion and registration. Download, generation, and arbitrary
multi-joint operator synthesis are separate capabilities.

## Anatomical motion prior

The solver reads the MyoSim MyoArm range data from
`checkpoints/text-to-video/interaction/body/myo_sim/myoarm_r_chain.xml`, or
from an explicit `YANLING_MYOARM_CHAIN` file. The evaluated source is MyoSim
revision `5cd36ee4d823bced6cbd7c02424458ed0fefb2b2`. The runtime uses the
reported ranges as soft priors for wrist, elbow and forearm motion. Final
geometry acceptance uses the project's anatomical-axis limits and records
the source hash. Muscle dynamics and individual calibration are outside
this model. [MyoSim MyoArm](https://github.com/MyoHub/myo_sim/tree/5cd36ee4d823bced6cbd7c02424458ed0fefb2b2/myo_sim/models/arm)
