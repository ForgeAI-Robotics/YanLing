<div align="center">
  <img src="assets/yanling.svg" width="88" alt="YanLing"/>
  <h1>YanLing</h1>
  <p><strong>Contact-Centric Humanoid Skill Learning from Language and Human Demonstrations</strong></p>
  <p>
    <a href="https://robot-forge.com/"><img src="https://img.shields.io/badge/ForgeAI-Robotics-6946A6?style=flat-square" alt="ForgeAI Robotics"/></a>
    <a href="doc/README.md"><img src="https://img.shields.io/badge/Docs-Guide-24689B?style=flat-square" alt="Documentation"/></a>
    <a href="examples/README.md"><img src="https://img.shields.io/badge/Examples-Quickstart-157A70?style=flat-square" alt="Examples"/></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-595269?style=flat-square" alt="Apache 2.0"/></a>
  </p>
  <p>
    <a href="https://arxiv.org/abs/2612.41243"><strong>arXiv:2612.41243</strong></a> ·
    <a href="https://arxiv.org/pdf/2612.41243">Paper PDF</a> ·
    <a href="https://forgeai-robotics.github.io/YanLing/">Project Page</a> ·
    <a href="#citation">BibTeX</a>
  </p>
  <p><a href="#skill-gallery">Skill Gallery</a> · <a href="#sim-to-real">Sim-to-Real</a> · <a href="#quick-start">Quick Start</a> · <a href="#policy-learning">Policy Learning</a></p>
</div>

**YanLing** turns an instruction into demonstrations for whole-body humanoid skill learning.
It retrieves or synthesizes a human interaction, transfers hand and body motion to
a Unitree G1 with O6 hands, and varies the approach while preserving contact timing.
A separate motor training stage learns how to respond when an object resists.

## Skill Gallery

| Push a chair under a desk | Lift and turn a water jug |
|:---:|:---:|
| <img src="assets/gallery/push.gif" alt="G1 reaches with both hands and pushes a chair toward the desk" width="432"/> | <img src="assets/gallery/lift.gif" alt="G1 lowers to a jug, rises and rotates it" width="432"/> |
| **Open a pedal bin and release paper** | **Open a refrigerator** |
| <img src="assets/gallery/drop.gif" alt="G1 presses the pedal and opens its hand over the bin" width="432"/> | <img src="assets/gallery/fridge.gif" alt="G1 pulls the right refrigerator door open" width="432"/> |

All four clips replay G1 + O6 motion in **NVIDIA Isaac Sim 4.5** with the
same RTX lighting and background. The refrigerator sequence shows a handoff
from the right hand to the left as the door opens to 90° (2× playback).
[Rendering and evaluation details](doc/gallery.md)

## Sim-to-Real

<p align="center"><img src="assets/gallery/hardware.gif" width="848" alt="Full-body, side and head-camera views of the same G1 pedal-bin trial"/></p>

The full-body view on the left shows foot placement and balance. The side and
head cameras on the right show the bin and hand during the same trial. The controller issued a release
command at 4.09 s and its release flag changed at 5.11 s. A timeout during
the return triggered recovery control. The earlier hardware policy and the
gallery references have separate provenance.
[Read the event timeline](doc/gallery.md#g1-hardware)

### Hardware refrigerator opening

<p align="center">
  <video controls muted loop playsinline preload="metadata" width="432" poster="assets/gallery/open-bridge-poster.jpg">
    <source src="assets/gallery/open-bridge.mp4" type="video/mp4"/>
  </video>
</p>

This recording shows the G1 opening a refrigerator in the real environment. It is a
hardware demonstration and is kept separate from the Isaac Sim refrigerator replay.
[Open the MP4 directly](assets/gallery/open-bridge.mp4).

## Quick Start

Try the approach planner on Linux with **Python 3.10**. This example runs
on CPU without a robot asset, model download, account or API key.

```bash
git clone https://github.com/ForgeAI-Robotics/YanLing.git
cd YanLing
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r environment/review.lock
export MUJOCO_GL=disable
python scripts/check_runtime.py review
python -m examples.approaches
```

The example plans one, two and five steps from three starting distances.
It checks that each support foot remains stationary during the opposite
swing and that both feet reach the same final stance.

| Start here | Guide |
|---|---|
| Verify local media import without a provider | [FFmpeg example](doc/development/verification.md#smoke-test-and-run-audit) |
| Review a prepared scene and generate approach variants | [CPU review](doc/delivery.md) |
| Set up licensed models and simulation environments | [Installation profiles](doc/installation.md) |
| Reconstruct a task from your own video | [Chair, jug and pedal examples](examples/README.md) |

## From an instruction to a reference

After [configuring the GPU runtimes and providers](doc/pipeline.md#setup),
run a task from the repository root.

```bash
source environment/pipeline.sh
python scripts/check_runtime.py video
python -m yanling --prompt "Push the chair under the desk with both hands." --gpu 0
```

1. **[Text2Video](doc/text-to-video/README.md)** searches for a demonstration,
   requests a video from a provider or synthesizes a 4D human–object interaction.
   Partial video can constrain visible motion during synthesis.
2. **[Video2Sim](doc/video-to-sim/README.md)** reconstructs the scene, estimates
   body and finger motion, and fits G1 contacts to moving object parts.
3. **[DataAugment](doc/pipeline.md)** varies footsteps and initial stance.
   Kinematic reviews and motor-verified datasets have different acceptance criteria.

Find stage reports under `results/<task>/runs/<timestamp>/`. External routes
may send prompts and sampled frames to a provider. Use authorized footage.

## Policy Learning

A paired demonstration set contains a normal execution and a recovery from
the same layout. A frozen BONES-SEED tracker supplies body targets. A residual
policy refines 29 body and 12 hand commands using object feedback. Training
alternates dynamics fitting with policy updates through imagined interactions.

- [Video2Policy](doc/video2policy.md) builds pairs for a calibrated chair scene.
  The verified pilot reuses a matching reconstruction. New scenes require calibration.
- [Native training](doc/native-policy.md) accepts verified chair, jug and pedal banks.
  The latter two tasks require existing banks.

The release excludes raw footage, private reconstruction caches, robot meshes
and model weights. [Dependencies and release scope](doc/release.md)

## Citation

If you use YanLing in your research, please cite [our paper](https://arxiv.org/abs/2612.41243).

~~~bibtex
@misc{liu2026yanling,
  title         = {{YanLing}: Contact-Centric Humanoid Skill Learning from Language and Human Demonstrations},
  author        = {Minghua Liu and Bingqing Zhao and Han Yu and Yuchen Huang and
                   Yifan Wang and Ling Tak Chung and Jintao Xu and Xinzhou Wang},
  year          = {2026},
  eprint        = {2612.41243},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  doi           = {10.48550/arXiv.2612.41243},
  url           = {https://arxiv.org/abs/2612.41243}
}
~~~

## Acknowledgments

Our work builds on [HumanX](https://arxiv.org/abs/2602.02473),
[CHORD](https://arxiv.org/abs/2607.00033),
[HOIfHLI](https://github.com/zhenkirito123/hoifhli_release),
[UMR](https://github.com/hanyang9/UMR),
[SuperMimic Reproduced](https://github.com/CuboiLeo/SuperMimic-Reproduced)
and [GRAIL](https://github.com/NVlabs/GRAIL).

## License

YanLing software is released under [Apache-2.0](LICENSE).
See [NOTICE](NOTICE) and [third-party notices](third_party_licenses) for scope.
