<div align="center">
  <a href="https://robot-forge.com/"><img src="assets/yanling.svg" width="88" alt="YanLing by ForgeAI Robotics"/></a>
  <h1>YanLing</h1>
  <p><strong>Contact-Centric Humanoid Skill Learning from Language and Human Demonstrations</strong></p>
  <p>
    <a href="https://forgeai-robotics.github.io/YanLing/"><img src="assets/links/project.svg" alt="Project Page"/></a>
    <a href="https://arxiv.org/abs/2612.41243"><img src="assets/links/arxiv.svg" alt="arXiv 2612.41243"/></a>
    <a href="https://arxiv.org/pdf/2612.41243"><img src="assets/links/paper.svg" alt="Paper PDF"/></a>
    <a href="doc/README.md"><img src="assets/links/docs.svg" alt="Docs"/></a>
    <a href="#citation"><img src="assets/links/bibtex.svg" alt="BibTeX"/></a>
  </p>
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
2. **[Video2Sim](doc/video-to-sim/README.md)** reuses registered objects and their
   motion tracks. For a new object, Astra proposes links, joints and contacts.
   Landmark fitting and held-out image checks guide registration before
   G1 body and hand motion are fitted to the moving surfaces.
3. **[DataAugment](doc/pipeline.md)** varies footsteps and initial stance.
   Kinematic reviews and motor-verified datasets have different acceptance criteria.

Find stage reports under `results/<task>/runs/<timestamp>/`. External routes
may send prompts and sampled frames to a provider. Use authorized footage.

## Policy Learning

YanLing extends SuperMimic with object state and hand targets. A BONES-SEED
initialization drives 29 G1 body motors and bounded corrections to 12 O6
hand targets. Simulation supplies transitions for the world model. The
actor and critic learn through imagined interactions.

[Contact refinement](doc/interaction-policy.md) selects the actor with the
best development score across foundation and continuation. It freezes that
actor, learns a contact-conditioned correction and compares controllers in repeated
simulation rollouts. [Physical calibration](doc/policy.md#calibrate-and-confirm)
then fits hand and wrist feedback with the networks frozen. The same
procedure runs on all four tasks, with separate weights for each scene.

[Simulation results](doc/interaction-policy.md#simulation-results) report
completion and repeatability for the selected controllers.

```bash
source environment/native-policy.sh
python -m yanling train "$DATASET" --check
python -m yanling train "$DATASET" --gpu 0
python -m yanling train "$DATASET" --gpu 0 --refine
```

Set `DATASET` to a prepared `policy.json` in a pipeline run.
See [training inputs](doc/policy.md), [runtime setup](doc/native-policy.md)
and [chair demonstration preparation](doc/video2policy.md).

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
