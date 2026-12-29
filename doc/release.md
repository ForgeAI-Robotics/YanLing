# Source release scope

Use the extracted directory as a source checkout. Keep its prompts, configuration,
scripts and environment files together. Run commands from the root. A standalone
wheel and a hardware deployment package are outside this distribution.

| Interface | What the source provides | What you must supply |
|---|---|---|
| Local video handoff | Import, media checks and run manifests | FFmpeg, ffprobe and an authorized video or synthetic test pattern |
| CPU review | Support fitting, approach edits and continuity checks | [CPU lock](../environment/review.lock) and a compatible exported scene for real inputs |
| Search and video generation | Provider adapters, ranking and prompt templates | Selected provider account or CLI, network access and permission to use retrieved media |
| Interaction animation | Planning, motion fitting and contact checks | [Model registry](text-to-video/models.md), upstream HOIfHLI runtime, body models, hand weights and GPU environment |
| Video2Sim | Input adapters, reconstruction, retargeting and replay | [Simulation resources](video-to-sim/models-and-api.md), including the compatible UMR runtime, licensed G1/O6 assets and model exports |
| DataAugment | Approach planning and replay checks | Accepted scene and reference. Review outputs alone do not establish motor feasibility |
| Policy | Demonstration preparation and object-conditioned joint learning | [BONES-SEED runtime](native-policy.md), CUDA, weights and [verified reference data](policy.md) |

## Reproduction limits

The tested retargeting environment uses a separately built
`wholebody_umr` 0.1.0 Python package. Its wheel is not distributed here.
A generic SMPL-X installation does not provide its four retargeting modules.
The simulation version list records tested versions, not a complete installer.
The standalone [chair pilot](video2policy.md) requires a matching calibrated
scene. Its calibration file contains numerical settings, not a reconstruction.
The private cache used to validate it is absent. Training consumes a prepared scene and motion bundle.
The public adapters share a learning procedure and require compatible scene topology. Do not infer hardware readiness from a replay.

## Resources and privacy

- The local handoff and CPU review do not require cloud services. External
  routes can submit prompts, selected video frames and scene information to
  a provider. Review the selected route before processing private footage.
- Set credentials in your shell. Only [empty examples](../config/api.env.example)
  are included. Keep logs, cached responses, credentials and run manifests private.
- Load only trusted checkpoints, numeric templates, upstream Python runtimes
  and prepared scene bundles. Some legacy loaders require pickle-compatible
  files. The archive checksum verifies file integrity, not third-party provenance.
- Obtain assets and model weights directly from authorized sources. See the
  model and simulation guides for upstream references and version identifiers.
  No third-party redistribution rights are asserted here.

## Provenance

The motion, support and replay components incorporate work from the earlier
WholeBody research code. The project software is distributed under [Apache-2.0](../LICENSE). See [NOTICE](../NOTICE). The source archive includes the interface code and
the following dependency notices. These notices apply to their respective
upstream components, not to YanLing as a whole.

| Component | Integration | Notice |
|---|---|---|
| UMR | [Local wheel builder](video-to-sim/models-and-api.md#build-the-umr-adapter-independently), pinned sources and resource hashes | [UMR](../third_party_licenses/UMR.txt) |
| CHORD | External hand reconstruction interface | [CHORD](../third_party_licenses/CHORD.txt) |
| BONES-SEED | External tracker and native dynamics modules | [BONES-SEED](../third_party_licenses/BONES-SEED.txt) |
