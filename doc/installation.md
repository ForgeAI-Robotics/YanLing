# Installation profiles

Run from the root of a source checkout on Linux. Each profile has its own
interpreter. The review lock does not install GPU inference libraries.

| Workflow | Runtime | Verify |
|---|---|---|
| Planning and CPU review | Python 3.10 and [review.lock](../environment/review.lock) | `python scripts/check_runtime.py review` |
| Local video import | Python, FFmpeg and ffprobe | [Offline import check](development/verification.md#smoke-test-and-run-audit) |
| Animation | [HOIfHLI runtime and model registry](text-to-video/models.md) | Set `YANLING_HOI_PYTHON` to its interpreter |
| Reconstruction | [GPU setup and UMR builder](video-to-sim/models-and-api.md) | `python scripts/check_runtime.py video` |
| Paired training | [Native runtime](native-policy.md), BONES-SEED, CUDA and MuJoCo Warp | `python -m yanling native check chair "$BANK"` |

Copy configuration values from [the environment template](../config/api.env.example)
into your own shell only for the services you plan to use. No cloud access is
needed for the first two workflows. Set the interpreter paths described in
[the pipeline guide](pipeline.md#setup) before activating the GPU pipeline.
Keep licensed dependencies outside version control and use the [release
scope](release.md) to check what must be supplied separately.
