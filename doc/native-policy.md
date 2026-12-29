# Native training environment

Use a clean shell at the YanLing root. The tested native environment uses Python 3.12, Torch 2.14.1+cu126, MuJoCo and MuJoCo Warp 3.16.0, Warp 1.18.0+cu12, NumPy 2.5.5 and SciPy 1.18.1. Set `YANLING_NATIVE_ENV` to its virtual environment and `BONES_SOURCE` to the src directory from [the BONES reproduction](https://github.com/CuboiLeo/SuperMimic-Reproduced/tree/3602aed6a397b3202ac052d688d47300f443a3ea). The activation script has local defaults. Do not prepend the older scalar MuJoCo installation to this process.

Register the [BONES-SEED 100K checkpoint](https://github.com/CuboiLeo/SuperMimic-Reproduced/releases/tag/e8-boneseed-100k)
as `checkpoints/policy/e8_boneseed_ckpt_0100000.pt`. The input check
validates its SHA-256. Follow the upstream license for checkpoints, robot
assets and motion data. The video and reconstruction environments have
separate dependencies. The native runtime requires a CUDA device, the
matching mjlab stack and the upstream SuperMimic source. Example rendering
also uses FFmpeg and EGL.

```bash
export YANLING_NATIVE_ENV="$HOME/venvs/yanling-native"
export BONES_SOURCE="$HOME/src/boneseed-release/src"
source environment/native-policy.sh
python -m yanling train "$DATASET" --check
```

Set `DATASET` as described in [the training guide](policy.md).
The CPU planner examples need only the review environment.

## Migration

Use `yanling train` for policy learning. The previous episode trainer
and paired-bank training commands have been retired. The older
`yanling native check TASK BANK` command still verifies paired motor banks.
[Video2Policy](video2policy.md) prepares chair demonstrations independently
of the interaction trainer. Its bank has a different schema.

The earlier training entry points and separate showcase production tools
remain available in [the previous repository snapshot](https://github.com/ForgeAI-Robotics/YanLing/tree/7f47a23e3520b65881697b36a93aaf5923cd7d68e30aae660a9b05955921b9e6).
