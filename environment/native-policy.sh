#!/usr/bin/env bash
# Source in a clean shell to keep the scalar 3.3.x runtime off Warp's import path.
_yl_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
_yl_sm="${YANLING_BODYHAND_ROOT:-${_yl_root%/*}/BodyHand}/Body/SuperMimic"
_yl_env=${YANLING_NATIVE_ENV:-$_yl_sm/.deps/native-boneseed}
_yl_src=${BONES_SOURCE:-$_yl_sm/upstream/boneseed-release/src}
if [[ ! -x $_yl_env/bin/python || ! -d $_yl_src/supermimic ]]; then
    printf 'Set YANLING_NATIVE_ENV and BONES_SOURCE for the native policy runtime.\n' >&2
    return 1
fi
export PATH="$_yl_env/bin:$PATH" PYTHONPATH="$_yl_root:$_yl_src"
export PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=disable
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
_yl_cache=${YANLING_CACHE:-${_yl_root%/*}/cache/yanling-native}
mkdir -p "$_yl_cache/tmp" "$_yl_cache/warp" || return 1
export TMPDIR="$_yl_cache/tmp" WARP_CACHE_PATH="$_yl_cache/warp"
export XDG_CACHE_HOME="$_yl_cache" CUDA_CACHE_PATH="$_yl_cache/cuda"
export TORCHINDUCTOR_CACHE_DIR="$_yl_cache/inductor" TRITON_CACHE_DIR="$_yl_cache/triton"
unset _yl_root _yl_sm _yl_env _yl_src _yl_cache
