#!/usr/bin/env bash
_yanling_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# Reuse installed inference/retarget dependencies; no WholeBody application imports.
_yanling_bodyhand=${YANLING_BODYHAND_ROOT:-${_yanling_root%/*}/BodyHand}
_yanling_sim_activate=${YANLING_SIM_ACTIVATE:-$_yanling_bodyhand/WholeBody/environment/activate.sh}
if ! source "$_yanling_sim_activate"; then
    printf 'Cannot activate YanLing simulation runtime from %s\n' "$_yanling_sim_activate" >&2
    unset _yanling_root _yanling_bodyhand _yanling_sim_activate
    return 1
fi
export PYTHONPATH="$_yanling_root"
export YANLING_ROOT="$_yanling_root"
export WHOLEBODY_CHECKPOINTS="$_yanling_root/checkpoints/video-to-sim/runtime"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
if [[ "$MUJOCO_GL" == egl ]]; then
    export PYOPENGL_PLATFORM=egl
fi
# Per-run YOLO_CONFIG_DIR is set by Video2Sim before importing perception models.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset _yanling_root _yanling_bodyhand _yanling_sim_activate
