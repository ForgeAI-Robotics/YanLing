#!/usr/bin/env bash
# One orchestrator; isolate optional animation inference in its installed environment.
_yanling_pipeline_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if ! source "$_yanling_pipeline_root/environment/video2sim.sh"; then
    unset _yanling_pipeline_root
    return 1
fi
_yanling_bodyhand=${YANLING_BODYHAND_ROOT:-${_yanling_pipeline_root%/*}/BodyHand}
export YANLING_HOI_PYTHON="${YANLING_HOI_PYTHON:-$_yanling_bodyhand/HumanReference/.venv/bin/python}"
unset _yanling_pipeline_root _yanling_bodyhand
