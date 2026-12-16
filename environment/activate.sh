#!/usr/bin/env bash
# Select the animation runtime.
_yanling_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
_yanling_bodyhand=${YANLING_BODYHAND_ROOT:-${_yanling_root%/*}/BodyHand}
_yanling_hoi_activate=${YANLING_HOI_ACTIVATE:-$_yanling_bodyhand/HumanReference/environment/activate.sh}
if ! source "$_yanling_hoi_activate"; then
    printf 'Cannot activate YanLing animation runtime from %s\n' "$_yanling_hoi_activate" >&2
    unset _yanling_root _yanling_bodyhand _yanling_hoi_activate
    return 1
fi
export PYTHONPATH="$_yanling_root${PYTHONPATH:+:$PYTHONPATH}"
export YANLING_HOI_PYTHON="$VIRTUAL_ENV/bin/python"
unset _yanling_root _yanling_bodyhand _yanling_hoi_activate
