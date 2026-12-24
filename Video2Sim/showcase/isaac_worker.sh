#!/usr/bin/env bash
# Run on the RTX host in the directory containing the staged replay inputs.
set -eu
: "${RENDER_ASSETS:?Set RENDER_ASSETS to the read-only USD package root}"
gpu=$(nvidia-smi --id="$1" --query-gpu=uuid --format=csv,noheader)
dir="worker$1"
mkdir -p "$dir"/{home,kit,data,logs}
launcher=()
if ! docker info >/dev/null 2>&1; then launcher=(sudo -n); fi
"${launcher[@]}" docker run --rm --init --runtime=runc --device "nvidia.com/gpu=$gpu" \
 --name "yanling-rtx-$1" --user "$(id -u):$(id -g)" --network=none \
 --cpus=10 --memory=32g --shm-size=3g -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES=0 \
 -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e OMNI_KIT_ACCEPT_EULA=YES \
 -e HOME="/work/$dir/home" -e USER="$(id -un)" -e LOGNAME="$(id -un)" -e QUEUE="$dir" \
 -v "$PWD:/work" -v "$RENDER_ASSETS/assets:/assets:ro" -v "$RENDER_ASSETS/old:/old:ro" \
 -v /etc/passwd:/etc/passwd:ro -v "$PWD/$dir/data:/isaac-sim/kit/data" \
 -v "$PWD/$dir/logs:/isaac-sim/kit/logs" -v "$PWD/$dir/kit:/isaac-sim/kit/cache" \
 --entrypoint /isaac-sim/python.sh nvcr.io/nvidia/isaac-sim:4.5.0 /work/isaac_worker.py
