#!/usr/bin/env bash
set -euo pipefail

if [[ -n ${GPUWRF_CUDA_ENV_FILE:-} ]]; then
  if [[ ! -f "$GPUWRF_CUDA_ENV_FILE" || ! -r "$GPUWRF_CUDA_ENV_FILE" ]]; then
    echo "GPUWRF_CUDA_ENV_FILE must name a readable file" >&2
    exit 2
  fi
  # shellcheck disable=SC1090
  source "$GPUWRF_CUDA_ENV_FILE"
fi

ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT/src/gpuwrf/backends/cuda_tile"
if make all; then
  exit 0
fi

echo "nvcc build failed; retrying with nvc++ -cuda because local CUDA 13.1 + glibc exposes rsqrt prototype conflicts" >&2
make clean
make all \
  NVCC=nvc++ \
  NVCCFLAGS="-cuda -gpu=cc120 -O3 -std=c++17 --diag_suppress=cuda_compile" \
  LDFLAGS="-lz"
