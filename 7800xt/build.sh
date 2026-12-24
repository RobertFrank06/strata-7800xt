#!/bin/bash
# Builds the engine for Qwen4-35B-A3B on an RX 7800 XT into build-hip/. Needs ROCm (tested: 10.2), cmake and ninja.
set -euo pipefail
ENGINE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROCM="${ROCM:-/opt/rocm}"
# STRATA_GEOMETRY=q4_lite is Qwen4-35B-A3B's shape: a build without it stops with "expert geometry is not whole blocks"
cmake -S "$ENGINE/engine" -B "$ENGINE/build-hip" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_GEOMETRY=q4_lite \
  -DCMAKE_HIP_ARCHITECTURES=gfx1101 -DCMAKE_PREFIX_PATH="$ROCM" -DCMAKE_HIP_COMPILER="$ROCM/llvm/bin/clang++"
nice ninja -C "$ENGINE/build-hip" -j "${JOBS:-14}" strata gfx11_extra_test
"$ENGINE/build-hip/gfx11_extra_test" >/dev/null 2>&1 && echo "settings test: OK"
