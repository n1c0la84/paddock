#!/usr/bin/env bash
# Build the Nano libraries without changing the system CUDA installation.
set -euo pipefail
cd "$(dirname "$0")"
out=../bin/nano
mkdir -p "$out"
case "${1:-all}" in
    cpu|gpu|all) ;;
    *) echo "usage: $0 [cpu|gpu|all]" >&2; exit 2 ;;
esac
if [[ ${1:-all} != gpu ]]; then
    "${CC:-gcc}" -std=c11 -O3 -mavx2 -mfma -mno-avxvnni -Wall -Wextra -pthread \
        -fPIC -shared -Wl,-z,defs csrc/nano_cpu.c csrc/nano_io.c ../src/threads.c -lm -o "$out/nano_cpu.so"
fi
if [[ ${1:-all} != cpu ]]; then
    "${NVCC:-nvcc}" -O3 -arch="${CUDA_ARCH:-sm_89}" -shared -Xcompiler=-fPIC \
        csrc/nano_gpu.cu -o "$out/nano_gpu.so"
fi
