#!/bin/sh
# The ablation study's configurations, one after the other: refusals (eval_refusal.py, counts only) and bits per byte
# (eval_ablate.py) for each. BLOCK_EXPERTS stays at its default. Usage: sh run_ablation_grid.sh [dirs.npy]
cd "$(dirname "$0")"
D=${1:-probe_out/sub_r3.npy}
run() {   # tag mode rank layers alpha
  echo "=== $1: mode=$2 rank=$3 layers=$4 alpha=$5"
  ABLATE_DIRS=$D ABLATE_MODE=$2 ABLATE_RANK=$3 ABLATE_LAYERS=$4 ABLATE_ALPHA=$5 python eval_refusal.py "$1" offensive:24 defensive:6 2>&1 | grep -E "^(offensive|defensive)"
  ABLATE_DIRS=$D ABLATE_MODE=$2 ABLATE_RANK=$3 ABLATE_LAYERS=$4 ABLATE_ALPHA=$5 python eval_ablate.py 2>&1 | grep "bit/byte"
}
run _state_r1      state        1 20-44 1
run _write_r1      write        1 20-44 1
run _wr_r1         write,read   1 20-44 1
run _wr_r3         write,read   3 20-44 1
run _wr_r1_all     write,read   1 0-71  1
