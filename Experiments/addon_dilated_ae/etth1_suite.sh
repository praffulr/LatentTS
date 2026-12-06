#!/usr/bin/env bash
# [OUR CODE] ETTh1 run plan for addon_dilated_ae, seed 42 (as in the VAE experiments):
# the dilated AE (depthwise dilated temporal filter + paper MLP AE) as the frozen encoder of the
# paper's Stage 2. Portable (Linux/macOS, bash 3.2+). Resumable: finished Stage-2 runs are skipped.
#
#   bash Experiments/addon_dilated_ae/etth1_suite.sh stage1   # train the dilated AE (CPU)
#   bash Experiments/addon_dilated_ae/etth1_suite.sh cpu      # DLinear, 4 horizons
#   bash Experiments/addon_dilated_ae/etth1_suite.sh gpu      # iTransformer, 4 horizons, best device: CUDA > MPS > CPU
#   Overrides: SEEDS="42"  H="96 192 336 720"
#
# Naming (all "dilated_ae"): --encoder dilated_ae, checkpoints runs/checkpoints/dilated_ae_ETTh1_D32_s<seed>/,
# label (--des) dilated_ae in Experiments/results/results.csv.
# Baselines (Original, frozen paper AE: label repro) come from the replication runs.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP="$(cd "$HERE/.." && pwd)"
SEEDS="${SEEDS:-42}"
H="${H:-96 192 336 720}"
CK="$EXP/runs/checkpoints"

wait_for_ae() {   # $1 = seed
  f="$CK/dilated_ae_ETTh1_D32_s$1/stage1_metrics.json"
  until [ -f "$f" ]; do echo "[suite] waiting for $f"; sleep 60; done
}

case "${1:-}" in
  stage1)
    for s in $SEEDS; do
      if [ ! -f "$CK/dilated_ae_ETTh1_D32_s$s/stage1_metrics.json" ]; then
        OMP_NUM_THREADS=2 python "$HERE/train_ae.py" --dataset ETTh1 --seed "$s" --device cpu
      else echo "[suite] dilated_ae s$s exists, skip"; fi
    done ;;
  cpu|gpu)
    if [ "$1" = cpu ]; then MODELS="DLinear"; DEV=cpu; export OMP_NUM_THREADS=4
    else MODELS="iTransformer"; DEV=auto; fi
    for s in $SEEDS; do
      wait_for_ae "$s"
      python "$EXP/tools/sweep.py" --datasets ETTh1 --models $MODELS --modes latent --pred-lens $H \
             --seeds "$s" --device $DEV --des dilated_ae --encoder dilated_ae \
             --encoder-ckpt "$CK/dilated_ae_ETTh1_D32_s{seed}/checkpoint.pth"
    done
    echo "[suite] $1 stream finished" ;;
  *) echo "usage: $0 stage1|cpu|gpu   (optional: SEEDS=\"42\" H=\"96 720\")" >&2; exit 2 ;;
esac
