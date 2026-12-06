#!/usr/bin/env bash
# [OUR CODE] Electricity run plan for addon_dilated_ae (321 channels; Table 5: D = 512, d_ff = 1024),
# seed 42: the dilated AE as the frozen encoder of the paper's Stage 2,
# DLinear + iTransformer, T = 96/192/336/720. Portable (Linux/macOS, bash 3.2+). Resumable.
#
#   bash Experiments/addon_dilated_ae/electricity_suite.sh stage1   # train the dilated AE
#   bash Experiments/addon_dilated_ae/electricity_suite.sh stage2   # DLinear + iTransformer (waits for Stage 1)
#   Overrides: SEEDS="42"  H="96 192 336 720"  DEV=auto
#
# Device: everything on the best device (CUDA > MPS > CPU). On CPU the depthwise filter of the
# dilated encoder is ~100x slower than on a GPU at 321 channels (measured: ~700 s vs ~5 s per epoch).
# Stage 1 follows run_ae.sh for Electricity (lr 1e-4, batch 16, L1, <= 500 epochs, patience 20).
# Stage 2 follows Table 6 / the released scripts (lr 1e-3, batch 32, window stride 60).
# Naming (all "dilated_ae"): --encoder dilated_ae, checkpoints runs/checkpoints/dilated_ae_electricity_D512_s<seed>/,
# label (--des) dilated_ae. Baselines (Original + frozen paper AE, label repro) come from tools/sweep.py, see README.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP="$(cd "$HERE/.." && pwd)"
SEEDS="${SEEDS:-42}"
H="${H:-96 192 336 720}"
DEV="${DEV:-auto}"
CK="$EXP/runs/checkpoints"

case "${1:-}" in
  stage1)
    for s in $SEEDS; do
      if [ ! -f "$CK/dilated_ae_electricity_D512_s$s/stage1_metrics.json" ]; then
        python "$HERE/train_ae.py" --dataset electricity --seed "$s" --device "$DEV"
      else echo "[suite] dilated_ae s$s exists, skip"; fi
    done ;;
  stage2)
    for s in $SEEDS; do
      f="$CK/dilated_ae_electricity_D512_s$s/stage1_metrics.json"
      until [ -f "$f" ]; do echo "[suite] waiting for $f"; sleep 120; done
      python "$EXP/tools/sweep.py" --datasets electricity --models DLinear iTransformer --modes latent \
             --pred-lens $H --seeds "$s" --device "$DEV" --des dilated_ae --encoder dilated_ae \
             --encoder-ckpt "$CK/dilated_ae_electricity_D512_s{seed}/checkpoint.pth"
    done
    echo "[suite] stage2 finished" ;;
  *) echo "usage: $0 stage1|stage2   (optional: SEEDS=\"42\" H=\"96 720\" DEV=auto)" >&2; exit 2 ;;
esac
