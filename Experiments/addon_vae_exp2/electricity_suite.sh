#!/usr/bin/env bash
# [OUR CODE] Electricity run plan for experiment 2 (321 channels; Table 5: D = 512, d_ff = 1024), seed 42:
# exp2 VAE (encode = posterior sample) as the frozen encoder of the paper's Stage 2,
# DLinear + iTransformer, T = 96/192/336/720. Portable (Linux/macOS, bash 3.2+). Resumable.
#
#   bash Experiments/addon_vae_exp2/electricity_suite.sh stage1   # train the exp2 VAE
#   bash Experiments/addon_vae_exp2/electricity_suite.sh stage2   # DLinear + iTransformer (waits for Stage 1)
#   Overrides: SEEDS="42"  H="96 192 336 720"  DEV=auto
#
# Stage 1 follows run_ae.sh for Electricity (lr 1e-4, batch 16, L1, <= 500 epochs, patience 20)
# plus beta_kl = 0.01 (20-epoch warm-up). Stage 2 follows Table 6 / the released scripts
# (lr 1e-3, batch 32, window stride 60). Device: best available (CUDA > MPS > CPU).
# Baselines (Original + frozen paper AE, label repro) come from tools/sweep.py, see README.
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
      if [ ! -f "$CK/VAE2_electricity_D512_bkl0.01_s$s/stage1_metrics.json" ]; then
        python "$HERE/train_vae.py" --dataset electricity --beta-kl 0.01 --seed "$s" --device "$DEV"
      else echo "[suite] exp2 VAE s$s exists, skip"; fi
    done ;;
  stage2)
    for s in $SEEDS; do
      f="$CK/VAE2_electricity_D512_bkl0.01_s$s/stage1_metrics.json"
      until [ -f "$f" ]; do echo "[suite] waiting for $f"; sleep 120; done
      python "$EXP/tools/sweep.py" --datasets electricity --models DLinear iTransformer --modes latent \
             --pred-lens $H --seeds "$s" --device "$DEV" --des vae2_bkl0.01 --encoder vae \
             --encoder-ckpt "$CK/VAE2_electricity_D512_bkl0.01_s{seed}/checkpoint.pth"
    done
    echo "[suite] stage2 finished" ;;
  *) echo "usage: $0 stage1|stage2   (optional: SEEDS=\"42\" H=\"96 720\" DEV=auto)" >&2; exit 2 ;;
esac
