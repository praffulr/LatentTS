#!/usr/bin/env bash
# [OUR CODE] Full ETTh1 suite: paper AE vs drop-in VAE, 3 seeds, all 6 backbones x 4 horizons.
# Portable (Linux/macOS, bash 3.2+). Every step is resumable: finished runs are skipped.
#
#   bash Experiments/addon_vae_exp1/etth1_suite.sh stage1   # train the VAEs (CPU, ~minutes each)
#   bash Experiments/addon_vae_exp1/etth1_suite.sh cpu      # DLinear, CMoS, TimeBase on CPU
#   bash Experiments/addon_vae_exp1/etth1_suite.sh gpu      # PatchTST, iTransformer, TimeXer on the best device: CUDA > MPS > CPU
#                                                        ('mps' is an old alias of 'gpu')
#
# Seed pairing: VAE seed s is the frozen encoder for Stage-2 seed s.
# Labels (--des) in Experiments/results/results.csv:
#   repro         paper recipe with the authors' shipped AE (and the observation-space baseline)
#   vae_bkl0.01   VAE, beta_kl = 0.01  (main VAE result)
#   vae_bkl0      VAE, beta_kl = 0     (bridge test: should match the AE within seed noise)
#   vae_bkl0.001, vae_bkl0.1  (DLinear only: KL-weight sensitivity)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP="$(cd "$HERE/.." && pwd)"
SEEDS="42 43 44"
H="96 192 336 720"
CK="$EXP/runs/checkpoints"
vae_ckpt() { echo "$CK/VAE_ETTh1_D32_bkl$1_relu_s{seed}/checkpoint.pth"; }   # $1 = beta_kl

wait_for_vaes() {   # $1 = beta_kl
  for s in $SEEDS; do
    f="$CK/VAE_ETTh1_D32_bkl$1_relu_s$s/stage1_metrics.json"
    until [ -f "$f" ]; do echo "[suite] waiting for $f"; sleep 60; done
  done
}

sweep() { python "$EXP/tools/sweep.py" --datasets ETTh1 --pred-lens $H "$@"; }

case "${1:-}" in
  stage1)
    for b in 0.01 0 0.001 0.1; do
      for s in $SEEDS; do
        if [ -f "$CK/VAE_ETTh1_D32_bkl${b}_relu_s$s/stage1_metrics.json" ]; then
          echo "[suite] VAE bkl$b s$s exists, skip"; continue
        fi
        OMP_NUM_THREADS=2 python "$HERE/train_vae.py" --dataset ETTh1 --beta-kl "$b" --seed "$s" --device cpu
      done
    done ;;
  cpu|gpu|mps)
    if [ "$1" = cpu ]; then MODELS="DLinear CMoS TimeBase"; DEV=cpu; export OMP_NUM_THREADS=4
    else MODELS="PatchTST iTransformer TimeXer"; DEV=auto; fi
    # 1) paper recipe, seed 42 (completes the reproduction of Tab. 7)
    sweep --device $DEV --models $MODELS --modes original latent --seeds 42 --des repro
    # 2) main VAE result, 3 seeds
    wait_for_vaes 0.01
    sweep --device $DEV --models $MODELS --modes latent --seeds $SEEDS --des vae_bkl0.01 \
          --encoder vae --encoder-ckpt "$(vae_ckpt 0.01)"
    # 3) paper recipe, seeds 43 and 44 (seed variance of AE and baseline)
    sweep --device $DEV --models $MODELS --modes original latent --seeds 43 44 --des repro
    # 4) bridge test, 3 seeds
    wait_for_vaes 0
    sweep --device $DEV --models $MODELS --modes latent --seeds $SEEDS --des vae_bkl0 \
          --encoder vae --encoder-ckpt "$(vae_ckpt 0)"
    # 5) KL-weight sensitivity (DLinear only, CPU stream)
    if [ "$1" = cpu ]; then
      for b in 0.001 0.1; do
        wait_for_vaes "$b"
        sweep --device cpu --models DLinear --modes latent --seeds $SEEDS --des "vae_bkl$b" \
              --encoder vae --encoder-ckpt "$(vae_ckpt $b)"
      done
    fi
    echo "[suite] $1 stream finished" ;;
  *) echo "usage: $0 stage1|cpu|gpu" >&2; exit 2 ;;
esac
