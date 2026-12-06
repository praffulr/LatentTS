#!/usr/bin/env bash
# [OUR CODE] Full Traffic suite (862 channels, the highest-dimensional paper benchmark):
# paper AE vs exp1 VAE (encode = mean) vs exp2 VAE (encode = sample), 6 backbones x 4 horizons, 3 seeds.
# Portable (Linux/macOS, bash 3.2+). Every step is resumable: finished runs are skipped.
#
#   bash Experiments/addon_vae_exp2/traffic_suite.sh stage1   # train exp1 + exp2 Traffic VAEs (CPU, ~30-75 min each)
#   bash Experiments/addon_vae_exp2/traffic_suite.sh cpu      # DLinear, CMoS, TimeBase on CPU
#   bash Experiments/addon_vae_exp2/traffic_suite.sh gpu      # PatchTST, iTransformer, TimeXer on the best device: CUDA > MPS > CPU
#                                                        ('mps' is an old alias of 'gpu')
#   Overrides: SEEDS="42"  H="96 720"  MODELS="DLinear"  STAGE1_EPOCHS=50   (defaults: full plan)
#
# Seed pairing: VAE seed s is the frozen encoder for Stage-2 seed s.
# Labels (--des) in Experiments/results/results.csv:
#   repro         paper recipe with the authors' shipped AE (and the observation-space baseline)
#   vae_bkl0.01   exp1 VAE (ReLU mean, clamped log-variance, encode = posterior mean)
#   vae2_bkl0.01  exp2 VAE (linear mean, unclamped log-variance, encode = posterior sample)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP="$(cd "$HERE/.." && pwd)"
SEEDS="${SEEDS:-42 43 44}"
H="${H:-96 192 336 720}"
STAGE1_EPOCHS="${STAGE1_EPOCHS:-500}"
CK="$EXP/runs/checkpoints"
VAE1="$CK/VAE_traffic_D512_bkl0.01_relu_s{seed}/checkpoint.pth"
VAE2="$CK/VAE2_traffic_D512_bkl0.01_s{seed}/checkpoint.pth"

wait_for_vaes() {   # $1 = seed
  for f in "$CK/VAE_traffic_D512_bkl0.01_relu_s$1/stage1_metrics.json" "$CK/VAE2_traffic_D512_bkl0.01_s$1/stage1_metrics.json"; do
    until [ -f "$f" ]; do echo "[suite] waiting for $f"; sleep 120; done
  done
}

sweep() { python "$EXP/tools/sweep.py" --datasets traffic --pred-lens $H "$@"; }

case "${1:-}" in
  stage1)
    for s in $SEEDS; do
      if [ ! -f "$CK/VAE_traffic_D512_bkl0.01_relu_s$s/stage1_metrics.json" ]; then
        OMP_NUM_THREADS=6 python "$EXP/addon_vae_exp1/train_vae.py" --dataset traffic --beta-kl 0.01 --seed "$s" --epochs "$STAGE1_EPOCHS" --device cpu
      else echo "[suite] exp1 VAE s$s exists, skip"; fi
      if [ ! -f "$CK/VAE2_traffic_D512_bkl0.01_s$s/stage1_metrics.json" ]; then
        OMP_NUM_THREADS=6 python "$HERE/train_vae.py" --dataset traffic --beta-kl 0.01 --seed "$s" --epochs "$STAGE1_EPOCHS" --device cpu
      else echo "[suite] exp2 VAE s$s exists, skip"; fi
    done ;;
  cpu|gpu|mps)
    if [ "$1" = cpu ]; then MODELS="${MODELS:-DLinear CMoS TimeBase}"; DEV=cpu; export OMP_NUM_THREADS=4
    else MODELS="${MODELS:-PatchTST iTransformer TimeXer}"; DEV=auto; fi
    # 1) paper recipe: Original + frozen AE (no VAE needed)
    sweep --device $DEV --models $MODELS --modes original latent --seeds $SEEDS --des repro
    for s in $SEEDS; do
      wait_for_vaes "$s"
      # 2) exp1 VAE: encode = posterior mean
      sweep --device $DEV --models $MODELS --modes latent --seeds "$s" --des vae_bkl0.01 \
            --encoder vae --encoder-ckpt "$VAE1"
      # 3) exp2 VAE: encode = posterior sample (variational inference)
      sweep --device $DEV --models $MODELS --modes latent --seeds "$s" --des vae2_bkl0.01 \
            --encoder vae --encoder-ckpt "$VAE2"
    done
    echo "[suite] $1 stream finished" ;;
  *) echo "usage: $0 stage1|cpu|gpu   (optional: SEEDS=\"42 43\")" >&2; exit 2 ;;
esac
