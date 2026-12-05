# addon_vae_exp1: drop-in VAE instead of the frozen AutoEncoder

**Only the encoder changes.** Everything else is the paper's protocol, run through
the authors' unchanged `my_train.py`:
- backbones, `L = 720`, horizons
- Stage-2 losses (alpha = 10 `L_Pred`, beta = 15 `L_Align`)
- early stopping, test loop, and the MSE/MAE metrics

| File | Role |
|---|---|
| `vae.py` | `VariationalAutoEncoder`: same widths as the authors' MLP AE (`C -> d_ff -> D`). `encode()` returns the posterior mean, `decode()` maps back, and `.encoder` / `.decoder` exist, so their freeze logic works. |
| `train_vae.py` | Stage 1: the authors' `run_ae.sh` recipe (24-step windows, L1, constant LR, <= 500 epochs, patience 20, seed 42, same batch/LR) plus `beta_kl * KL(q(z|x) || N(0,I))` with warm-up. Writes `checkpoint.pth`, `vae_config.json` and `stage1_metrics.json` to `Experiments/runs/checkpoints/VAE_<data>_D<D>_bkl<beta>_<act>_s<seed>/`. |
| `etth1_suite.sh` | The full ETTh1 run plan (`stage1`, `cpu`, `gpu` streams; `gpu` picks CUDA > MPS > CPU): 4 KL weights x 3 seeds of VAEs, then Stage 2 for all 6 backbones x 4 horizons. Resumable. |
| `summarize.py` | Collects the raw outputs into `results/`. |
| `results/` | Committed snapshot: `stage1_encoders.csv`, `stage2_mse_mae.csv`, `summary.md`. |
| `../tools/upstream_entry.py` | With `LATENTTS_ENCODER=vae`, replaces `my_AE.get_autoencoder` so their `my_train.py` builds our VAE. No upstream file is edited. |
| `../tools/run_repro.py`, `../tools/sweep.py` | `--encoder vae --vae-ckpt <checkpoint.pth>` (sweep: `{seed}` in the path pairs VAE seed s with Stage-2 seed s). |

Raw outputs (VAE checkpoints, per-run logs, `results.csv`) stay in the git-ignored `Experiments/runs/` and `Experiments/results/`.

Stage 2 is deterministic, exactly like the AE: the frozen encoder gives the posterior
mean as the target, and the backbone's prediction is decoded once.

## Quickest run: ETTh1, DLinear, T = 96

```bash
conda activate latentts_env
# 1) Stage 1: train the VAE (~0.3 s/epoch on CPU, stops early)
python Experiments/addon_vae_exp1/train_vae.py --dataset ETTh1 --beta-kl 0.01 --device cpu
# 2) Stage 2: the paper's LatentTSF run, with the VAE as the frozen encoder
python Experiments/tools/run_repro.py --dataset ETTh1 --model DLinear --mode latent --pred-lens 96 \
  --encoder vae --vae-ckpt Experiments/runs/checkpoints/VAE_ETTh1_D32_bkl0.01_relu_s42/checkpoint.pth \
  --device cpu --des vae_bkl0.01
```

Compare with the shipped AE: paper Tab. 7 gives 0.366 MSE / 0.392 MAE, and our reproduction 0.364 MSE.

## Validation order

1. **Bridge:** `--beta-kl 0` should match the AE within seed noise.
2. **KL sweep:** `--beta-kl 0.001 / 0.01 / 0.1`. Reject a VAE whose `stage1_metrics.json` reports few active units.
3. **Signed latent:** `--latent-act none` separates "VAE vs AE" from "non-negative vs signed latent".

Use a distinct `--des` per variant (e.g. `vae_bkl0.01`), so `Experiments/results/results.csv` keeps them apart.
