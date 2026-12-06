# addon_vae_exp1: a VAE instead of the frozen AE

**Only the encoder changes.** Everything else is the paper's protocol, run through the authors'
unchanged `my_train.py`: backbones, `L = 720`, horizons, the Stage-2 losses (α = 10 `L_Pred`,
β = 15 `L_Align`), early stopping, the test loop and the MSE/MAE metrics.

## What changes

`addon_vae_exp1/vae.py` → `VariationalAutoEncoder`:

| | Paper AE (`third_party/LatentTSF/my_AE.py`) | exp1 VAE |
|---|---|---|
| Encoder | Linear C→d_ff, ReLU, Linear d_ff→D, ReLU | Linear C→d_ff, ReLU, then two heads: μ = Linear d_ff→D + **ReLU**; log σ² = Linear d_ff→D, **clamped** to [-8, 8] |
| `encode()` used by Stage 2 | the latent | the posterior **mean** μ |
| Decoder | Linear D→d_ff, ReLU, Linear d_ff→C | identical |
| Stage-1 loss | L1 | L1 + β_KL·KL(q(z\|x) ‖ N(0, I)), linear warm-up over 20 epochs |

Stage 2 is deterministic, exactly like the AE: the frozen encoder gives the posterior mean as
the target, and the backbone's prediction is decoded once.

## Files

Paths are relative to `Experiments/`.

| Path | Role |
|---|---|
| [`addon_vae_exp1/vae.py`](vae.py) | `VariationalAutoEncoder`: same widths and interface as the authors' MLP AE (`encode()`, `decode()`, `.encoder` / `.decoder`), so their freeze logic works |
| [`addon_vae_exp1/train_vae.py`](train_vae.py) | Stage 1: the authors' `run_ae.sh` recipe (24-step windows, L1, constant LR, ≤ 500 epochs, patience 20, seed 42, same batch/LR) plus β_KL·KL with warm-up |
| [`addon_vae_exp1/etth1_suite.sh`](etth1_suite.sh) | ETTh1 run plan: `stage1`, `cpu`, `gpu` (CUDA > MPS > CPU): 4 KL weights × 3 seeds of VAEs, then Stage 2 for 6 backbones × 4 horizons. Resumable |
| [`addon_vae_exp1/summarize.py`](summarize.py) | Snapshot into `addon_vae_exp1/results/` |
| [`addon_vae_exp1/results/`](results/) | Committed snapshot: `stage1_encoders.csv`, `stage2_mse_mae.csv`, `summary.md` |
| [`tools/upstream_entry.py`](../tools/upstream_entry.py) (shared) | With `LATENTTS_ENCODER=vae`, replaces `my_AE.get_autoencoder` so the authors' `my_train.py` builds the VAE from the folder named in `vae_config.json`. No upstream file is edited |
| [`tools/sweep.py`](../tools/sweep.py), [`tools/run_repro.py`](../tools/run_repro.py) (shared) | Stage 2 with `--encoder vae --encoder-ckpt <checkpoint.pth>` (sweep: `{seed}` in the path pairs VAE seed s with Stage-2 seed s; `--vae-ckpt` is the older spelling) |

## Outputs

| What | Where |
|---|---|
| Stage-1 checkpoints (git-ignored) | `runs/checkpoints/VAE_<data>_D<D>_bkl<β>_<act>_s<seed>/`: `checkpoint.pth`, `vae_config.json`, `stage1_metrics.json` |
| Stage-2 label in `results/results.csv` (git-ignored) | `vae_bkl<β>`; per-run logs in `runs/logs/vae_bkl<β>/` |
| Snapshot (committed) | `addon_vae_exp1/results/summary.md` |

## What was run

ETTh1, the plan in `addon_vae_exp1/etth1_suite.sh`; see [`results/summary.md`](results/summary.md)
for which variants and backbones finished.

## Reproduce

Quickest run, ETTh1, DLinear, T = 96:

```bash
conda activate latentts_env
# 1) Stage 1: train the VAE (~0.3 s/epoch on CPU, stops early)
python Experiments/addon_vae_exp1/train_vae.py --dataset ETTh1 --beta-kl 0.01 --device cpu
# 2) Stage 2: the paper's LatentTSF run, with the VAE as the frozen encoder
python Experiments/tools/run_repro.py --dataset ETTh1 --model DLinear --mode latent --pred-lens 96 \
  --encoder vae --encoder-ckpt Experiments/runs/checkpoints/VAE_ETTh1_D32_bkl0.01_relu_s42/checkpoint.pth \
  --device cpu --des vae_bkl0.01
```

Compare with the shipped AE: paper Tab. 7 gives 0.366 MSE / 0.392 MAE, and our reproduction 0.364 MSE.

Full plan:

```bash
bash Experiments/addon_vae_exp1/etth1_suite.sh stage1
bash Experiments/addon_vae_exp1/etth1_suite.sh cpu
bash Experiments/addon_vae_exp1/etth1_suite.sh gpu
python Experiments/addon_vae_exp1/summarize.py
```

Validation order:
1. **Bridge:** `--beta-kl 0` should match the AE within seed noise.
2. **KL sweep:** `--beta-kl 0.001 / 0.01 / 0.1`. Reject a VAE whose `stage1_metrics.json` reports few active units.
3. **Signed latent:** `--latent-act none` separates "VAE vs AE" from "non-negative vs signed latent".

Use a distinct `--des` per variant (e.g. `vae_bkl0.01`), so `results/results.csv` keeps them apart.

## Caveats

- Experiment 2 ([`../addon_vae_exp2/`](../addon_vae_exp2/)) changes the mean head, the log-variance clamp and `encode()`; see its README.
