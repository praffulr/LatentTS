# addon_vrnn: a VRNN instead of the frozen AE

**Only the encoder changes.** Everything else is the paper's protocol, run through the authors'
unchanged `my_train.py`: Table 5/6 hyperparameters, the authors' train/val/test split, the
Stage-2 losses (α = 10 `L_Pred`, β = 15 `L_Align`) and MSE/MAE.

## What changes

`addon_vrnn/vrnn.py` → `VRNN`, a Variational Recurrent Neural Network. Unlike the AE and the VAEs,
which encode every time step on its own, the VRNN carries an LSTM state through the window:

| | Paper AE / VAE add-ons | VRNN |
|---|---|---|
| Latent of step t depends on | x_t only | x_t and the past, through h_{t-1} |
| Prior | none (AE) / N(0, I) (VAEs) | learned, p(z_t \| h_{t-1}) |
| Posterior | — / q(z_t \| x_t) | q(z_t \| x_t, h_{t-1}) |
| Decoder | deterministic MLP | Gaussian p(x_t \| z_t, h_{t-1}) |
| Recurrence | — | h_t = LSTM([φ_x(x_t), φ_z(z_t)], h_{t-1}) |
| Stage-1 loss | L1 (+ β_KL·KL for the VAEs) | Σ_t KL(q ‖ p) + Gaussian NLL, divided by the window length; no KL weight, no warm-up |
| `encode(x)` used by Stage 2 | latent / posterior mean / posterior sample | posterior samples z_t from the recurrence |
| `decode(z)` used by Stage 2 | MLP per step | generative recurrence with z_t given; the decoder mean x̂_t stands in for x_t in the LSTM update |

Widths: latent D = `d_model` and MLP width = `d_ff` from the paper's per-dataset settings (Table 5),
so Stage 2 accepts the checkpoint; LSTM width defaults to `d_ff`; every MLP has 4 layers.

## Files

Paths are relative to `Experiments/`.

| Path | Role |
|---|---|
| [`addon_vrnn/vrnn.py`](vrnn.py) | `VRNN(enc_in, d_model, d_ff)`: same shapes as the VAEs, (..., C) → (..., D), with the second-to-last dimension read as time; `encode()`, `decode()`, `.encoder` / `.decoder`, like the VAE add-ons |
| [`addon_vrnn/train_vrnn.py`](train_vrnn.py) | Stage 1, kept identical to the VAE trainers where possible: the authors' loaders, split and standardisation, the `run_ae.sh` recipe (constant LR, ≤ 500 epochs, patience 20, same batch/LR), early stopping on validation reconstruction L1. Windows of 720 steps (the Stage-2 input length), every 24 steps |
| [`tools/upstream_entry.py`](../tools/upstream_entry.py) (shared) | With `LATENTTS_ENCODER=vrnn`, replaces `my_AE.get_autoencoder` so the authors' `my_train.py` builds the VRNN from `vrnn_config.json`. No upstream file is edited |
| [`tools/sweep.py`](../tools/sweep.py), [`tools/run_repro.py`](../tools/run_repro.py) (shared) | Stage 2 with `--encoder vrnn --encoder-ckpt <checkpoint.pth>` (sweep: `{seed}` in the path pairs VRNN seed s with Stage-2 seed s) |

## Outputs

| What | Where |
|---|---|
| Stage-1 checkpoints (git-ignored) | `runs/checkpoints/VRNN_<data>_D<D>_s<seed>/`: `checkpoint.pth`, `vrnn_config.json`, `stage1_metrics.json` |
| Stage-2 label in `results/results.csv` (git-ignored) | whatever `--des` you pass; suggested `vrnn` |

## Reproduce

```bash
source .venv/bin/activate        # or: conda activate latentts_env
export WANDB_MODE=offline
# 1) Stage 1: train the VRNN (ETTh1: ~20 s/epoch on CPU)
python Experiments/addon_vrnn/train_vrnn.py --dataset ETTh1 --seed 42 --device cpu
# 2) Stage 2: the paper's LatentTSF runs, with the VRNN as the frozen encoder
python Experiments/tools/sweep.py --datasets ETTh1 --models DLinear --modes latent --pred-lens 96 192 336 720 \
  --seeds 42 --device auto --des vrnn --encoder vrnn \
  --encoder-ckpt "Experiments/runs/checkpoints/VRNN_ETTh1_D32_s{seed}/checkpoint.pth"
```

Any dataset in `tools/run_repro.py`'s `CONFIG` works with `--dataset` / `--datasets`.
Optional Stage-1 flags: `--window` (sequence length, default 720), `--stride` (default 24),
`--rnn-hidden`, `--mlp-layers`, `--epochs`, `--patience`.

## What makes the comparison with the VAEs fair

| Same as the VAEs | Different on purpose |
|---|---|
| data, split, per-channel standardisation (the authors' loaders) | the model and its loss (KL to a learned prior + Gaussian NLL, no KL weight) |
| latent size D and MLP width d_ff (Table 5) | Stage-1 windows: 720 steps every 24, not 24 steps every 1 (see below) |
| LR, batch, ≤ 500 epochs, patience 20, seeds | |
| early stopping on validation reconstruction L1 | |
| Stage 2: the authors' `my_train.py`, losses, metrics | |
| input/output shapes of `encode()`, `decode()`, `forward()` | |
| `stage1_metrics.json`: test L1/MSE, active units (posterior-mean variance > 0.01 on validation), validation KL | |

Why the window differs: the AE and VAEs encode every step on its own, so their window length has
no effect. The VRNN carries state through the window, and Stage 2 runs it over a 720-step input
from h_0 = 0, so it is trained on sequences of that length. With stride 24 each time step appears
in ~30 windows per epoch and an epoch costs about as much as 24-step windows at stride 1.

## Caveats

* **Speed.** The VRNN loops over time steps. Stage 2 encodes 720-step inputs and decodes the
  forecast horizon step by step, so it is much slower than with the AE or VAEs, especially on
  Electricity and Traffic (d_ff = 1024).
* **Capacity.** With the defaults (LSTM width d_ff, 4-layer MLPs) the VRNN has far more
  parameters than the VAEs: 144,334 vs 7,239 on ETTh1. `stage1_metrics.json` records `n_params`;
  `--rnn-hidden` and `--mlp-layers` shrink the VRNN.
* **Forecast windows.** Stage 2 also encodes and decodes the forecast horizon (96–720 steps) from
  h_0 = 0, separately from the input window.
* **Reconstruction in evaluation.** The VAEs reconstruct from the posterior mean in evaluation;
  the VRNN keeps sampling z_t along its recurrence, as in training.
* **Data scaling.** The authors' loaders standardise each channel (zero mean, unit variance);
  the original standalone script used min-max scaling.
* **Stochastic encode.** `encode()` returns posterior samples, so Stage-2 latents are random, as
  in addon_vae_exp2. Seeds are fixed, so runs are reproducible.
