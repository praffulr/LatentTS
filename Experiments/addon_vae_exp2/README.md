# addon_vae_exp2: variational encode instead of the posterior mean

## What changes from experiment 1

Experiment 2 is experiment 1 ([`../addon_vae_exp1/`](../addon_vae_exp1/)) with **three changes,
all in `vae.py`**:

| | Experiment 1 (`addon_vae_exp1/vae.py`) | Experiment 2 (`addon_vae_exp2/vae.py`) |
|---|---|---|
| 1. Mean head | `Linear` + **ReLU** (non-negative μ, like the AE's latent) | plain `Linear` (signed μ, like the N(0, I) prior) |
| 2. Log-variance head | **clamped** to [-8, 8] | **not clamped** |
| 3. `encode(x)` (used by Stage 2) | returns the posterior **mean** μ | returns a posterior **sample** z = μ + σ·ε (variational inference) |

Everything else is unchanged and follows the paper:
- **Stage 1:** the same trainer, a copy of exp1's `train_vae.py`. L1 reconstruction plus β_KL·KL. β_KL = 0.01 with a linear warm-up over the first 20 epochs, then fixed. Constant LR, up to 500 epochs, patience 20.
- **Stage 2:** the authors' unchanged `my_train.py`, with Table 5/6 hyperparameters, the authors' train/val/test split, the paper's losses (α = 10, β = 15) and MSE/MAE.

Because `my_train.py` calls `encode()` for the inputs Z_X and the targets Z_Y in training, and for Z_X at test time, every Stage-2 latent is a fresh posterior sample. Seeds are fixed, so runs are reproducible.

## Folder layout (exp1 vs exp2)

| Role | Experiment 1 | Experiment 2 |
|---|---|---|
| VAE model | `addon_vae_exp1/vae.py` | `addon_vae_exp2/vae.py` |
| Stage-1 trainer | `addon_vae_exp1/train_vae.py` | `addon_vae_exp2/train_vae.py` (β_KL must be > 0: the log-variance is unclamped) |
| Run plan | `addon_vae_exp1/etth1_suite.sh` | `addon_vae_exp2/traffic_suite.sh` (Traffic), `addon_vae_exp2/electricity_suite.sh` (Electricity); ETTh1 commands below |
| Results snapshot | `addon_vae_exp1/summarize.py` → `results/` | `addon_vae_exp2/summarize.py --dataset <d>` → `results/<d>_*` |
| Extra | | `addon_vae_exp2/plot_curves.py`: train vs validation curves |
| VAE checkpoints (git-ignored) | `runs/checkpoints/VAE_<data>_D<D>_bkl<β>_relu_s<seed>/` | `runs/checkpoints/VAE2_<data>_D<D>_bkl<β>_s<seed>/` |
| Stage-2 label in `results/results.csv` | `vae_bkl<β>` | `vae2_bkl<β>` |

Both experiments go through the same launcher, [`../tools/upstream_entry.py`](../tools/upstream_entry.py). With `--encoder vae --vae-ckpt <checkpoint.pth>`, it reads `vae_config.json` next to the checkpoint and builds the VAE class from the experiment folder named there (`"experiment": "addon_vae_exp2"`). Each `vae.py` is loaded by file path, so the two same-named modules never clash. The authors' code is never edited.

## What was run (seed 42, β_KL = 0.01)

| Dataset | Backbones | Horizons | Stage 1 | Results |
|---|---|---|---|---|
| **ETTh1** (7 channels) | DLinear, iTransformer | 96, 192, 336, 720 | VAE trained to convergence (early stop at 154 epochs) | [`results/ETTh1_summary.md`](results/ETTh1_summary.md) |
| **Traffic** (862 channels) | DLinear, iTransformer | 96, 720 | exp1 and exp2 VAEs **capped at 25 epochs** (one-hour budget) | [`results/traffic_summary.md`](results/traffic_summary.md), [`results/traffic_loss_curves.png`](results/traffic_loss_curves.png) |
| **Electricity** (321 channels) | DLinear, iTransformer | 96, 192, 336, 720 | exp2 VAE trained to convergence on the MPS GPU (early stop at 127 epochs); no exp1 VAE | [`results/electricity_summary.md`](results/electricity_summary.md) |

Each summary compares Original, the frozen shipped AE (paper), the VAE of exp1 and the VAE of exp2, with MSE and MAE per horizon and averages. It also lists the Stage-1 encoders: reconstruction error, active latent dimensions and epochs trained.

## Reproduce

```bash
conda activate latentts_env
# ETTh1: Stage 1, then Stage 2 for DLinear (CPU) and iTransformer (best device: CUDA > MPS > CPU)
python Experiments/addon_vae_exp2/train_vae.py --dataset ETTh1 --beta-kl 0.01 --seed 42 --device cpu
python Experiments/tools/sweep.py --datasets ETTh1 --models DLinear --modes latent --pred-lens 96 192 336 720 \
  --seeds 42 --device cpu --des vae2_bkl0.01 --encoder vae \
  --vae-ckpt "Experiments/runs/checkpoints/VAE2_ETTh1_D32_bkl0.01_s{seed}/checkpoint.pth"
python Experiments/tools/sweep.py --datasets ETTh1 --models iTransformer --modes latent --pred-lens 96 192 336 720 \
  --seeds 42 --device auto --des vae2_bkl0.01 --encoder vae \
  --vae-ckpt "Experiments/runs/checkpoints/VAE2_ETTh1_D32_bkl0.01_s{seed}/checkpoint.pth"

# Traffic, as run (one-hour budget): both VAEs capped at 25 epochs, then all four variants
python Experiments/addon_vae_exp1/train_vae.py --dataset traffic --beta-kl 0.01 --seed 42 --epochs 25 --device cpu
python Experiments/addon_vae_exp2/train_vae.py --dataset traffic --beta-kl 0.01 --seed 42 --epochs 25 --device cpu
SEEDS=42 H="96 720" MODELS="DLinear"      bash Experiments/addon_vae_exp2/traffic_suite.sh cpu
SEEDS=42 H="96 720" MODELS="iTransformer" bash Experiments/addon_vae_exp2/traffic_suite.sh gpu
# full Traffic plan: drop the overrides (3 seeds, 6 backbones, 4 horizons, uncapped VAEs)

# Electricity (Table 5/6 settings, best device): Stage 1, then Stage 2 (waits for Stage 1)
bash Experiments/addon_vae_exp2/electricity_suite.sh stage1
bash Experiments/addon_vae_exp2/electricity_suite.sh stage2

# snapshots and curves
python Experiments/addon_vae_exp2/summarize.py --dataset ETTh1
python Experiments/addon_vae_exp2/summarize.py --dataset traffic
python Experiments/addon_vae_exp2/summarize.py --dataset electricity
python Experiments/addon_vae_exp2/plot_curves.py --dataset traffic
```

The comparison variants (Original and frozen AE, label `repro`; exp1 VAE, label `vae_bkl0.01`) come from the replication runs and experiment 1. `traffic_suite.sh` runs them for Traffic. For Electricity, the DLinear baselines come from the replication runs; the iTransformer ones were added with
`python Experiments/tools/sweep.py --datasets electricity --models iTransformer --modes original latent --pred-lens 96 192 336 720 --seeds 42 --device auto --des repro`.

## Caveats

- **One seed.** Differences of a few percent are within what seed noise could produce.
- **Traffic follows the released scripts:** window stride 60 (192 / 28 / 57 train / val / test windows at T = 96), and lr 5e-4 with 4-step gradient accumulation (the paper's Table 6 says 1e-3). Our Traffic baselines deviate from the paper's Table 7 by up to ±28 %, so compare variants with each other, not with the paper.
- **Missing cells:** exp1 was not run for iTransformer on ETTh1, nor at all on Electricity. The Traffic VAEs were trained for 25 epochs only.
