# Datasets for reproducing LatentTSF (Yang et al., ICML 2026)

Everything needed to reproduce the numbers in the paper's Tab. 1 / Tab. 7, plus
the two extra datasets we use for the add-on. Facts marked **(code)** were read
from the official repository at commit `7c8ae94`
(`github.com/Muyiiiii/LatentTSF`); facts marked **(paper)** are from the
arXiv v2 PDF; **(ours)** were computed from the split logic below.

## 1. Which datasets

| Dataset | Used in paper | Channels C | Sampling | Content | Original source | Rows in CSV |
|---|---|---|---|---|---|---|
| ETTh1, ETTh2 | Tab. 1, 7 (main) | 7 | 1 h | Electricity-transformer load (6 cols) + oil temperature `OT`, 2 stations, Jul 2016 - Jun 2018 | Zhou et al., AAAI 2021 (`github.com/zhouhaoyi/ETDataset`) | 17,420 (checked) |
| ETTm1, ETTm2 | Tab. 1, 7 | 7 | 15 min | same as ETTh, finer sampling | Zhou et al., 2021 | 69,680 |
| Electricity (ECL) | Tab. 1, 7, Fig. 1 | 321 | 1 h | kWh consumption of 321 clients, 2012-2014 (paper) | UCI ElectricityLoadDiagrams20112014 (Trindade, 2015), preprocessed by Wu et al. (Autoformer, 2021) | 26,304 |
| Traffic | Tab. 1, 7, 15 | 862 | 1 h | Road occupancy of 862 freeway sensors, SF Bay Area, 2015-2016 | Caltrans PeMS, preprocessed by Wu et al. (2021) | 17,544 |
| Weather | listed in Tab. 4 only, **no results reported** | 21 | 10 min | 21 meteorological indicators, Jena, 2020 | Max Planck Institute for Biogeochemistry, preprocessed by Wu et al. (2021) | 52,696 |
| Exchange-rate | not in paper (AE checkpoint shipped) | 8 | 1 day | FX rates of 8 countries, 1990-2016 | Lai et al., SIGIR 2018 (LSTNet), preprocessed by Wu et al. (2021) | 7,588 |

Rows: ETTh1 was verified after download (17,420 data rows). The others are the
standard sizes of these files; `setup.sh` prints the row count of every
download, so compare against this column.

Solar-Energy has a shipped AE checkpoint as well, but the paper reports no
results on it, and the upstream downloader saves it under a different path
than the training script expects (`solar_energy/solar_energy.csv` vs.
`Solar/solar_AL.txt`). We do not use it.

## 2. How to get the exact files

```bash
conda activate latentts_env
bash Experiments/tools/setup.sh                    # all 8 datasets above
bash Experiments/tools/setup.sh ETTh1 weather      # or just a subset
```

Files are fetched from the Hugging Face dataset repo
`thuml/Time-Series-Library`. This is the same source the authors'
`download_datasets.py` uses, so the bytes match the official setup. They are
saved outside the authors' checkout, in the same sub-folders their loaders expect:

```
Experiments/data/
├── ETT-small/{ETTh1,ETTh2,ETTm1,ETTm2}.csv
├── electricity/electricity.csv
├── traffic/traffic.csv
├── weather/weather.csv
└── exchange_rate/exchange_rate.csv
```

CSV layout: first column `date`, then all variables. The last column is the
target `OT`, which matters only for univariate runs; the paper uses `--features M`
(all channels in, all channels out).

## 3. Splits and preprocessing (code)

| Loader | Datasets | Train | Val | Test |
|---|---|---|---|---|
| `Dataset_ETT_hour` | ETTh1/2 | first 12 months (8,640 h) | next 4 months | next 4 months (the remaining ~4 months of the file are unused) |
| `Dataset_ETT_minute` | ETTm1/2 | same months, x4 points | | |
| `Dataset_Custom` | Electricity, Traffic, Weather, Exchange | first 70 % | next 10 % | last 20 % |

* Chronological, no shuffling across splits. Val/test windows start
  `seq_len` steps before the split border, so the first val/test target begins
  right after the previous split ends.
* Z-score normalisation per channel with `StandardScaler` fitted on the
  **training split only**. MSE/MAE are reported on this normalised scale.
* Time features: `timeenc=1` (`--embed timeF`); calendar features are only
  used by backbones that take them.
* Additionally, each backbone uses instance normalisation (`--use_norm 1`,
  RevIN-style) inside the model.

**Note on the paper's Tab. 4.** The split sizes it lists (e.g. ETTh1
8,545 / 2,881 / 2,881) are window counts under the common `L = 96` convention.
The paper trains with `L = 720`, which gives fewer windows (next table).

## 4. Window counts with the paper's protocol (ours)

Lookback `L = 720`. Counts are `(points - L - T) // step + 1` per split.

| Dataset | T | stride 1: train / val / test | stride 60: train / val / test |
|---|---|---|---|
| ETTh1/2 | 96 | 7,825 / 2,785 / 2,785 | - |
| ETTh1/2 | 720 | 7,201 / 2,161 / 2,161 | - |
| ETTm1/2 | 96 | 33,745 / 11,425 / 11,425 | - |
| Electricity | 96 | 17,597 / 2,537 / 5,165 | **294 / 43 / 87** |
| Electricity | 720 | 16,973 / 1,913 / 4,541 | **283 / 32 / 76** |
| Traffic | 96 | 11,465 / 1,661 / 3,413 | **192 / 28 / 57** |
| Traffic | 720 | 10,841 / 1,037 / 2,789 | **181 / 18 / 47** |
| Weather | 96 | 36,072 / 5,175 / 10,444 | - |
| Exchange-rate | 96 | 4,496 / 665 / 1,422 | - |
| Exchange-rate | 720 | 3,872 / 41 / 798 | - |

**Important (code).** The released `run_train.sh` uses `--step 60` for
Electricity, Traffic and Solar. The loaders apply this stride to all three
splits, including test. To reproduce the authors' exact pipeline, keep the
default of `run_repro.py`, which uses their values. To evaluate with the
standard stride-1 protocol, pass `--step 1`. This makes Electricity/Traffic
runs about 60x more expensive. Exchange-rate at `T = 720` has only 41
validation windows, so early stopping there is noisy.

## 5. Per-dataset training configuration (code)

| Dataset | AE `D` / `d_ff` | AE lr / batch | Backbone batch | lr | grad. accum. | step | AE checkpoint folder (in `checkpoints/`) |
|---|---|---|---|---|---|---|---|
| ETTh1 | 32 / 64 | 5e-4 / 32 | 256 | 3e-4 | 1 | 1 | `AutoEncoder_MLP_MAE_ETTh1_AE_ETTh1_ftM_sl24_dm32_dff64_lradj0_Exp-sl24-lr0.0005-500-32bs_0` |
| ETTh2 | 64 / 128 | 5e-4 / 32 | 256 | 3e-4 | 1 | 1 | `..._ETTh2_AE_ETTh2_..._dm64_dff128_...` |
| ETTm1 | 32 / 64 | 5e-4 / 32 | 256 | 3e-4 | 1 | 1 | `..._ETTm1_AE_ETTm1_..._dm32_dff64_...` |
| ETTm2 | 64 / 128 | 5e-4 / 32 | 256 | 3e-4 | 1 | 1 | `..._ETTm2_AE_ETTm2_..._dm64_dff128_...` |
| Electricity | 512 / 1024 | 1e-4 / 16 | 32 | 1e-3 | 1 | 60 | `..._electricity_AE_custom_..._dm512_dff1024_..._Exp-lr0.0001-500-16bs_0` |
| Traffic | 512 / 1024 | 1e-4 / 16 | 32 | 5e-4 (paper: 1e-3) | 4 | 60 | `..._traffic_AE_custom_..._dm512_dff1024_..._Exp-lr0.0001-500-16bs_0` |
| Weather | 64 / 128 | 5e-4 / 32 | 256 | 1e-3 | 1 | 1 | `..._weather_AE_custom_..._dm64_dff128_...` |
| Exchange-rate | 128 / 256 | 5e-4 / 32 | 256 | 1e-3 | 1 | 1 | `..._exchange_rate_AE_custom_..._dm128_dff256_...` |

Common to all datasets: `seq_len 720`, `label_len 0`, `pred_len ∈ {96,192,336,720}`,
`e_layers 2`, `d_layers 1`, `n_heads 4`, `dropout 0.1`, `train_epochs 100`,
`patience 5`, cosine LR schedule, seed 42, `mse_weight 10` (α),
`cosine_weight 15` (β), perceptual and reconstruction weights 0, frozen AE.
The backbone's `d_model` is set to the AE's `D`. Use the same values for the
observation-space baseline: `run_repro.py --mode original` does this.

The AE itself (`run_ae.sh`) is an MLP `C -> d_ff -> D -> d_ff -> C` applied
to every time step, trained on 24-step windows with an L1 loss for up to 500
epochs (patience 20, seed 42). We use the shipped checkpoints.

## 6. Known pitfalls when reproducing

1. **Upstream `run_train.sh` cannot find its own checkpoints.** It builds
   `..._MAE_ETTh1_ETTh1_AE_ETTh1_...`, while the shipped folder is
   `..._MAE_ETTh1_AE_ETTh1_...`. `run_repro.py` uses the shipped layout.
2. **bash 4+ needed** for the upstream `.sh` files (`declare -A`); macOS ships
   3.2. `run_repro.py` avoids bash entirely. The env also provides bash 5:
   run `"$CONDA_PREFIX/bin/bash" run_train.sh`.
3. **wandb >= 0.20 breaks `my_train.py`** (`wandb.Settings(start_method=...)`).
   The env pins `wandb==0.19.11`. Logs stay local with `WANDB_MODE=offline`
   (set by `run_repro.py`).
4. **Apple GPUs.** Upstream calls `torch.backends.mps.empty_cache()`, which does
   not exist. `upstream_entry.py` adds the alias without touching the code.
5. **`--use_gpu` is a `type=bool` flag**, so `--use_gpu False` still means True.
   Select the device with `--gpu_type cuda|mps|cpu` instead; `run_repro.py`
   does this automatically.
6. **No seeds/variance in the paper.** Run at least 3 seeds (`--seeds 42 43 44`)
   before comparing against Tab. 1/7.

## 7. Reference numbers to compare against (paper, avg MSE over 4 horizons)

| | DLinear Orig. | DLinear Latent | iTransformer Orig. | iTransformer Latent | PatchTST Orig. | PatchTST Latent |
|---|---|---|---|---|---|---|
| ETTh1 | 0.428 | 0.411 | 0.485 | 0.441 | 0.437 | 0.409 |
| ETTm1 | 0.358 | 0.349 | 0.373 | 0.365 | 0.357 | 0.355 |
| Electricity | 0.201 | 0.182 | 0.268 | 0.194 | 0.389 | 0.207 |
| Traffic | 0.525 | 0.552 | 0.798 | 0.672 | 0.982 | 0.719 |

Per-horizon values: paper Tab. 7, also transcribed in
`Presentation/scripts/make_figures.py` (`T7`).
