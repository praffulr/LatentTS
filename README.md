# LatentTS

Seminar on Foundation Models for Structured Data, University of Freiburg, WS 2026/27.
Prafful Ravuri, Ali Jafari. Supervisor: Omar Swelam.

## Add-On: LatentTSF on 3 New Backbones

- **Report (PDF):** [Report/report.pdf](https://github.com/praffulr/LatentTS/blob/addon_benchmarks/Report/report.pdf), source [Report/report.tex](Report/report.tex)
- **Code:** <https://github.com/praffulr/LatentTS>, branch **`addon_benchmarks`** (the add-on we worked on), folder [`Experiments/addon_benchmarks`](https://github.com/praffulr/LatentTS/tree/addon_benchmarks/Experiments/addon_benchmarks)
- **Base code:** the official LatentTSF repository, <https://github.com/Muyiiiii/LatentTSF> (not included in this repository). The backbones are taken unchanged from its model registry, and every run loads the paper's pre-trained, frozen AutoEncoder.
- **Infrastructure:** SLURM GPU cluster with an NVIDIA RTX 2080 GPU.

The paper presents LatentTSF as backbone-agnostic but tests only Transformer and Linear/MLP backbones. The add-on
trains three backbones from other families (SegRNN, TSMixer, TimeFilter) on the paper's 6 datasets, once in
observation space (Original) and once with LatentTSF (36 runs, lookback 720, horizon 720, one seed each), and
compares their t-SNE embeddings.

To rebuild the report: `cd Report && make` (the results table is generated from the run log by
`python Report/scripts/make_results_table.py`).

### Table 1: Files written or changed for the add-on

All files are in [`Experiments/addon_benchmarks`](https://github.com/praffulr/LatentTS/tree/addon_benchmarks/Experiments/addon_benchmarks).

| File | Content |
|---|---|
| [`my_train.py`](Experiments/addon_benchmarks/my_train.py) | training script of the repository: it should replace the default `my_train.py` script of LatentTSF |
| [`run_train_all.sh`](Experiments/addon_benchmarks/run_train_all.sh) | configures and runs the training script: it should replace the default \texttt{run\_train\_all.sh} script |
| [`tsne_embeddings.py`](Experiments/addon_benchmarks/tsne_embeddings.py) | extracts the embeddings from the checkpoints and plots their t-SNE visualizations |
| [`cuda_test.py`](Experiments/addon_benchmarks/cuda_test.py) | checks that a GPU is visible on the cluster node |
| [`slurm-scripts.zip`](Experiments/addon_benchmarks/slurm-scripts.zip) | SLURM job scripts for the GPU check, the training grid and the t-SNE visualizations |
| [`slurm-logs.zip`](Experiments/addon_benchmarks/slurm-logs.zip) | output and error logs of all SLURM jobs |
| [`zipper.sh`](Experiments/addon_benchmarks/zipper.sh) | packs the four t-SNE plots of one backbone into a zip archive |
| `<backbone>-tsne.zip` | t-SNE plots of SegRNN, TSMixer, TimeFilter and iTransformer: raw data, AE latents, Original and LatentTSF embeddings (Electricity, test split) |

### Table 2: Hyperparameters that differ from the paper

All other settings are as in the paper (its Tab. 5 and 6). The effective batch size (batch size × gradient
accumulation steps) is kept equal, so it is not listed as a change.

| Parameter | Datasets | Paper | Ours |
|---|---|---:|---:|
| Horizon T | all | 96–720 | 720 |
| Learning rate | Traffic | 1e-3 | 5e-4 |
| Patience | Electricity, Traffic | 5 | 10 |
| Window stride | Electricity, Traffic | 60 | 30 |

### Table 3: Hyperparameters of the three new backbones

The paper does not use these backbones, so these settings are ours (or the code defaults).
D\* is the latent dimension of the frozen AutoEncoder (`d_model`): 32 (ETTh1, ETTm1), 64 (ETTh2, ETTm2),
512 (Electricity, Traffic).

| Backbone | Parameter | Value |
|---|---|---:|
| SegRNN | Segment length | 48 |
| | GRU layers | 1 |
| | Hidden width | D\* |
| TSMixer | Mixing blocks | 2 |
| | MLP width | D\* |
| TimeFilter | Patch length (Traffic) | 240 |
| | Patch length (others) | 120 |
| | Encoder layers | 2 |
| | Attention heads | 4 |
| | Feed-forward width | 2D\* |
| | Graph ratio α_G | 0.1 |
| | Routing threshold p | 0.5 |

### Table 4: Results, Original vs. LatentTSF

Test MSE and MAE at horizon T = 720, one seed per run. Δ % is the MSE reduction (Orig. − Latent) / Orig., positive
means LatentTSF is better. The lower value of each Orig./Latent pair is in bold. Source: the run log
[`Presentation/data/addon1_new_backbones_T720.txt`](Presentation/data/addon1_new_backbones_T720.txt).

**LatentTSF lowers the MSE in 12 of 18 combinations, compared with 35 of 36 for the paper's six backbones.**

**SegRNN** (lower MSE with LatentTSF: 5 / 6)

| Dataset (ch.) | MSE Orig. | MSE Latent | Δ % | MAE Orig. | MAE Latent |
|---|---:|---:|---:|---:|---:|
| ETTh1 (7) | 0.567 | **0.483** | +14.9 | 0.529 | **0.493** |
| ETTh2 (7) | 0.446 | **0.434** | +2.6 | 0.478 | **0.454** |
| ETTm1 (7) | 0.437 | **0.435** | +0.6 | 0.446 | **0.440** |
| ETTm2 (7) | 0.384 | **0.374** | +2.7 | 0.412 | **0.398** |
| Electricity (321) | **0.236** | 0.252 | −6.6 | **0.335** | 0.356 |
| Traffic (862) | 0.817 | **0.808** | +1.1 | **0.408** | 0.439 |

**TSMixer** (lower MSE with LatentTSF: 3 / 6)

| Dataset (ch.) | MSE Orig. | MSE Latent | Δ % | MAE Orig. | MAE Latent |
|---|---:|---:|---:|---:|---:|
| ETTh1 (7) | **0.629** | 0.782 | −24.2 | **0.605** | 0.688 |
| ETTh2 (7) | 1.609 | **0.704** | +56.3 | 1.009 | **0.608** |
| ETTm1 (7) | **0.501** | 0.514 | −2.6 | 0.499 | **0.493** |
| ETTm2 (7) | 0.962 | **0.951** | +1.1 | **0.689** | 0.755 |
| Electricity (321) | 0.247 | **0.242** | +2.0 | 0.355 | **0.338** |
| Traffic (862) | **0.527** | 0.659 | −25.1 | **0.396** | 0.401 |

**TimeFilter** (lower MSE with LatentTSF: 4 / 6)

| Dataset (ch.) | MSE Orig. | MSE Latent | Δ % | MAE Orig. | MAE Latent |
|---|---:|---:|---:|---:|---:|
| ETTh1 (7) | **0.453** | 0.459 | −1.3 | **0.471** | 0.477 |
| ETTh2 (7) | 0.446 | **0.403** | +9.6 | 0.470 | **0.441** |
| ETTm1 (7) | 0.432 | **0.410** | +5.0 | 0.425 | **0.413** |
| ETTm2 (7) | 0.365 | **0.354** | +3.1 | 0.399 | **0.380** |
| Electricity (321) | 0.239 | **0.219** | +8.5 | 0.335 | **0.318** |
| Traffic (862) | **0.550** | 0.606 | −10.1 | 0.410 | **0.364** |
