# addon_dilated_ae: a dilated temporal encoder instead of the frozen AE

**Only the encoder changes.** The paper's frozen AE encodes each time step on its own
(channels C → D). This add-on's encoder also looks at **neighbouring time steps**. Everything
else is the paper's protocol, run through the authors' unchanged `my_train.py`: Table 5/6
hyperparameters (including `--d_model`), the authors' split, the Stage-2 losses (α = 10, β = 15),
the test loop and MSE/MAE.

## What changes

`addon_dilated_ae/dilated_ae.py` → `DilatedDepthwiseAutoEncoder`:

| | Paper AE (`third_party/LatentTSF/my_AE.py`) | Dilated AE |
|---|---|---|
| Encoder | Linear C→d_ff, ReLU, Linear d_ff→D, ReLU | **4 residual blocks** `h ← h + GELU(DepthwiseConv1d_d(h))` (k = 3, dilations 1, 2, 4, 4, groups = C, zero-initialised, non-causal "same" padding), then Linear C→d_ff, ReLU, Linear d_ff→D, **no final ReLU** |
| Each latent step sees | 1 step | 23 steps (1 + 2·(1+2+4+4); about a day of hourly data, inside the 24-step Stage-1 windows) |
| Latent | (B, L, D), z ≥ 0 | (B, L, D) for any L, signed |
| Decoder | Linear D→d_ff, ReLU, Linear d_ff→C | identical |
| Parameters | ETTh1: 5,159 | paper AE + 4·(3C + C); ETTh1: 5,271 |

The filter is time-only and per channel (channels are mixed afterwards by the MLP, per step).
It starts as the identity, so at initialisation the encoder *is* the paper's per-step AE
without its final ReLU.

**Why not the authors' temporal AE** (`third_party/LatentTSF/my_temporal_AE.py`, not used): it
compresses time per channel (L → D) with a fixed input length. Stage 2 encodes both the 720-step
input and the T-step target with one frozen encoder, so encoding the target fails (`96 vs 720`).
A drop-in encoder must keep the length and accept any length, which allows only local context
along time.

## Sources of the components

The combination is ours (not from a paper); each component follows a published design:

| Component | Source |
|---|---|
| Per-step MLP AE C→d_ff→D, frozen, Stage 2 | LatentTSF (the paper under study) |
| Dilated convolutions to grow the receptive field without pooling | Yu & Koltun, *Multi-Scale Context Aggregation by Dilated Convolutions*, ICLR 2016 (arXiv:1511.07122) |
| Doubling dilation schedule 1, 2, 4, … in a stack of small-kernel convolutions on sequences | van den Oord et al., *WaveNet*, arXiv:1609.03499 (2016); Bai, Kolter & Koltun, *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling* (TCN), arXiv:1803.01271 (2018) |
| Depthwise (per-channel) convolution | Chollet, *Xception*, CVPR 2017 (arXiv:1610.02357); Howard et al., *MobileNets*, arXiv:1704.04861 (2017) |
| Depthwise convolution along time, per variable, in time-series models | Luo & Wang, *ModernTCN*, ICLR 2024 |
| Channel-independent temporal processing | Nie et al., *PatchTST*, ICLR 2023 (arXiv:2211.14730) |
| Residual connection | He et al., *Deep Residual Learning*, CVPR 2016 (arXiv:1512.03385) |
| Residual branch initialised to zero, so the block starts as the identity | Goyal et al., arXiv:1706.02677 (2017, zero-init BN γ); Bachlechner et al., *ReZero*, UAI 2021 (arXiv:2003.04887) |
| GELU | Hendrycks & Gimpel, arXiv:1606.08415 (2016) |

Our own choices, not taken from a source: the schedule **(1, 2, 4, 4)**, i.e. doubling stopped
at 4 and 4 repeated, so that the receptive field (23) fits in the 24-step Stage-1 windows
(1, 2, 4, 8 would give 31); four blocks; kernel 3; non-causal padding (WaveNet and TCN are
causal; here the whole window is observed); dropping the final encoder ReLU.

## Files

One name throughout: **`dilated_ae`** is the `--encoder` value, the checkpoint-folder prefix, the
Stage-2 label (`--des`) and the module (`dilated_ae.py`). Paths are relative to `Experiments/`.

| Path | Role |
|---|---|
| [`addon_dilated_ae/dilated_ae.py`](dilated_ae.py) | `DilatedDepthwiseAutoEncoder` (with `DilatedTemporalFilter`): same interface as the authors' MLP AE (`encode()`, `decode()`, `.encoder` / `.decoder`), so their freeze logic works |
| [`addon_dilated_ae/train_ae.py`](train_ae.py) | Stage 1: the authors' `run_ae.sh` recipe (24-step windows, L1, Adam lr 5e-4 / batch 32, Electricity and Traffic lr 1e-4 / batch 16, constant LR, ≤ 500 epochs, patience 20, seed 42) |
| [`addon_dilated_ae/etth1_suite.sh`](etth1_suite.sh) | ETTh1 run plan: `stage1` (CPU), `cpu` (DLinear), `gpu` (iTransformer; CUDA > MPS > CPU). Resumable |
| [`addon_dilated_ae/electricity_suite.sh`](electricity_suite.sh) | Electricity run plan: `stage1`, `stage2`, on the best device (the depthwise filter is ~100× slower on CPU at 321 channels). Resumable |
| [`addon_dilated_ae/summarize.py`](summarize.py) | Snapshot into `addon_dilated_ae/results/`: Original vs frozen AE vs dilated AE |
| [`addon_dilated_ae/results/`](results/) | Committed snapshot per dataset: `<data>_stage1_encoders.csv`, `<data>_stage2_mse_mae.csv`, `<data>_summary.md` |
| [`tools/upstream_entry.py`](../tools/upstream_entry.py) (shared) | With `LATENTTS_ENCODER=dilated_ae`, replaces `my_AE.get_autoencoder` so the authors' `my_train.py` builds the class named in `ae_config.json` (`experiment` / `module` / `class`). No upstream file is edited |
| [`tools/sweep.py`](../tools/sweep.py), [`tools/run_repro.py`](../tools/run_repro.py) (shared) | Stage 2 with `--encoder dilated_ae --encoder-ckpt <checkpoint.pth>` (sweep: `{seed}` in the path pairs Stage-1 seed s with Stage-2 seed s) |

## Outputs

| What | Where |
|---|---|
| Stage-1 checkpoints (git-ignored) | `runs/checkpoints/dilated_ae_<data>_D<D>_s<seed>/`: `checkpoint.pth`, `ae_config.json`, `stage1_metrics.json` |
| Stage-2 label in `results/results.csv` (git-ignored) | `dilated_ae`; per-run logs in `runs/logs/dilated_ae/` |
| Snapshot (committed) | `addon_dilated_ae/results/<data>_summary.md` |

## What was run (seed 42)

| Dataset | Backbones | Horizons | Stage 1 | Results |
|---|---|---|---|---|
| **ETTh1** (7 channels) | DLinear, iTransformer | 96, 192, 336, 720 | CPU; early stop at 93 epochs | [`results/ETTh1_summary.md`](results/ETTh1_summary.md) |
| **Electricity** (321 channels) | DLinear, iTransformer | 96, 192, 336, 720 | MPS GPU; early stop at 71 epochs | [`results/electricity_summary.md`](results/electricity_summary.md) |

## Reproduce

```bash
conda activate latentts_env
# ETTh1
bash Experiments/addon_dilated_ae/etth1_suite.sh stage1   # Stage 1, CPU
bash Experiments/addon_dilated_ae/etth1_suite.sh cpu      # DLinear      (waits for Stage 1)
bash Experiments/addon_dilated_ae/etth1_suite.sh gpu      # iTransformer (waits for Stage 1)
# Electricity (Table 5/6: D = 512, d_ff = 1024; Stage 1 lr 1e-4 / batch 16; Stage 2 lr 1e-3 / batch 32 / stride 60)
bash Experiments/addon_dilated_ae/electricity_suite.sh stage1
bash Experiments/addon_dilated_ae/electricity_suite.sh stage2
# snapshots
python Experiments/addon_dilated_ae/summarize.py --dataset ETTh1
python Experiments/addon_dilated_ae/summarize.py --dataset electricity
```

Single Stage-2 run, as the suites issue it:

```bash
python Experiments/tools/sweep.py --datasets ETTh1 --models DLinear --modes latent --pred-lens 96 \
  --seeds 42 --device cpu --des dilated_ae --encoder dilated_ae \
  --encoder-ckpt "Experiments/runs/checkpoints/dilated_ae_ETTh1_D32_s{seed}/checkpoint.pth"
```

The baselines (Original and the frozen paper AE, label `repro`) come from the replication runs.
iTransformer on Electricity was added with
`python Experiments/tools/sweep.py --datasets electricity --models iTransformer --modes original latent --pred-lens 96 192 336 720 --seeds 42 --device auto --des repro`.

## Caveats

- **One seed.** Differences of a few percent are within what seed noise could produce.
- **Electricity follows the released scripts:** window stride 60 for Stage 2.
