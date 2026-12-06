# Experiments

Reproduction of LatentTSF (Yang et al., ICML 2026) and our add-on experiments.

## What is theirs and what is ours

| Path | Owner | Tracked in git | Contents |
|---|---|---|---|
| `third_party/LatentTSF/` | **Authors** (Yang et al., MIT licence; some files CC BY-NC, see their `NOTICE.md`) | no (cloned by `tools/setup.sh`) | Official code at commit `7c8ae94` and the 9 shipped AE checkpoints. **Read-only**: never edited, nothing is written into it. |
| `data/` | Dataset owners (via THUML's Hugging Face mirror) | no | ETT, Electricity, Traffic, Weather, Exchange-rate CSVs |
| `tools/` | **Ours** | yes | `setup.sh` (fetch code + data), `run_repro.py` (portable runner; re-types the authors' per-dataset settings), `sweep.py` (resumable sweeps), `upstream_entry.py` (runs their script unchanged + one PyTorch alias; swaps in an add-on encoder with `--encoder vae` / `dilated_ae`) |
| `analysis/` | **Ours** | yes | Dataset statistics, parameter counts, comparison with the paper's Tab. 7 |
| `addon_vae_exp1/` | **Ours** | yes | Add-on 1: a VAE instead of the frozen AE (`encode()` = posterior mean); ETTh1 |
| `addon_vae_exp2/` | **Ours** | yes | Add-on 2: exp1's VAE with a linear mean, unclamped log-variance and `encode()` = posterior sample; ETTh1, Traffic, Electricity |
| `addon_dilated_ae/` | **Ours** | yes | Add-on 3: dilated depthwise temporal filter + the paper's per-step MLP AE (23-step receptive field); ETTh1, Electricity |
| `runs/` | **Ours** (outputs) | no | Every trained checkpoint, wandb log, upstream plot and per-run log |
| `results/` | **Ours** (outputs) | no | `results.csv` (one row per run) and the analysis tables |
| `*.md` | **Ours** | yes | `DATASETS.md`, `ADDON_PLAN.md`, this file |

Runs execute the authors' `my_train.py` with `runs/upstream_outputs/` as working directory and `--checkpoints runs/checkpoints/`, so their checkout stays exactly as cloned. `tools/setup.sh` warns if anything inside it was added or changed.

## Environment (Linux and macOS)

```bash
conda env create -f environment.yml      # creates latentts_env
conda activate latentts_env
```

* **Device choice:** `--device auto` (default) uses CUDA if present, else the Apple MPS GPU, else the CPU. An explicit `--device cuda` or `mps` that the machine lacks falls back along the same order with a warning.
* **macOS (Apple silicon):** works as is; `auto` selects the MPS GPU.
* **Linux + NVIDIA GPU:** the default PyPI `torch` wheel ships with CUDA. If
  your driver needs a specific CUDA build, reinstall torch from the matching
  index after creating the env, e.g.
  `pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu124`.
  Check the driver with `python -c "import torch; print(torch.cuda.is_available())"`.
* **CPU only:** works everywhere (`--device cpu`); fine for the ETT/Weather/Exchange smoke runs.

## Quick start

```bash
bash Experiments/tools/setup.sh ETTh1
python Experiments/tools/run_repro.py --dataset ETTh1 --model DLinear --mode latent   --pred-lens 96 --epochs 1
python Experiments/tools/run_repro.py --dataset ETTh1 --model DLinear --mode original --pred-lens 96 --epochs 1
cat Experiments/results/results.csv
```

Useful flags: `--seeds 42 43 44`, `--pred-lens 96 336 720`, `--step 1`
(standard stride-1 protocol), `--device cpu`, `--dry-run` (print the
command), and anything after `--` is passed straight to `my_train.py`.

Why not the upstream `run_train.sh`? It needs bash >= 4 and points to
non-existent AE checkpoint folders. Details are in `DATASETS.md` §6.

## Add-on experiments: other encoders instead of the frozen AE

Every add-on keeps the authors' Stage 2 unchanged and only swaps the Stage-1 encoder. Each lives
in its own folder with the same layout; its `README.md` has the details, sources, run commands
and caveats.

| Role | `addon_vae_exp1/` | `addon_vae_exp2/` | `addon_dilated_ae/` |
|---|---|---|---|
| Encoder class | `vae.py` | `vae.py` | `dilated_ae.py` |
| Stage-1 trainer | `train_vae.py` | `train_vae.py` | `train_ae.py` |
| Run plans | `etth1_suite.sh` | `traffic_suite.sh`, `electricity_suite.sh` | `etth1_suite.sh`, `electricity_suite.sh` |
| Snapshot | `summarize.py` → `results/` | `summarize.py` → `results/`; `plot_curves.py` | `summarize.py` → `results/` |
| Stage 2 (shared) | `tools/sweep.py --encoder vae` | `tools/sweep.py --encoder vae` | `tools/sweep.py --encoder dilated_ae` |
| Config next to `checkpoint.pth` | `vae_config.json` | `vae_config.json` | `ae_config.json` |
| Checkpoints (`runs/checkpoints/`) | `VAE_<data>_D<D>_bkl<β>_relu_s<seed>/` | `VAE2_<data>_D<D>_bkl<β>_s<seed>/` | `dilated_ae_<data>_D<D>_s<seed>/` |
| Stage-2 label in `results/results.csv` | `vae_bkl<β>` | `vae2_bkl<β>` | `dilated_ae` |

Stage 2 for every add-on: `tools/sweep.py` (or `tools/run_repro.py`) with
`--encoder vae|dilated_ae --encoder-ckpt <checkpoint.pth>` builds the paper's command (Table 5/6) and
launches it through `tools/upstream_entry.py`. That launcher replaces `my_AE.get_autoencoder`, so
the authors' `my_train.py` builds the class named in the config next to the checkpoint, loaded
by file path from the add-on folder. No upstream file is edited.
