# Experiments

Reproduction of LatentTSF (Yang et al., ICML 2026) and our add-on.

## What is theirs and what is ours

| Path | Owner | Tracked in git | Contents |
|---|---|---|---|
| `third_party/LatentTSF/` | **Authors** (Yang et al., MIT licence; some files CC BY-NC, see their `NOTICE.md`) | no (cloned by `tools/setup.sh`) | Official code at commit `7c8ae94` and the 9 shipped AE checkpoints. **Read-only**: never edited, nothing is written into it. |
| `data/` | Dataset owners (via THUML's Hugging Face mirror) | no | ETT, Electricity, Traffic, Weather, Exchange-rate CSVs |
| `tools/` | **Ours** | yes | `setup.sh` (fetch code + data), `run_repro.py` (portable runner; re-types the authors' per-dataset settings), `sweep.py` (resumable sweeps), `upstream_entry.py` (runs their script unchanged + one PyTorch alias) |
| `analysis/` | **Ours** | yes | Dataset statistics, parameter counts, comparison with the paper's Tab. 7 |
| `addon_vae_exp1/` | **Ours** | yes | Add-on experiment 1: drop-in VAE instead of the frozen AE (code, run suite, results snapshot; see its `README.md`). Imports the authors' modules read-only |
| `addon_vae_exp2/` | **Ours** | yes | Add-on experiment 2: exp1's VAE with three changes (linear mean, unclamped log-variance, `encode()` returns a posterior sample); ETTh1 and Traffic, DLinear + iTransformer, seed 42. Same file layout as exp1 (see its `README.md`) |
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

## Add-on experiments: VAE instead of the frozen AE

Both experiments keep the authors' Stage 2 unchanged and only swap the Stage-1 encoder. They run through the shared launcher `tools/upstream_entry.py`, which loads the `vae.py` of the folder named in each checkpoint's `vae_config.json`.

| | `addon_vae_exp1/` | `addon_vae_exp2/` |
|---|---|---|
| Mean head | Linear + ReLU | plain Linear |
| Log-variance | clamped to [-8, 8] | unclamped |
| `encode()` used by Stage 2 | posterior mean μ | posterior sample μ + σ·ε |
| VAE checkpoints (`runs/checkpoints/`) | `VAE_<data>_D<D>_bkl<β>_relu_s<seed>/` | `VAE2_<data>_D<D>_bkl<β>_s<seed>/` |
| Stage-2 label in `results/results.csv` | `vae_bkl<β>` | `vae2_bkl<β>` |
| Results snapshot | `addon_vae_exp1/results/` | `addon_vae_exp2/results/{ETTh1,traffic}_summary.md` |

Everything else is the same (Stage-1 trainer, β_KL = 0.01 with a 20-epoch warm-up, Table 5/6 hyperparameters for Stage 2). `addon_vae_exp2/README.md` has the full comparison, the run commands and the caveats.
