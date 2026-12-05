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
| `runs/` | **Ours** (outputs) | no | Every trained checkpoint, wandb log, upstream plot and per-run log |
| `results/` | **Ours** (outputs) | no | `results.csv` (one row per run) and the analysis tables |
| `*.md` | **Ours** | yes | `DATASETS.md`, `ADDON_PLAN.md`, this file |

Runs execute the authors' `my_train.py` with `runs/upstream_outputs/` as working directory and `--checkpoints runs/checkpoints/`, so their checkout stays exactly as cloned. `tools/setup.sh` warns if anything inside it was added or changed.

## Environment (Linux and macOS)

```bash
conda env create -f environment.yml      # creates latentts_env
conda activate latentts_env
```

* **macOS (Apple silicon):** works as is; PyTorch uses the MPS GPU.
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
