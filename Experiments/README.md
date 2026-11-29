# Experiments

Reproduction of LatentTSF (Yang et al., ICML 2026) and our add-on.

| File | What |
|---|---|
| `DATASETS.md` | Datasets, splits, window counts, per-dataset configs, known pitfalls |
| `ADDON_PLAN.md` | Plan for Parts R (reproduce), A (latent chaos), B (VAE vs. alignment), C (VRNN) |
| `setup.sh` | Clones the official code at the reviewed commit + downloads datasets |
| `run_repro.py` | Portable runner for the official `my_train.py` (auto CUDA / MPS / CPU) |
| `upstream_entry.py` | Launches upstream scripts unchanged, plus one MPS compatibility alias |
| `third_party/`, `results/` | Created by the scripts; git-ignored |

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
bash Experiments/setup.sh ETTh1
python Experiments/run_repro.py --dataset ETTh1 --model DLinear --mode latent   --pred-lens 96 --epochs 1
python Experiments/run_repro.py --dataset ETTh1 --model DLinear --mode original --pred-lens 96 --epochs 1
cat Experiments/results/results.csv
```

Useful flags: `--seeds 42 43 44`, `--pred-lens 96 336 720`, `--step 1`
(standard stride-1 protocol), `--device cpu`, `--dry-run` (print the
command), and anything after `--` is passed straight to `my_train.py`.

Why not the upstream `run_train.sh`? It needs bash >= 4 and points to
non-existent AE checkpoint folders. Details are in `DATASETS.md` §6.
