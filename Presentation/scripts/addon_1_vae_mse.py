"""Slide "Add-on 3: a sampled VAE helps iTransformer most on Electricity and Traffic" (sections/06_addon.tex).

Source: our own runs (not the paper), seed 42, paper protocol:
        Experiments/addon_vae_exp2/results/<dataset>_stage2_mse_mae.csv (written by summarize.py there).
Value:  -dMSE (%) vs. the observation-space Original, MSE averaged over the horizons that were run for
        the Original; a variant that is missing one of those horizons is left out (no bar).
Bars:   frozen AE of the paper, VAE encoding with the posterior mean (exp1), VAE with a posterior sample (exp2).
Output: figures/generated/addon_1_vae_mse.pdf
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from _style import FOURTH, FULL_H, FULL_W, INK, LATENT, THIRD, reduction, save

RESULTS = Path(__file__).resolve().parents[2] / "Experiments" / "addon_vae_exp2" / "results"
DATASETS = [("ETTh1", "ETTh1"), ("electricity", "Electricity"), ("traffic", "Traffic")]   # (file prefix, label)
MODELS = ["DLinear", "iTransformer"]
VARIANTS = [("Frozen AE", "frozen AE (paper)", LATENT),       # (variant in the csv, legend label, colour)
            ("VAE exp1", "VAE, posterior mean", THIRD),
            ("VAE exp2", "VAE, posterior sample", FOURTH)]


def avg_mse(prefix: str) -> dict:
    """{(variant, model): MSE averaged over the Original's horizons}, complete variants only."""
    mse = defaultdict(dict)   # (variant, model) -> {T: mse}
    for r in csv.DictReader(open(RESULTS / f"{prefix}_stage2_mse_mae.csv")):
        mse[(r["variant"], r["model"])][r["T"]] = float(r["mse"])
    out = {}
    for (variant, model), by_t in mse.items():
        horizons = set(mse[("Original", model)])
        if set(by_t) == horizons:
            out[(variant, model)] = float(np.mean([by_t[t] for t in horizons]))
    return out


def main() -> None:
    groups, vals = [], {v: [] for v, _, _ in VARIANTS}
    for prefix, name in DATASETS:
        avg = avg_mse(prefix)
        for m in MODELS:
            groups.append(f"{name}\n{m}")
            for v, _, _ in VARIANTS:
                vals[v].append(reduction(avg[("Original", m)], avg[(v, m)]) if (v, m) in avg else np.nan)
    x, w = np.arange(len(groups)), 0.26
    fig, ax = plt.subplots(figsize=(FULL_W, FULL_H))
    for k, (v, label, colour) in enumerate(VARIANTS):
        ax.bar(x + (k - 1) * w, vals[v], w, color=colour, label=label, edgecolor="white", linewidth=0.8)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x, groups)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("$-\\Delta$MSE vs. original (%)")
    ax.legend(loc="upper left", handlelength=1.0, ncol=3)
    lo, hi = np.nanmin(list(vals.values())), np.nanmax(list(vals.values()))
    ax.set_ylim(min(-5, np.floor(lo / 5) * 5), np.ceil(hi / 5) * 5 + 8)
    save(fig)


if __name__ == "__main__":
    main()
