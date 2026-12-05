#!/usr/bin/env python
"""[OUR CODE] Epoch-wise training vs validation loss for the Traffic runs of experiment 2.

Parses the per-run logs written by tools/sweep.py (Experiments/runs/logs/<des>/<tag>.log), i.e. the
authors' my_train.py output, for the four variants: Original and frozen AE (des repro), exp1 VAE
(vae_bkl0.01) and exp2 VAE (vae2_bkl0.01).

Plotted on the SAME scale for every variant: MSE of the forecast in observation space.
  * validation: my_train.py's "Valid Loss" (the early-stopping signal)
  * training:   Original -> "Train Loss" (observation-space MSE);
                latent   -> "Perceptual" (MSE of the decoded forecast on the training batches; logged
                            although its loss weight is 0). The latent objective itself
                            (alpha*MSE + beta*cos in latent space) is on another scale and not plotted.
  * marker: the epoch whose checkpoint was kept (last "Validation loss decreased").

  python Experiments/addon_vae_exp2/plot_curves.py [--dataset traffic] [--seed 42]
  -> Experiments/addon_vae_exp2/results/<dataset>_loss_curves.{png,pdf}
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
import run_repro as rr  # noqa: E402

VARIANTS = [  # (label, log folder, mode prefix, colour)
    ("Original", "repro", "original", "#D2632B"),
    ("Frozen AE (paper)", "repro", "latent", "#8A8F98"),
    ("VAE exp1 (encode = mean)", "vae_bkl0.01", "latent", "#8E9BCF"),
    ("VAE exp2 (encode = sample)", "vae2_bkl0.01", "latent", "#334A9B"),
]


def parse(log: Path) -> dict:
    train, valid, best = {}, {}, None
    epoch = None
    for line in log.read_text(errors="replace").splitlines():
        if m := re.match(r"Epoch: (\d+), cost time", line):
            epoch = int(m[1])
        elif (m := re.match(r"Train Loss: ([\d.eE+-]+)", line)) and epoch:
            train.setdefault(epoch, float(m[1]))          # Original: observation-space MSE
        elif (m := re.match(r"\s+Perceptual: ([\d.eE+-]+)", line)) and epoch:
            train[epoch] = float(m[1])                      # latent: decoded MSE replaces the latent loss
        elif m := re.match(r"Epoch: (\d+), Valid Loss: ([\d.eE+-]+)", line):
            valid[int(m[1])] = float(m[2])
        elif line.startswith("Validation loss decreased") and epoch:
            best = epoch
    return {"train": train, "valid": valid, "best": best}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="traffic")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    ds = rr.CONFIG[a.dataset.lower()]["ae_name"]
    logs = rr.RUNS / "logs"
    cells = sorted({(m, int(t)) for p in logs.glob(f"*/*_{ds}_pl*_s{a.seed}.log")
                    for m, t in [re.match(rf"\w+?_(\w+)_{ds}_pl(\d+)_s", p.name).groups()]})
    cells = [c for c in cells if all((logs / f / f"{mode}_{c[0]}_{ds}_pl{c[1]}_s{a.seed}.log").exists()
                                     for _, f, mode, _ in VARIANTS)]
    if not cells:
        sys.exit(f"no complete set of logs for {ds}, seed {a.seed}")

    fig, axes = plt.subplots(len(VARIANTS), len(cells), figsize=(3.6 * len(cells), 2.5 * len(VARIANTS)),
                             sharex="col", squeeze=False)
    for j, (model, horizon) in enumerate(cells):
        for i, (label, folder, mode, colour) in enumerate(VARIANTS):
            ax = axes[i][j]
            c = parse(logs / folder / f"{mode}_{model}_{ds}_pl{horizon}_s{a.seed}.log")
            ep_t, ep_v = sorted(c["train"]), sorted(c["valid"])
            ax.plot(ep_t, [c["train"][e] for e in ep_t], "--", color=colour, lw=1.2, label="train")
            ax.plot(ep_v, [c["valid"][e] for e in ep_v], "-", color=colour, lw=1.6, label="validation")
            if c["best"] in c["valid"]:
                ax.plot(c["best"], c["valid"][c["best"]], "o", color="black", ms=4, zorder=5, label="kept epoch")
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(f"{model}, T = {horizon}", fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{label}\nMSE", fontsize=8)
            if i == len(VARIANTS) - 1:
                ax.set_xlabel("epoch")
            if i == 0 and j == len(cells) - 1:
                ax.legend(fontsize=7, loc="upper right")
    fig.suptitle(f"{ds}, seed {a.seed}: training vs validation MSE in observation space "
                 f"(validation = {len(cells) and 'authors'' 10 % split, stride 60'})", fontsize=10)
    fig.tight_layout()
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{ds}_loss_curves.{ext}", dpi=150)
    print("wrote", out / f"{ds}_loss_curves.png")


if __name__ == "__main__":
    main()
