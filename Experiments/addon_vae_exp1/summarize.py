#!/usr/bin/env python
"""[OUR CODE] Snapshot the results of experiment addon_vae_exp1 (frozen AE vs drop-in VAE, ETTh1).

Reads the raw, git-ignored outputs
  * Experiments/runs/checkpoints/VAE_ETTh1_*/stage1_metrics.json + vae_config.json
  * the authors' shipped ETTh1 AE (reference row for Stage 1)
  * Experiments/results/results.csv (Stage 2, labels: repro = paper recipe, vae_bkl<beta> = VAE)
and writes small, committed tables to Experiments/addon_vae_exp1/results/:
  stage1_encoders.csv   one row per encoder (shipped AE + every VAE seed)
  stage2_mse_mae.csv    MSE/MAE per variant x backbone x horizon: mean, std, seeds used
  summary.md            both, formatted for reading

  python Experiments/addon_vae_exp1/summarize.py
"""
from __future__ import annotations

import contextlib
import glob
import io
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
import run_repro as rr  # noqa: E402

OUT = HERE / "results"


def shipped_ae_row() -> dict:
    """Reconstruction and active units of the authors' frozen ETTh1 AE (same data and windows as train_vae.py)."""
    cfg = rr.CONFIG["etth1"]
    cwd = os.getcwd()
    sys.path.insert(0, str(rr.UPSTREAM))
    rr.run_env("cpu")
    os.chdir(rr.WORKDIR)
    try:
        sys.argv = ["x", "--task_name", "long_term_forecast", "--is_training", "1", "--model_id", "summary",
                    "--model", "DLinear", "--data", cfg["data"], "--root_path", str(rr.DATA / cfg["root"]) + "/",
                    "--data_path", cfg["file"], "--features", "M", "--seq_len", "24", "--label_len", "0",
                    "--pred_len", "24", "--enc_in", "7", "--dec_in", "7", "--c_out", "7", "--d_model", "32",
                    "--d_ff", "64", "--batch_size", "32", "--num_workers", "0", "--gpu_type", "cpu"]
        with contextlib.redirect_stdout(io.StringIO()):
            import my_AE
            import my_utils
            args = my_utils.args_train()
            _, val = my_utils.get_data(args, flag="val")
            _, test = my_utils.get_data(args, flag="test")
        ae = my_AE.AutoEncoder(args)
        ae.load_state_dict(torch.load(rr.ae_checkpoint(cfg), map_location="cpu"))
        ae.eval()
        with torch.no_grad():
            x = torch.cat([b[0].float() for b in test])
            l1 = float(torch.mean(torch.abs(ae(x) - x)))
            z = torch.cat([ae.encode(b[0].float()).reshape(-1, 32) for b in val])
        return {"encoder": "AE (shipped, frozen)", "beta_kl": None, "seed": None, "latent_act": "relu",
                "test_recon_l1": l1, "valid_kl": None, "active_units": int((z.var(0) > 0.01).sum()),
                "latent_dim": 32, "epochs_trained": None}
    finally:
        os.chdir(cwd)


def stage1() -> pd.DataFrame:
    rows = [shipped_ae_row()]
    for f in sorted(glob.glob(str(rr.RUNS / "checkpoints" / "VAE_ETTh1_*" / "stage1_metrics.json"))):
        m, c = json.load(open(f)), json.load(open(Path(f).with_name("vae_config.json")))
        rows.append({"encoder": "VAE", "beta_kl": c["beta_kl"], "seed": c["seed"], "latent_act": c["latent_act"],
                     "test_recon_l1": m["test_recon_l1"], "valid_kl": m["valid_kl"],
                     "active_units": m["active_units"], "latent_dim": m["latent_dim"],
                     "epochs_trained": m.get("epochs_trained")})
    return pd.DataFrame(rows)


def stage2() -> pd.DataFrame:
    df = pd.read_csv(rr.RESULTS / "results.csv")
    x = df["setting"].str.extract(r"_(original|latent)_([A-Za-z]+)_ETTh1_pl(\d+)_s(\d+)_.*_(repro|vae_bkl[\d.]+)_\d+$")
    df = df.assign(mode=x[0], model=x[1], T=pd.to_numeric(x[2]), seed=pd.to_numeric(x[3]), des=x[4])
    df = df.dropna(subset=["des"]).drop_duplicates(["mode", "model", "T", "seed", "des"], keep="last")
    df["variant"] = df["des"].map(lambda d: d if d != "repro" else None)
    df.loc[df["des"] == "repro", "variant"] = df["mode"].map({"original": "Original", "latent": "AE (shipped, frozen)"})
    df["variant"] = df["variant"].str.replace(r"^vae_bkl", "VAE beta_kl=", regex=True)
    g = df.groupby(["variant", "model", "T"]).agg(
        mse_mean=("mse", "mean"), mse_std=("mse", "std"), mae_mean=("mae", "mean"), mae_std=("mae", "std"),
        n_seeds=("seed", "nunique"), seeds=("seed", lambda s: " ".join(str(int(v)) for v in sorted(s))),
        epochs_median=("actual_epochs", "median"))
    return g.reset_index().sort_values(["model", "T", "variant"])


def main() -> None:
    OUT.mkdir(exist_ok=True)
    s1, s2 = stage1(), stage2()
    s1.to_csv(OUT / "stage1_encoders.csv", index=False)
    s2.to_csv(OUT / "stage2_mse_mae.csv", index=False)
    agg = s1[s1.encoder == "VAE"].groupby("beta_kl").agg(
        seeds=("seed", "count"), recon_l1=("test_recon_l1", "mean"), kl=("valid_kl", "mean"),
        active_min=("active_units", "min"), active_max=("active_units", "max"),
        epochs_min=("epochs_trained", "min"), epochs_max=("epochs_trained", "max"))
    ae = s1[s1.encoder != "VAE"].iloc[0]
    with (OUT / "summary.md").open("w") as f:
        f.write("# addon_vae_exp1: frozen AE vs drop-in VAE on ETTh1\n\n")
        f.write("Regenerate: `python Experiments/addon_vae_exp1/summarize.py`. Raw outputs live in the git-ignored "
                "`Experiments/runs/` and `Experiments/results/results.csv`.\n\n")
        f.write("## Stage 1 encoders\n\n")
        f.write(f"Shipped AE: test recon L1 {ae.test_recon_l1:.4f}, active units {ae.active_units}/32.\n\n")
        f.write(agg.round(4).to_markdown() + "\n\n")
        f.write("## Stage 2 (paper protocol, MSE/MAE on ETTh1)\n\n")
        f.write(s2.round(4).to_markdown(index=False) + "\n")
    print(agg.round(4).to_string())
    print(f"\nstage-2 rows: {len(s2)} -> {OUT}")


if __name__ == "__main__":
    main()
