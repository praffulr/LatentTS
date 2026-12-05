#!/usr/bin/env python
"""[OUR CODE] Compare our reproduction runs (results.csv, --des repro) with paper Tab. 7.

  python Experiments/analysis/compare_repro.py [--des repro]
  -> Experiments/results/repro_vs_paper.{csv,md} and a printed summary
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "Experiments" / "results"
NAIVE = RES / "naive_baselines.csv"
NAME = {"etth1": "ETTh1", "etth2": "ETTh2", "ettm1": "ETTm1", "ettm2": "ETTm2",
        "electricity": "Electricity", "traffic": "Traffic", "custom": None}


def paper_t7() -> pd.DataFrame:
    spec = importlib.util.spec_from_file_location("mf", ROOT / "Presentation" / "scripts" / "make_figures.py")
    mf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mf)
    rows = []
    for d, per_model in mf.T7.items():
        for m, vals in per_model.items():
            for T, (o, l) in zip(mf.HORIZONS, vals):
                rows += [dict(dataset=d, model=m, T=T, mode="original", paper_mse=o),
                         dict(dataset=d, model=m, T=T, mode="latent", paper_mse=l)]
    return pd.DataFrame(rows)


def ours(des: str) -> pd.DataFrame:
    df = pd.read_csv(RES / "results.csv")
    df = df[df["setting"].str.contains(f"_{des}_", regex=False)].copy()
    # model_id = <mode>_<model>_<ae_name>_pl<T>_s<seed>
    mid = df["setting"].str.extract(r"_(original|latent)_([A-Za-z]+)_([A-Za-z0-9_]+?)_pl(\d+)_s(\d+)_")
    df["mode"], df["model"], df["ds"], df["T"], df["seed"] = mid[0], mid[1], mid[2], mid[3].astype(int), mid[4].astype(int)
    df["dataset"] = df["ds"].str.lower().map(lambda s: NAME.get(s, s))
    df = df.drop_duplicates(subset=["dataset", "model", "T", "mode", "seed"], keep="last")
    return df.groupby(["dataset", "model", "T", "mode"], as_index=False).agg(
        our_mse=("mse", "mean"), our_mae=("mae", "mean"), seeds=("seed", "nunique"), epochs=("actual_epochs", "mean"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--des", default="repro")
    a = ap.parse_args()
    m = ours(a.des).merge(paper_t7(), on=["dataset", "model", "T", "mode"], how="left")
    m["diff_%"] = 100 * (m["our_mse"] - m["paper_mse"]) / m["paper_mse"]
    m.sort_values(["dataset", "model", "mode", "T"]).to_csv(RES / "repro_vs_paper.csv", index=False)

    # pairs where both modes finished: does LatentTSF beat Original in OUR runs?
    w = m.pivot_table(index=["dataset", "model", "T"], columns="mode", values=["our_mse", "paper_mse"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w = w.reindex(columns=[f"{v}_{mo}" for v in ("our_mse", "paper_mse") for mo in ("original", "latent")]).dropna()
    w["our_gain_%"] = 100 * (w["our_mse_latent"] - w["our_mse_original"]) / w["our_mse_original"]
    w["paper_gain_%"] = 100 * (w["paper_mse_latent"] - w["paper_mse_original"]) / w["paper_mse_original"]
    w = w.reset_index()

    avg = w.groupby(["dataset", "model"]).agg(
        horizons=("T", "count"),
        our_orig=("our_mse_original", "mean"), paper_orig=("paper_mse_original", "mean"),
        our_latent=("our_mse_latent", "mean"), paper_latent=("paper_mse_latent", "mean"),
        our_gain=("our_gain_%", "mean"), paper_gain=("paper_gain_%", "mean")).round(3)
    if NAIVE.exists():
        nv = pd.read_csv(NAIVE)
        nv = nv[nv["stride"] == 1].groupby("dataset")[["day_mse", "week_mse"]].mean().round(3)
        avg = avg.join(nv, on="dataset")

    with (RES / "repro_vs_paper.md").open("w") as f:
        f.write(f"# Reproduction vs. paper Tab. 7 (des={a.des})\n\n")
        f.write("## Per dataset x model, MSE averaged over the finished horizons\n\n")
        f.write(avg.to_markdown() + "\n\n")
        f.write("## Every run\n\n")
        f.write(m.round(4).sort_values(["dataset", "model", "mode", "T"]).to_markdown(index=False) + "\n")
    print(avg.to_string())
    print(f"\nruns: {len(m)}  |  pairs with both modes: {len(w)}  |  "
          f"LatentTSF better in our runs: {(w['our_gain_%'] < 0).sum()}/{len(w)}  |  "
          f"median |our - paper| MSE: {m['diff_%'].abs().median():.1f}%")


if __name__ == "__main__":
    main()
