#!/usr/bin/env python
"""[OUR CODE] Snapshot the results of addon_dilated_ae on one dataset (default ETTh1, seed 42).

Compares, for every backbone with runs of both encoders:
  Original       observation-space baseline            results.csv, des = repro, mode original
  Frozen AE      paper LatentTSF, authors' shipped AE  results.csv, des = repro, mode latent
  Dilated AE     dilated_ae.py                         results.csv, des = dilated_ae
Stage-1 encoders, all re-evaluated here on the same windows: test reconstruction MAE, MSE and
Gaussian NLL (per-channel variance fitted on validation), active latent units (Var > 0.01 on
validation), parameters and epochs trained.

Writes Experiments/addon_dilated_ae/results/<data>_{stage1_encoders.csv, stage2_mse_mae.csv, summary.md}

  python Experiments/addon_dilated_ae/summarize.py [--dataset ETTh1] [--seed 42]
"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import json
import os
import sys
from pathlib import Path

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "tools"))
import run_repro as rr  # noqa: E402

OUT = HERE / "results"
VARIANTS = ["Original", "Frozen AE", "Dilated AE"]
DES = {"dilated_ae": "Dilated AE"}


def _loaders(cfg: dict):
    """The authors' validation / test loaders for 24-step windows (as in run_ae.sh and train_ae.py)."""
    C, D, dff = str(cfg["enc_in"]), str(cfg["d_model"]), str(cfg["d_ff"])
    sys.path.insert(0, str(rr.UPSTREAM))
    rr.run_env("cpu")
    cwd = os.getcwd()
    os.chdir(rr.WORKDIR)
    try:
        sys.argv = ["x", "--task_name", "long_term_forecast", "--is_training", "1", "--model_id", "summary",
                    "--model", "DLinear", "--data", cfg["data"], "--root_path", str(rr.DATA / cfg["root"]) + "/",
                    "--data_path", cfg["file"], "--features", "M", "--seq_len", "24", "--label_len", "0",
                    "--pred_len", "24", "--enc_in", C, "--dec_in", C, "--c_out", C, "--d_model", D,
                    "--d_ff", dff, "--batch_size", "32", "--num_workers", "0", "--gpu_type", "cpu"]
        with contextlib.redirect_stdout(io.StringIO()):
            import my_utils
            args = my_utils.args_train()
            _, val = my_utils.get_data(args, flag="val")
            _, test = my_utils.get_data(args, flag="test")
        return args, val, test
    finally:
        os.chdir(cwd)


@torch.no_grad()
def recon_metrics(model, val, test, d_model: int, device: torch.device) -> dict:
    """Test reconstruction MAE, MSE and Gaussian NLL, plus active latent units (Var > 0.01 on validation).

    NLL: x ~ N(x_hat, sigma_c^2) per value, with one variance per channel fitted on the validation
    reconstructions; reported in nats per value (mean over test values), on the normalised data."""
    model.eval()
    sq, n, z = 0.0, 0, []
    for b in val:
        x = b[0].float().to(device)
        sq = sq + ((model(x) - x) ** 2).sum(dim=(0, 1)); n += x.shape[0] * x.shape[1]
        z.append(model.encode(x).reshape(-1, d_model).cpu())
    var = (sq / n).clamp_min(1e-12)  # per channel
    ae, se, nll, m = 0.0, 0.0, 0.0, 0
    for b in test:
        x = b[0].float().to(device)
        r = model(x) - x
        ae += float(r.abs().sum()); se += float((r ** 2).sum())
        nll += float((0.5 * torch.log(2 * torch.pi * var) + r ** 2 / (2 * var)).sum()); m += x.numel()
    return {"test_mae": ae / m, "test_mse": se / m, "test_nll": nll / m,
            "active_units": int((torch.cat(z).var(0) > 0.01).sum())}


def stage1(cfg: dict, seed: int) -> pd.DataFrame:
    """Shipped AE and dilated AE, all evaluated here on the same windows."""
    device = torch.device(rr.pick_device("auto").replace("cuda", "cuda:0"))
    args, val, test = _loaders(cfg)
    import my_AE  # the authors' module (upstream folder is on sys.path after _loaders)
    ae = my_AE.AutoEncoder(args)
    ae.load_state_dict(torch.load(rr.ae_checkpoint(cfg), map_location="cpu"))
    rows = [{"encoder": "Frozen AE (shipped)", **recon_metrics(ae.to(device), val, test, cfg["d_model"], device),
             "latent_dim": cfg["d_model"], "params": sum(p.numel() for p in ae.parameters()), "epochs_trained": None}]
    for name, label in (("dilated_ae", "Dilated AE"),):
        d = rr.RUNS / "checkpoints" / f"{name}_{cfg['ae_name']}_D{cfg['d_model']}_s{seed}"
        if not (d / "stage1_metrics.json").exists():
            continue
        c, m = json.loads((d / "ae_config.json").read_text()), json.loads((d / "stage1_metrics.json").read_text())
        model = getattr(importlib.import_module(c["module"]), c["class"])(c["enc_in"], c["d_model"], c["d_ff"])
        model.load_state_dict(torch.load(d / "checkpoint.pth", map_location="cpu"))
        rows.append({"encoder": label, **recon_metrics(model.to(device), val, test, cfg["d_model"], device),
                     "latent_dim": m["latent_dim"], "params": m["params"], "epochs_trained": m["epochs_trained"]})
    return pd.DataFrame(rows)


def stage2(ae_name: str, seed: int) -> pd.DataFrame:
    df = pd.read_csv(rr.RESULTS / "results.csv")
    x = df["setting"].str.extract(rf"_(original|latent)_([A-Za-z]+)_{ae_name}_pl(\d+)_s(\d+)_.*_(repro|dilated_ae)_\d+$")
    df = df.assign(mode=x[0], model=x[1], T=pd.to_numeric(x[2]), seed=pd.to_numeric(x[3]), des=x[4])
    df = df.dropna(subset=["des"])
    df = df[df.seed == seed].drop_duplicates(["mode", "model", "T", "des"], keep="last")
    df["variant"] = df["des"].map(DES)
    df.loc[df["des"] == "repro", "variant"] = df["mode"].map({"original": "Original", "latent": "Frozen AE"})
    models = sorted(set(df.loc[df.des.isin(DES), "model"]))  # backbones run with this add-on's encoders
    df = df[df.model.isin(models)]
    return (df[["variant", "model", "T", "seed", "mse", "mae", "actual_epochs"]]
            .rename(columns={"actual_epochs": "epochs"}).sort_values(["model", "T", "variant"]))


def wide(s2: pd.DataFrame, metric: str) -> pd.DataFrame:
    """model x horizon rows, variant columns, plus one `avg` row per backbone (empty if a horizon is missing)."""
    t = s2.pivot_table(index=["model", "T"], columns="variant", values=metric).reindex(columns=VARIANTS)
    parts = []
    for model, g in t.groupby(level="model"):
        avg = g.mean().where(g.notna().all())
        g = g.copy()
        g.index = pd.MultiIndex.from_tuples([(model, str(int(T))) for _, T in g.index], names=["model", "T"])
        parts += [g, pd.DataFrame([avg.values], columns=g.columns,
                                  index=pd.MultiIndex.from_tuples([(model, "avg")], names=["model", "T"]))]
    return pd.concat(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="ETTh1")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    cfg = rr.CONFIG[a.dataset.lower()]
    ds = cfg["ae_name"]
    s1, s2 = stage1(cfg, a.seed), stage2(ds, a.seed)
    OUT.mkdir(exist_ok=True)
    s1.to_csv(OUT / f"{ds}_stage1_encoders.csv", index=False)
    s2.to_csv(OUT / f"{ds}_stage2_mse_mae.csv", index=False)

    fmt = lambda spec: (lambda v: "" if pd.isna(v) else format(v, spec))  # blank for missing values
    s1_md = s1.assign(active_units=s1.active_units.astype(str) + " / " + s1.latent_dim.astype(str),
                      test_mae=s1.test_mae.map(fmt(".4f")), test_mse=s1.test_mse.map(fmt(".2e")),
                      test_nll=s1.test_nll.map(fmt(".3f")),
                      params=s1.params.map(fmt(",.0f")), epochs_trained=s1.epochs_trained.map(fmt(".0f")))
    s1_md = s1_md[["encoder", "params", "test_mae", "test_mse", "test_nll", "active_units", "epochs_trained"]]
    with (OUT / f"{ds}_summary.md").open("w") as f:
        f.write(f"# addon_dilated_ae on {ds}: Original vs frozen AE vs dilated AE\n\n")
        f.write(f"Seed {a.seed}, paper protocol (Tables 5-6, authors' split, alpha = 10, beta = 15). "
                f"Regenerate: `python Experiments/addon_dilated_ae/summarize.py --dataset {ds}`.\n"
                "Raw outputs live in the git-ignored `Experiments/runs/` and `Experiments/results/`.\n\n")
        f.write("## Stage 1 encoders: test reconstruction\n\n" + s1_md.to_markdown(index=False, disable_numparse=True)
                + "\n\nNLL: Gaussian, one variance per channel fitted on the validation reconstructions, nats per "
                  "value on the normalised data (lower is better; can be negative).\n\n")
        for metric, title in (("mse", "MSE (lower is better)"), ("mae", "MAE (lower is better)")):
            w = wide(s2, metric).reset_index()
            w[VARIANTS] = w[VARIANTS].apply(lambda col: col.map(fmt(".3f")))
            f.write(f"## Stage 2: {title}\n\n" + w.to_markdown(index=False, disable_numparse=True) + "\n\n")
        f.write("Empty cells: variant not run for that backbone and horizon. `avg` = mean over the horizons, "
                "left empty for a variant that misses a horizon.\n")
    print(f"[summary] {ds}: {len(s1)} encoders, {len(s2)} stage-2 runs -> {OUT}/{ds}_summary.md")


if __name__ == "__main__":
    main()
