#!/usr/bin/env python
"""[OUR CODE] Snapshot the results of experiment addon_vae_exp2 on one dataset.

Compares, for one seed and beta_kl, every backbone that has exp2 runs on the dataset:
  Original           observation-space baseline           results.csv, des = repro, mode original
  Frozen AE          paper LatentTSF, authors' shipped AE  results.csv, des = repro, mode latent
  VAE exp1           drop-in VAE, encode = posterior mean  results.csv, des = vae_bkl<beta>
  VAE exp2           VAE, encode = posterior sample        results.csv, des = vae2_bkl<beta>
Stage-1 encoders (same seed and beta_kl): the shipped AE, the exp1 VAE (VAE_<data>_*) and the
exp2 VAE (VAE2_<data>_*), all re-evaluated here on the same windows: test reconstruction MAE, MSE
and Gaussian NLL (per-channel variance fitted on validation), active latent units, epochs trained.

Writes small, committed tables to Experiments/addon_vae_exp2/results/ (prefixed by dataset):
  <data>_stage1_encoders.csv   one row per encoder
  <data>_stage2_mse_mae.csv    one row per variant x backbone x horizon (MSE, MAE, epochs)
  <data>_summary.md            the tables above, MSE and MAE side by side with per-backbone averages

  python Experiments/addon_vae_exp2/summarize.py --dataset ETTh1
  python Experiments/addon_vae_exp2/summarize.py --dataset traffic
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import inspect
import io
import json
import os
import sys
from pathlib import Path

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
import run_repro as rr  # noqa: E402

OUT = HERE / "results"
VARIANTS = ["Original", "Frozen AE", "VAE exp1", "VAE exp2"]


def _loaders(cfg: dict):
    """The authors' validation / test loaders for 24-step windows (as in run_ae.sh and train_vae.py)."""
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


def _load_class(folder: str, module: str, cls: str):
    """A class from Experiments/<folder>/<module>.py, loaded by path (several add-ons name their module vae.py)."""
    spec = importlib.util.spec_from_file_location(f"{folder}_{module}", HERE.parent / folder / f"{module}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, cls)


@torch.no_grad()
def recon_metrics(model, val, test, d_model: int, device: torch.device) -> dict:
    """Test reconstruction MAE, MSE and Gaussian NLL, plus active latent units (Var > 0.01 on validation).

    NLL: x ~ N(x_hat, sigma_c^2) per value, with one variance per channel fitted on the validation
    reconstructions; reported in nats per value (mean over test values), on the normalised data.
    VAEs reconstruct from the posterior mean (eval mode)."""
    model.eval()
    sq, n, z = 0.0, 0, []
    for b in val:
        x = b[0].float().to(device)
        sq = sq + ((model(x) - x) ** 2).sum(dim=(0, 1)); n += x.shape[0] * x.shape[1]
        mean = model.encoder(x)[0] if hasattr(model.encoder, "mu_head") else model.encode(x)  # VAE: posterior mean
        z.append(mean.reshape(-1, d_model).cpu())
    var = (sq / n).clamp_min(1e-12)  # per channel
    ae, se, nll, m = 0.0, 0.0, 0.0, 0
    for b in test:
        x = b[0].float().to(device)
        r = model(x) - x
        ae += float(r.abs().sum()); se += float((r ** 2).sum())
        nll += float((0.5 * torch.log(2 * torch.pi * var) + r ** 2 / (2 * var)).sum()); m += x.numel()
    return {"test_mae": ae / m, "test_mse": se / m, "test_nll": nll / m,
            "active_units": int((torch.cat(z).var(0) > 0.01).sum())}


def stage1(cfg: dict, seed: int, beta: float) -> pd.DataFrame:
    """Shipped AE, exp1 VAE and exp2 VAE, all evaluated here on the same windows."""
    device = torch.device(rr.pick_device("auto").replace("cuda", "cuda:0"))
    args, val, test = _loaders(cfg)
    import my_AE  # the authors' module (upstream folder is on sys.path after _loaders)
    rows = []
    ae = my_AE.AutoEncoder(args)
    ae.load_state_dict(torch.load(rr.ae_checkpoint(cfg), map_location="cpu"))
    rows.append({"encoder": "Frozen AE (shipped)", "beta_kl": None, "seed": None,
                 **recon_metrics(ae.to(device), val, test, cfg["d_model"], device),
                 "latent_dim": cfg["d_model"], "epochs_trained": None})
    base = f"{cfg['ae_name']}_D{cfg['d_model']}_bkl{beta:g}"
    for name, label, folder in ((f"VAE_{base}_relu_s{seed}", "VAE exp1 (encode = mean)", "addon_vae_exp1"),
                                (f"VAE2_{base}_s{seed}", "VAE exp2 (encode = sample)", "addon_vae_exp2")):
        d = rr.RUNS / "checkpoints" / name
        if not (d / "stage1_metrics.json").exists():
            continue
        c, m = json.loads((d / "vae_config.json").read_text()), json.loads((d / "stage1_metrics.json").read_text())
        cls = _load_class(folder, "vae", "VariationalAutoEncoder")
        kw = {"latent_act": c["latent_act"]} if "latent_act" in inspect.signature(cls).parameters else {}
        vae = cls(c["enc_in"], c["d_model"], c["d_ff"], **kw)
        vae.load_state_dict(torch.load(d / "checkpoint.pth", map_location="cpu"))
        rows.append({"encoder": label, "beta_kl": c["beta_kl"], "seed": c["seed"],
                     **recon_metrics(vae.to(device), val, test, cfg["d_model"], device),
                     "latent_dim": m["latent_dim"], "epochs_trained": m.get("epochs_trained")})
    return pd.DataFrame(rows)


def stage2(ae_name: str, seed: int, beta: float) -> pd.DataFrame:
    df = pd.read_csv(rr.RESULTS / "results.csv")
    b = f"{beta:g}".replace(".", r"\.")
    x = df["setting"].str.extract(rf"_(original|latent)_([A-Za-z]+)_{ae_name}_pl(\d+)_s(\d+)_.*_(repro|vae2?_bkl{b})_\d+$")
    df = df.assign(mode=x[0], model=x[1], T=pd.to_numeric(x[2]), seed=pd.to_numeric(x[3]), des=x[4])
    df = df.dropna(subset=["des"])
    df = df[df.seed == seed].drop_duplicates(["mode", "model", "T", "des"], keep="last")
    df["variant"] = df["des"].map({f"vae_bkl{beta:g}": "VAE exp1", f"vae2_bkl{beta:g}": "VAE exp2"})
    df.loc[df["des"] == "repro", "variant"] = df["mode"].map({"original": "Original", "latent": "Frozen AE"})
    models = df.loc[df.variant == "VAE exp2"].groupby("model")["T"].nunique()
    models = sorted(models[models == df["T"].nunique()].index)  # backbones with exp2 at every horizon run
    df = df[df.model.isin(models)]
    return (df[["variant", "model", "T", "seed", "mse", "mae", "actual_epochs"]]
            .rename(columns={"actual_epochs": "epochs"}).sort_values(["model", "T", "variant"]))


def wide(s2: pd.DataFrame, metric: str) -> pd.DataFrame:
    """MSE or MAE as model x horizon rows, variant columns, with one `avg` row per backbone
    (mean over horizons; left empty for a variant that misses a horizon)."""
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
    ap.add_argument("--dataset", required=True, help="ETTh1 | traffic | ...")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--beta-kl", type=float, default=0.01)
    a = ap.parse_args()
    cfg = rr.CONFIG[a.dataset.lower()]
    ds = cfg["ae_name"]
    s1, s2 = stage1(cfg, a.seed, a.beta_kl), stage2(ds, a.seed, a.beta_kl)
    OUT.mkdir(exist_ok=True)
    s1.to_csv(OUT / f"{ds}_stage1_encoders.csv", index=False)
    s2.to_csv(OUT / f"{ds}_stage2_mse_mae.csv", index=False)

    s1_md = s1.copy()
    s1_md["active_units"] = s1_md["active_units"].astype(str) + " / " + s1_md["latent_dim"].astype(str)
    s1_md = s1_md[["encoder", "test_mae", "test_mse", "test_nll", "active_units", "epochs_trained"]]
    with (OUT / f"{ds}_summary.md").open("w") as f:
        f.write(f"# addon_vae_exp2 on {ds}: Original vs frozen AE vs VAE exp1 vs VAE exp2\n\n")
        f.write(f"Seed {a.seed}, beta_kl = {a.beta_kl:g}, paper protocol (Tables 5-6, authors' split). "
                f"Regenerate: `python Experiments/addon_vae_exp2/summarize.py --dataset {ds}`.\n"
                "Raw outputs live in the git-ignored `Experiments/runs/` and `Experiments/results/`.\n\n")
        fmt = lambda spec: (lambda v: "" if pd.isna(v) else format(v, spec))  # blank for missing values
        s1_md = s1_md.assign(test_mae=s1_md.test_mae.map(fmt(".4f")), test_mse=s1_md.test_mse.map(fmt(".2e")),
                             test_nll=s1_md.test_nll.map(fmt(".3f")), epochs_trained=s1_md.epochs_trained.map(fmt(".0f")))
        f.write("## Stage 1 encoders: test reconstruction\n\n" + s1_md.to_markdown(index=False, disable_numparse=True)
                + "\n\nNLL: Gaussian, one variance per channel fitted on the validation reconstructions, nats per "
                  "value on the normalised data (lower is better; can be negative). VAEs reconstruct from the "
                  "posterior mean.\n\n")
        for metric, title in (("mse", "MSE (lower is better)"), ("mae", "MAE (lower is better)")):
            w = wide(s2, metric).reset_index()
            w[VARIANTS] = w[VARIANTS].apply(lambda col: col.map(fmt(".3f")))
            f.write(f"## Stage 2: {title}\n\n" + w.to_markdown(index=False, disable_numparse=True) + "\n\n")
        f.write("Empty cells: variant not run for that backbone and horizon. `avg` = mean over the horizons, "
                "left empty for a variant that misses a horizon.\n")
    print(f"[summary] {ds}: {len(s1)} encoders, {len(s2)} stage-2 runs -> {OUT}/{ds}_summary.md")


if __name__ == "__main__":
    main()
