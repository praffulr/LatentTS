#!/usr/bin/env python
"""[OUR CODE] Stage 1 for the VAE variant: train the VariationalAutoEncoder that replaces
the authors' frozen MLP AutoEncoder.

Recipe = the authors' run_ae.sh for the same dataset (24-step windows, L1 reconstruction,
constant LR, <= 500 epochs, early stopping on validation reconstruction with patience 20,
seed 42, same D / d_ff / batch / LR), plus beta_kl * KL(q(z|x) || N(0,I)) with a linear
warm-up. Data loading uses the authors' loaders (my_utils.get_data), read-only.

Output (all under Experiments/runs/checkpoints/<name>/):
  checkpoint.pth     state_dict, loaded by my_train.py through tools/upstream_entry.py
  vae_config.json    widths + latent activation (read when Stage 2 rebuilds the model)
  stage1_metrics.json  reconstruction L1/MSE on test, final KL, active units

  python Experiments/addon_vae_exp1/train_vae.py --dataset ETTh1 --beta-kl 0.01
  python Experiments/addon_vae_exp1/train_vae.py --dataset ETTh1 --beta-kl 0 --latent-act relu   # bridge test
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "tools"))
import run_repro as rr  # noqa: E402
from vae import LATENT_ACTS, VariationalAutoEncoder  # noqa: E402


def vae_dir(cfg: dict, beta_kl: float, latent_act: str, seed: int) -> Path:
    return rr.RUNS / "checkpoints" / f"VAE_{cfg['ae_name']}_D{cfg['d_model']}_bkl{beta_kl:g}_{latent_act}_s{seed}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, help=f"one of: {', '.join(rr.CONFIG)}")
    p.add_argument("--beta-kl", type=float, default=0.01, help="KL weight (0 = bridge test, ~AE)")
    p.add_argument("--kl-warmup", type=int, default=20, help="epochs to ramp beta_kl from 0")
    p.add_argument("--latent-act", default="relu", choices=LATENT_ACTS,
                   help="activation on mu; relu matches the AE's non-negative latent")
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", choices=rr.DEVICE_CHOICES, help=rr.DEVICE_HELP)
    p.add_argument("--num-workers", dest="num_workers", type=int, default=0 if sys.platform == "darwin" else 4)
    a = p.parse_args()

    cfg = rr.CONFIG[a.dataset.lower()]
    device_name = rr.pick_device(a.device)
    rr.run_env(device_name)  # creates runs/ folders
    big = cfg["d_model"] == 512  # run_ae.sh: Electricity/Traffic use lr 1e-4, batch 16
    lr, bs = (1e-4, 16) if big else (5e-4, 32)

    # Build the authors' args exactly as run_ae.sh does, then use their loaders.
    sys.path.insert(0, str(rr.UPSTREAM))
    os.chdir(rr.WORKDIR)
    C, D, dff = str(cfg["enc_in"]), str(cfg["d_model"]), str(cfg["d_ff"])
    sys.argv = ["my_AE.py", "--task_name", "long_term_forecast", "--is_training", "1",
                "--model_id", f"{cfg['ae_name']}_VAE", "--model", "DLinear",
                "--data", cfg["data"], "--root_path", str(rr.DATA / cfg["root"]) + "/", "--data_path", cfg["file"],
                "--features", "M", "--seq_len", "24", "--label_len", "0", "--pred_len", "24",
                "--enc_in", C, "--dec_in", C, "--c_out", C, "--d_model", D, "--d_ff", dff,
                "--batch_size", str(bs), "--learning_rate", str(lr), "--seed", str(a.seed),
                "--use_lradj", "0", "--num_workers", str(a.num_workers), "--gpu_type", device_name]
    with contextlib.redirect_stdout(io.StringIO()):
        import my_utils
        args = my_utils.args_train()
    my_utils.set_seed(a.seed)
    device = torch.device("cuda:0" if device_name == "cuda" else device_name)
    _, train_loader = my_utils.get_data(args, flag="train")
    _, valid_loader = my_utils.get_data(args, flag="val")
    _, test_loader = my_utils.get_data(args, flag="test")

    model = VariationalAutoEncoder(cfg["enc_in"], cfg["d_model"], cfg["d_ff"], a.latent_act).float().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    l1, mse = nn.L1Loss(), nn.MSELoss()

    def evaluate(loader) -> tuple[float, float]:
        model.eval()
        e1, e2 = [], []
        with torch.no_grad():
            for bx, *_ in loader:
                bx = bx.float().to(device)
                out = model(bx)  # eval mode: decodes mu
                e1.append(l1(out, bx).item()); e2.append(mse(out, bx).item())
        model.train()
        return float(np.mean(e1)), float(np.mean(e2))

    out_dir = vae_dir(cfg, a.beta_kl, a.latent_act, a.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / "checkpoint.pth"
    best, bad, epochs_run = float("inf"), 0, 0
    print(f"[vae] {cfg['ae_name']}: C={C} D={D} d_ff={dff} lr={lr} batch={bs} beta_kl={a.beta_kl} "
          f"act={a.latent_act} device={device_name} -> {out_dir}", flush=True)
    for epoch in range(a.epochs):
        t0 = time.time()
        epochs_run = epoch + 1
        beta_t = a.beta_kl * min(1.0, (epoch + 1) / max(1, a.kl_warmup))
        rec, kls = [], []
        model.train()
        for bx, *_ in train_loader:
            bx = bx.float().to(device)
            opt.zero_grad(set_to_none=True)
            out = model(bx)
            r = l1(out, bx)
            loss = r + beta_t * model.last_kl
            loss.backward()
            opt.step()
            rec.append(r.item()); kls.append(model.last_kl.item())
        val_l1, _ = evaluate(valid_loader)
        # early stopping on validation reconstruction (same criterion as the AE)
        if val_l1 < best:
            best, bad = val_l1, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
        print(f"[vae] epoch {epoch + 1:3d}  rec {np.mean(rec):.5f}  kl {np.mean(kls):.4f}  "
              f"beta {beta_t:.4g}  val_l1 {val_l1:.5f}  ({time.time() - t0:.1f}s)"
              f"{'  *' if bad == 0 else ''}", flush=True)
        if bad >= a.patience:
            print(f"[vae] early stopping after {epoch + 1} epochs", flush=True)
            break

    model.load_state_dict(torch.load(ckpt, map_location=device))
    test_l1, test_mse = evaluate(test_loader)
    model.eval()
    with torch.no_grad():
        mus, kl_batches = [], []
        for bx, *_ in valid_loader:
            mu, logvar = model.encoder(bx.float().to(device))
            mus.append(mu.reshape(-1, cfg["d_model"]))
            kl_batches.append(model.kl_to_standard_normal(mu, logvar).item())
        mus, kl_val = torch.cat(mus), float(np.mean(kl_batches))
    active = int((mus.var(0) > 0.01).sum())
    (out_dir / "vae_config.json").write_text(json.dumps(
        {"enc_in": cfg["enc_in"], "d_model": cfg["d_model"], "d_ff": cfg["d_ff"], "latent_act": a.latent_act,
         "beta_kl": a.beta_kl, "kl_warmup": a.kl_warmup, "seed": a.seed, "dataset": cfg["ae_name"]}, indent=2))
    (out_dir / "stage1_metrics.json").write_text(json.dumps(
        {"test_recon_l1": test_l1, "test_recon_mse": test_mse, "valid_kl": kl_val,
         "active_units": active, "latent_dim": cfg["d_model"], "epochs_trained": epochs_run,
         "patience": a.patience, "max_epochs": a.epochs}, indent=2))
    print(f"[vae] test recon L1 {test_l1:.5f} MSE {test_mse:.5f} | valid KL {kl_val:.4f} | "
          f"active units {active}/{cfg['d_model']}", flush=True)
    print(f"[vae] checkpoint: {ckpt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
