#!/usr/bin/env python
"""[OUR CODE] Stage 1 for the VRNN add-on: train the VRNN (this folder's vrnn.py) that replaces the
authors' frozen MLP AutoEncoder. Same command-line interface and data as the VAE trainers
(addon_vae_exp1/exp2 train_vae.py); only the model and its loss differ.

Kept identical to the VAE trainers, so the comparison is fair: the authors' loaders, split and
per-channel standardisation; the run_ae.sh recipe for the dataset (constant LR, <= 500 epochs,
patience 20, seed 42, same D / d_ff / batch / LR); early stopping and checkpoint selection on the
validation reconstruction L1, the criterion of the authors' AE and of both VAEs.

Different on purpose:
  * Loss = the VRNN objective of vrnn.py: per sequence, sum over t of KL(q(z_t|x_t,h_{t-1}) ||
    p(z_t|h_{t-1})) + Gaussian NLL of x_t, divided by the window length; mean over the batch.
  * Window. The AE and VAEs encode every step on its own, so their 24-step training windows
    do not matter. The VRNN carries state through the window, and Stage 2 runs it over the
    720-step input from h_0 = 0. It is therefore trained on windows of that length (--window 720),
    taken every --stride 24 steps: each time step then still appears in ~30 windows per epoch
    and an epoch costs about as many VRNN steps as 24-step windows at stride 1.

Output (all under Experiments/runs/checkpoints/VRNN_<data>_D<D>_s<seed>/):
  checkpoint.pth       state_dict, loaded by my_train.py through tools/upstream_entry.py
  vrnn_config.json     widths (read when Stage 2 rebuilds the model)
  stage1_metrics.json  test reconstruction L1/MSE, KL and NLL per step, active units,
                       parameter count, epochs trained

  python Experiments/addon_vrnn/train_vrnn.py --dataset ETTh1 --seed 42 --device cpu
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
from vrnn import VRNN  # noqa: E402


def vrnn_dir(cfg: dict, seed: int) -> Path:
    return rr.RUNS / "checkpoints" / f"VRNN_{cfg['ae_name']}_D{cfg['d_model']}_s{seed}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, help=f"one of: {', '.join(rr.CONFIG)}")
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--window", type=int, default=720, help="Stage-1 sequence length (default: Stage-2 input length 720)")
    p.add_argument("--stride", type=int, default=24, help="steps between Stage-1 windows (default 24)")
    p.add_argument("--rnn-hidden", dest="rnn_hidden", type=int, default=None, help="LSTM width (default: d_ff)")
    p.add_argument("--mlp-layers", dest="mlp_layers", type=int, default=4, help="layers per MLP (default 4)")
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
    C, D, dff, W = str(cfg["enc_in"]), str(cfg["d_model"]), str(cfg["d_ff"]), str(a.window)
    sys.argv = ["my_AE.py", "--task_name", "long_term_forecast", "--is_training", "1",
                "--model_id", f"{cfg['ae_name']}_VRNN", "--model", "DLinear",
                "--data", cfg["data"], "--root_path", str(rr.DATA / cfg["root"]) + "/", "--data_path", cfg["file"],
                "--features", "M", "--seq_len", W, "--label_len", "0", "--pred_len", W,
                "--enc_in", C, "--dec_in", C, "--c_out", C, "--d_model", D, "--d_ff", dff,
                "--batch_size", str(bs), "--learning_rate", str(lr), "--seed", str(a.seed),
                "--step", str(a.stride),
                "--use_lradj", "0", "--num_workers", str(a.num_workers), "--gpu_type", device_name]
    with contextlib.redirect_stdout(io.StringIO()):
        import my_utils
        args = my_utils.args_train()
    my_utils.set_seed(a.seed)
    device = torch.device("cuda:0" if device_name == "cuda" else device_name)
    _, train_loader = my_utils.get_data(args, flag="train")
    _, valid_loader = my_utils.get_data(args, flag="val")
    _, test_loader = my_utils.get_data(args, flag="test")

    model = VRNN(cfg["enc_in"], cfg["d_model"], cfg["d_ff"],
                 rnn_hidden_size=a.rnn_hidden, num_mlp_layers=a.mlp_layers).float().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    l1, mse = nn.L1Loss(), nn.MSELoss()

    def evaluate(loader) -> dict:
        model.eval()
        kl, nll, e1, e2 = [], [], [], []
        with torch.no_grad():
            for bx, *_ in loader:
                bx = bx.float().to(device)
                out = model(bx)
                kl.append(model.last_kl.item()); nll.append(model.last_nll.item())
                e1.append(l1(out, bx).item()); e2.append(mse(out, bx).item())
        model.train()
        return {"loss": float(np.mean(kl) + np.mean(nll)), "kl": float(np.mean(kl)), "nll": float(np.mean(nll)),
                "l1": float(np.mean(e1)), "mse": float(np.mean(e2))}

    out_dir = vrnn_dir(cfg, a.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / "checkpoint.pth"
    best, bad, epochs_run = float("inf"), 0, 0
    print(f"[vrnn] {cfg['ae_name']}: C={C} D={D} d_ff={dff} rnn_hidden={model.rnn_hidden_size} "
          f"mlp_layers={a.mlp_layers} window={W} stride={a.stride} lr={lr} batch={bs} device={device_name} -> {out_dir}", flush=True)
    for epoch in range(a.epochs):
        t0 = time.time()
        epochs_run = epoch + 1
        kls, nlls = [], []
        model.train()
        for bx, *_ in train_loader:
            bx = bx.float().to(device)
            opt.zero_grad(set_to_none=True)
            model(bx)
            loss = model.last_kl + model.last_nll
            loss.backward()
            opt.step()
            kls.append(model.last_kl.item()); nlls.append(model.last_nll.item())
        val = evaluate(valid_loader)
        # early stopping on validation reconstruction (same criterion as the AE and the VAEs)
        if val["l1"] < best:
            best, bad = val["l1"], 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
        print(f"[vrnn] epoch {epoch + 1:3d}  kl {np.mean(kls):.4f}  nll {np.mean(nlls):.4f}  "
              f"val_loss {val['loss']:.4f}  val_l1 {val['l1']:.5f}  ({time.time() - t0:.1f}s)"
              f"{'  *' if bad == 0 else ''}", flush=True)
        if bad >= a.patience:
            print(f"[vrnn] early stopping after {epoch + 1} epochs", flush=True)
            break

    model.load_state_dict(torch.load(ckpt, map_location=device))
    test = evaluate(test_loader)
    valid = evaluate(valid_loader)
    model.eval()
    with torch.no_grad():  # active units: same definition as the VAE trainers
        mus = torch.cat([model.posterior_means(bx.float().to(device)).reshape(-1, cfg["d_model"])
                         for bx, *_ in valid_loader])
    active = int((mus.var(0) > 0.01).sum())
    n_params = sum(q.numel() for q in model.parameters())
    (out_dir / "vrnn_config.json").write_text(json.dumps(
        {"enc_in": cfg["enc_in"], "d_model": cfg["d_model"], "d_ff": cfg["d_ff"],
         "rnn_hidden_size": model.rnn_hidden_size, "num_mlp_layers": a.mlp_layers, "window": a.window, "stride": a.stride,
         "encode": "sample", "experiment": "addon_vrnn", "seed": a.seed, "dataset": cfg["ae_name"]}, indent=2))
    (out_dir / "stage1_metrics.json").write_text(json.dumps(
        {"test_recon_l1": test["l1"], "test_recon_mse": test["mse"], "test_kl": test["kl"],
         "test_nll": test["nll"], "test_loss": test["loss"], "best_valid_l1": best,
         "valid_kl": valid["kl"], "active_units": active, "n_params": n_params,
         "latent_dim": cfg["d_model"], "epochs_trained": epochs_run,
         "patience": a.patience, "max_epochs": a.epochs}, indent=2))
    print(f"[vrnn] test recon L1 {test['l1']:.5f} MSE {test['mse']:.5f} | KL {test['kl']:.4f} "
          f"NLL {test['nll']:.4f} per step | active units {active}/{cfg['d_model']} | {n_params} params", flush=True)
    print(f"[vrnn] checkpoint: {ckpt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
