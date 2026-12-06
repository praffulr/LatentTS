#!/usr/bin/env python
"""[OUR CODE] Stage 1 for addon_dilated_ae: train the dilated AE
(dilated_ae.DilatedDepthwiseAutoEncoder) in place of the authors' frozen MLP AutoEncoder.

Recipe = the authors' run_ae.sh for the same dataset: 24-step windows, L1 reconstruction
(--ae_loss MAE), Adam, constant LR (--use_lradj 0), <= 500 epochs, early stopping on validation
L1 with patience 20, seed 42, same D / d_ff / batch / LR. Data: the authors' loaders, read-only.

Output, Experiments/runs/checkpoints/dilated_ae_<data>_D<D>_s<seed>/:
  checkpoint.pth       state_dict, loaded by my_train.py through tools/upstream_entry.py
  ae_config.json       experiment / module / class + widths (tools/upstream_entry.py rebuilds the
                       class from it for tools/sweep.py --encoder dilated_ae)
  stage1_metrics.json  test reconstruction L1 / MSE, active latent units, epochs, parameters

  python Experiments/addon_dilated_ae/train_ae.py --dataset ETTh1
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
from dilated_ae import DilatedDepthwiseAutoEncoder  # noqa: E402

NAME = "dilated_ae"   # --encoder flag, checkpoint-folder prefix and Stage-2 label (--des)


def ae_dir(cfg: dict, seed: int) -> Path:
    return rr.RUNS / "checkpoints" / f"{NAME}_{cfg['ae_name']}_D{cfg['d_model']}_s{seed}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, help=f"one of: {', '.join(rr.CONFIG)}")
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu", choices=rr.DEVICE_CHOICES, help=rr.DEVICE_HELP)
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
                "--model_id", f"{cfg['ae_name']}_TAE", "--model", "DLinear",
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

    cls = DilatedDepthwiseAutoEncoder
    model = cls(cfg["enc_in"], cfg["d_model"], cfg["d_ff"]).float().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    l1, mse = nn.L1Loss(), nn.MSELoss()

    def evaluate(loader) -> tuple[float, float]:
        model.eval()
        e1, e2 = [], []
        with torch.no_grad():
            for bx, *_ in loader:
                bx = bx.float().to(device)
                out = model(bx)
                e1.append(l1(out, bx).item()); e2.append(mse(out, bx).item())
        model.train()
        return float(np.mean(e1)), float(np.mean(e2))

    out_dir = ae_dir(cfg, a.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / "checkpoint.pth"
    best, bad, epochs_run = float("inf"), 0, 0
    print(f"[{NAME}] {cfg['ae_name']}: C={C} D={D} d_ff={dff} params={n_params} lr={lr} "
          f"batch={bs} device={device_name} -> {out_dir}", flush=True)
    for epoch in range(a.epochs):
        t0 = time.time()
        epochs_run = epoch + 1
        rec = []
        model.train()
        for bx, *_ in train_loader:
            bx = bx.float().to(device)
            opt.zero_grad(set_to_none=True)
            loss = l1(model(bx), bx)  # run_ae.sh: --ae_loss MAE
            loss.backward()
            opt.step()
            rec.append(loss.item())
        val_l1, _ = evaluate(valid_loader)
        if val_l1 < best:  # early stopping on validation reconstruction, as the authors' AE trainer
            best, bad = val_l1, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
        print(f"[{NAME}] epoch {epoch + 1:3d}  train_l1 {np.mean(rec):.5f}  val_l1 {val_l1:.5f}  "
              f"({time.time() - t0:.1f}s){'  *' if bad == 0 else ''}", flush=True)
        if bad >= a.patience:
            print(f"[{NAME}] early stopping after {epoch + 1} epochs", flush=True)
            break

    model.load_state_dict(torch.load(ckpt, map_location=device))
    test_l1, test_mse = evaluate(test_loader)
    model.eval()
    with torch.no_grad():
        z = torch.cat([model.encode(bx.float().to(device)).reshape(-1, cfg["d_model"]) for bx, *_ in valid_loader])
    active = int((z.var(0) > 0.01).sum())
    (out_dir / "ae_config.json").write_text(json.dumps(
        {"experiment": "addon_dilated_ae", "encoder": NAME, "module": "dilated_ae", "class": cls.__name__,
         "enc_in": cfg["enc_in"], "d_model": cfg["d_model"], "d_ff": cfg["d_ff"],
         "seed": a.seed, "dataset": cfg["ae_name"]}, indent=2))
    (out_dir / "stage1_metrics.json").write_text(json.dumps(
        {"test_recon_l1": test_l1, "test_recon_mse": test_mse, "active_units": active,
         "latent_dim": cfg["d_model"], "params": n_params, "epochs_trained": epochs_run,
         "patience": a.patience, "max_epochs": a.epochs}, indent=2))
    print(f"[{NAME}] test recon L1 {test_l1:.5f} MSE {test_mse:.5f} | active units {active}/{cfg['d_model']}", flush=True)
    print(f"[{NAME}] checkpoint: {ckpt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
