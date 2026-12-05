#!/usr/bin/env python
"""[OUR CODE] Trainable parameters of each backbone, observation space vs. LatentTSF, per dataset.

Builds every model exactly as run_repro.py configures it (paper recipe): in latent
mode the backbone sees D latent channels instead of C observed ones
(enc_in = dec_in = c_out = D, as in my_train.py). Also counts the frozen AE.

  python Experiments/analysis/model_params.py   # -> Experiments/results/model_params.{csv,md}
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
import run_repro as rr  # noqa: E402

MODELS = ["DLinear", "PatchTST", "iTransformer", "TimeXer", "CMoS", "TimeBase"]
DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "electricity", "traffic"]
CHANNEL_INDEPENDENT = {"DLinear": True, "PatchTST": True, "CMoS": True, "TimeBase": True,
                       "iTransformer": False, "TimeXer": False}


def n_params(m) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def main() -> None:
    os.chdir(rr.UPSTREAM)
    sys.path.insert(0, str(rr.UPSTREAM))
    with contextlib.redirect_stdout(io.StringIO()):
        import my_utils
        from my_AE import get_autoencoder
    rows = []
    for d in DATASETS:
        cfg = rr.CONFIG[d.lower()]
        for m in MODELS:
            rec = {"dataset": cfg["ae_name"], "model": m, "channel_independent": CHANNEL_INDEPENDENT[m],
                   "C": cfg["enc_in"], "D": cfg["d_model"]}
            for mode in ("original", "latent"):
                ns = argparse.Namespace(mode=mode, model=m, epochs=1, alpha=10.0, beta=15.0, perceptual=0.0,
                                        step=None, num_workers=0, des="params", extra=[])
                argv = rr.build_command(ns, cfg, 96, 42, "cpu")[4:]
                sys.argv = ["my_train.py"] + argv
                with contextlib.redirect_stdout(io.StringIO()):
                    args = my_utils.args_train()
                if mode == "latent":
                    ae = get_autoencoder(args)
                    rec["AE_params(frozen)"] = n_params(ae)
                    args.enc_in = args.dec_in = args.c_out = args.d_model
                with contextlib.redirect_stdout(io.StringIO()):
                    model = my_utils.model_dict[m].Model(args).float()
                rec[f"params_{mode}"] = n_params(model)
            rec["ratio_latent/original"] = round(rec["params_latent"] / rec["params_original"], 2)
            rows.append(rec)
            print(rec, flush=True)
    df = pd.DataFrame(rows)
    out = rr.RESULTS
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "model_params.csv", index=False)
    (out / "model_params.md").write_text("# Trainable parameters at T = 96 (paper config)\n\n" + df.to_markdown(index=False) + "\n")


if __name__ == "__main__":
    main()
