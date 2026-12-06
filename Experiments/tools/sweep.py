#!/usr/bin/env python
"""[OUR CODE] Resumable sweep over datasets x models x modes x horizons x seeds.

Every run goes through run_repro.build_command (paper recipe), writes its full
log to Experiments/runs/logs/<des>/<tag>.log and appends metrics to
Experiments/results/results.csv. Runs whose tag already appears in the CSV
(for the same --des) are skipped, so the sweep can be stopped and restarted.

  python Experiments/tools/sweep.py --des repro --datasets ETTh1 --models DLinear PatchTST \
      --modes original latent --pred-lens 96 192 336 720 --seeds 42
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

import run_repro as rr

RUNS = rr.ROOT / "runs"


def done_tags(des: str) -> set[str]:
    path = rr.RESULTS / "results.csv"
    if not path.exists():
        return set()
    with path.open() as f:
        return {row["setting"] for row in csv.DictReader(f) if f"_{des}_" in row["setting"]}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--modes", nargs="+", default=["original", "latent"], choices=["original", "latent"])
    p.add_argument("--pred-lens", type=int, nargs="+", default=[96, 192, 336, 720])
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--step", type=int, default=None)
    p.add_argument("--device", default="auto", choices=rr.DEVICE_CHOICES, help=rr.DEVICE_HELP)
    p.add_argument("--num-workers", dest="num_workers", type=int, default=0 if sys.platform == "darwin" else 4)
    p.add_argument("--encoder", choices=rr.ENCODERS, default="ae", help=rr.ENCODER_HELP)
    p.add_argument("--encoder-ckpt", "--vae-ckpt", dest="encoder_ckpt", default=None,
                   help="add-on encoder checkpoint (--vae-ckpt: older spelling); may contain {seed} to pair "
                        "Stage-1 seed s with Stage-2 seed s. Use with one --datasets entry")
    p.add_argument("--des", default="repro")
    args = p.parse_args()

    device = rr.pick_device(args.device)
    env = rr.run_env(device)
    env["LATENTTS_ENCODER"] = args.encoder
    if args.encoder != "ae" and (len(args.datasets) != 1 or set(args.modes) != {"latent"} or not args.encoder_ckpt):
        p.error(f"--encoder {args.encoder} needs exactly one dataset, --modes latent and --encoder-ckpt")
    logdir = RUNS / "logs" / args.des
    logdir.mkdir(parents=True, exist_ok=True)

    jobs = [(d, m, mode, pl, s) for d in args.datasets for m in args.models for mode in args.modes
            for pl in args.pred_lens for s in args.seeds]
    print(f"[sweep] {len(jobs)} runs on {device}, des={args.des}", flush=True)
    for k, (d, m, mode, pl, s) in enumerate(jobs, 1):
        cfg = rr.CONFIG[d.lower()]
        tag = f"{mode}_{m}_{cfg['ae_name']}_pl{pl}_s{s}"
        if any(f"_{tag}_" in st for st in done_tags(args.des)):
            print(f"[sweep] {k}/{len(jobs)} skip {tag} (done)", flush=True)
            continue
        ns = argparse.Namespace(mode=mode, model=m, epochs=args.epochs, alpha=10.0, beta=15.0,
                                perceptual=0.0, step=args.step, num_workers=args.num_workers,
                                des=args.des, extra=[], encoder=args.encoder,
                                encoder_ckpt=args.encoder_ckpt.format(seed=s) if args.encoder_ckpt else None)
        if args.encoder != "ae" and not os.path.exists(ns.encoder_ckpt):
            print(f"[sweep] {k}/{len(jobs)} FAIL {tag}: missing encoder checkpoint {ns.encoder_ckpt}", flush=True)
            continue
        cmd = rr.build_command(ns, cfg, pl, s, device)
        t0 = time.time()
        with (logdir / f"{tag}.log").open("w") as log:
            rc = subprocess.call(cmd, cwd=rr.WORKDIR, env=env, stdout=log, stderr=subprocess.STDOUT)
        print(f"[sweep] {k}/{len(jobs)} {'ok ' if rc == 0 else 'FAIL'} {tag} "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
