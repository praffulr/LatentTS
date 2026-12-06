#!/usr/bin/env python
"""Portable runner for the official LatentTSF code (Linux / macOS / CPU).  [OUR CODE]

Separation: the authors' checkout (Experiments/third_party/LatentTSF) is only READ.
Data comes from Experiments/data/, and every output (trained checkpoints, wandb
logs, test plots) goes to Experiments/runs/; metrics go to Experiments/results/.

Re-implements the per-dataset table of the upstream ``run_train.sh`` in Python,
so it needs no bash>=4 and picks the device automatically (CUDA > MPS > CPU).

Examples
--------
  # paper recipe, LatentTSF, DLinear on ETTh1, all four horizons, 3 seeds
  python Experiments/tools/run_repro.py --dataset ETTh1 --model DLinear --mode latent --seeds 42 43 44

  # the matching observation-space baseline ("Original" column of Tab. 1)
  python Experiments/tools/run_repro.py --dataset ETTh1 --model DLinear --mode original --seeds 42 43 44

  # smoke test: 1 epoch, one horizon
  python Experiments/tools/run_repro.py --dataset ETTh1 --model DLinear --mode latent --pred-lens 96 --epochs 1

  # print the command instead of running it
  python Experiments/tools/run_repro.py --dataset Electricity --model iTransformer --mode latent --dry-run

Results are appended to Experiments/results/results.csv (one row per run).
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # Experiments/
UPSTREAM = ROOT / "third_party" / "LatentTSF"        # authors' code, read-only
DATA = ROOT / "data"                                 # datasets (setup.sh)
RUNS = ROOT / "runs"                                 # all run outputs
RESULTS = ROOT / "results"                           # metrics + analysis tables
TOOLS = ROOT / "tools"

# Per-dataset configuration, copied from upstream run_train.sh / run_ae.sh
# (commit 7c8ae947ee1220bf4e788ace6bc2f0f122cb26c2). Keys are case-insensitive.
CONFIG = {
    "etth1":        dict(data="ETTh1",  root="ETT-small/",     file="ETTh1.csv",        enc_in=7,   d_model=32,  d_ff=64,   batch=256, lr=3e-4, accum=1, step=1,  ae_des="Exp-sl24-lr0.0005-500-32bs", ae_name="ETTh1"),
    "etth2":        dict(data="ETTh2",  root="ETT-small/",     file="ETTh2.csv",        enc_in=7,   d_model=64,  d_ff=128,  batch=256, lr=3e-4, accum=1, step=1,  ae_des="Exp-sl24-lr0.0005-500-32bs", ae_name="ETTh2"),
    "ettm1":        dict(data="ETTm1",  root="ETT-small/",     file="ETTm1.csv",        enc_in=7,   d_model=32,  d_ff=64,   batch=256, lr=3e-4, accum=1, step=1,  ae_des="Exp-sl24-lr0.0005-500-32bs", ae_name="ETTm1"),
    "ettm2":        dict(data="ETTm2",  root="ETT-small/",     file="ETTm2.csv",        enc_in=7,   d_model=64,  d_ff=128,  batch=256, lr=3e-4, accum=1, step=1,  ae_des="Exp-sl24-lr0.0005-500-32bs", ae_name="ETTm2"),
    "weather":      dict(data="custom", root="weather/",       file="weather.csv",      enc_in=21,  d_model=64,  d_ff=128,  batch=256, lr=1e-3, accum=1, step=1,  ae_des="Exp-sl24-lr0.0005-500-32bs", ae_name="weather"),
    "exchange_rate":dict(data="custom", root="exchange_rate/", file="exchange_rate.csv",enc_in=8,   d_model=128, d_ff=256,  batch=256, lr=1e-3, accum=1, step=1,  ae_des="Exp-sl24-lr0.0005-500-32bs", ae_name="exchange_rate"),
    "electricity":  dict(data="custom", root="electricity/",   file="electricity.csv",  enc_in=321, d_model=512, d_ff=1024, batch=32,  lr=1e-3, accum=1, step=60, ae_des="Exp-lr0.0001-500-16bs",      ae_name="electricity"),
    "traffic":      dict(data="custom", root="traffic/",       file="traffic.csv",      enc_in=862, d_model=512, d_ff=1024, batch=32,  lr=5e-4, accum=4, step=60, ae_des="Exp-lr0.0001-500-16bs",      ae_name="traffic"),
}


WORKDIR = RUNS / "upstream_outputs"                  # cwd of upstream scripts (their relative outputs land here)


def run_env(device: str) -> dict:
    """Environment for an upstream run: offline wandb logging inside runs/, MPS CPU-fallback."""
    for d in (RUNS / "checkpoints", RUNS / "wandb", WORKDIR, RESULTS):
        d.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, WANDB_MODE=os.environ.get("WANDB_MODE", "offline"), WANDB_DIR=str(RUNS / "wandb"))
    if device == "mps":
        env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # ops without MPS kernels fall back to CPU
    return env


DEVICE_CHOICES = ["auto", "gpu", "cuda", "mps", "cpu"]
DEVICE_HELP = "auto/gpu: CUDA if present, else MPS, else CPU (default). cuda/mps fall back the same way if missing"


def available_devices() -> list[str]:
    """Usable backends on this machine, in order of preference: CUDA, then MPS, then CPU."""
    try:
        import torch
    except ImportError:  # pragma: no cover
        return ["cpu"]
    found = []
    if torch.cuda.is_available():
        found.append("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        found.append("mps")
    return found + ["cpu"]


def pick_device(requested: str = "auto") -> str:
    """Return the value for upstream's --gpu_type flag ('cuda', 'mps' or 'cpu').

    'auto' (and 'gpu') take the first available of CUDA > MPS > CPU. An explicit 'cuda' or 'mps'
    that this machine lacks falls back along the same chain with a warning, so one command runs
    on a CUDA cluster, an Apple-silicon laptop or a CPU-only box. 'cpu' is always honoured.
    """
    available = available_devices()
    if requested in ("auto", "gpu"):
        return available[0]
    if requested in available:
        return requested
    print(f"[device] '{requested}' is not available here; falling back to '{available[0]}' "
          f"(order: cuda > mps > cpu)", file=sys.stderr, flush=True)
    return available[0]


def ae_checkpoint(cfg: dict) -> Path:
    # NB: upstream run_train.sh builds "..._MAE_<name>_<data>_AE_<data>_..." which does NOT
    # match the shipped folders ("..._MAE_<name>_AE_<data>_..."); we use the shipped layout.
    name = (f"AutoEncoder_MLP_MAE_{cfg['ae_name']}_AE_{cfg['data']}_ftM_sl24_"
            f"dm{cfg['d_model']}_dff{cfg['d_ff']}_lradj0_{cfg['ae_des']}_0")
    return UPSTREAM / "checkpoints" / name / "checkpoint.pth"


ENCODERS = ["ae", "vae", "dilated_ae"]
ENCODER_HELP = ("ae = authors' shipped AE (paper); vae = a VAE from addon_vae_exp1/exp2 (vae_config.json); "
                "dilated_ae = the dilated AE from addon_dilated_ae (ae_config.json). "
                "vae and dilated_ae need --encoder-ckpt")
ENCODER_CONFIG = {"vae": "vae_config.json", "dilated_ae": "ae_config.json"}  # written next to checkpoint.pth


def encoder_checkpoint(args, cfg: dict) -> Path:
    """Shipped AE checkpoint, or the add-on checkpoint given with --encoder-ckpt (--encoder vae / dilated_ae)."""
    if getattr(args, "encoder", "ae") in ENCODER_CONFIG:
        return Path(args.encoder_ckpt).resolve()
    return ae_checkpoint(cfg)


def build_command(args, cfg: dict, pred_len: int, seed: int, device: str) -> list[str]:
    step = cfg["step"] if args.step is None else args.step
    tag = f"{args.mode}_{args.model}_{cfg['ae_name']}_pl{pred_len}_s{seed}"
    cmd = [
        sys.executable, "-u", str(TOOLS / "upstream_entry.py"), str(UPSTREAM / "my_train.py"),
        "--task_name", "long_term_forecast", "--is_training", "1",
        "--model_id", tag, "--model", args.model,
        "--data", cfg["data"], "--root_path", str(DATA / cfg["root"]) + "/", "--data_path", cfg["file"],
        "--features", "M", "--use_norm", "1",
        "--seq_len", "720", "--label_len", "0", "--pred_len", str(pred_len),
        "--step", str(step),
        "--enc_in", str(cfg["enc_in"]), "--dec_in", str(cfg["enc_in"]), "--c_out", str(cfg["enc_in"]),
        "--d_model", str(cfg["d_model"]), "--d_ff", str(cfg["d_ff"]),
        "--e_layers", "2", "--d_layers", "1", "--n_heads", "4", "--dropout", "0.1",
        "--train_epochs", str(args.epochs), "--patience", "5",
        "--batch_size", str(cfg["batch"]), "--accum_steps", str(cfg["accum"]),
        "--learning_rate", str(cfg["lr"]),
        "--use_lradj", "1", "--lradj", "cosine",
        "--seed", str(seed), "--des", args.des, "--itr", "1",
        "--gpu_type", device, "--num_workers", str(args.num_workers),
        "--checkpoints", str(RUNS / "checkpoints") + "/",
        "--result_csv", str(RESULTS / "results.csv"),
        "--result_txt", str(RESULTS / "results.txt"),
    ]
    if args.mode == "latent":
        cmd += [
            "--use_latent", "--encoder_type", "AE", "--ae_type", "MLP", "--ae_loss", "MAE",
            "--autoencoder_path", str(encoder_checkpoint(args, cfg)), "--load_pretrained_ae", "1",
            "--freeze_encoder", "--freeze_decoder",
            "--mse_weight", str(args.alpha), "--cosine_weight", str(args.beta),
            "--perceptual_weight", str(args.perceptual), "--reconstruction_weight", "0.0",
        ]
    return cmd + list(args.extra)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, help=f"one of: {', '.join(CONFIG)} (case-insensitive)")
    p.add_argument("--model", required=True, help="DLinear | PatchTST | iTransformer | TimeXer | CMoS | TimeBase | ...")
    p.add_argument("--mode", choices=["latent", "original"], default="latent")
    p.add_argument("--pred-lens", type=int, nargs="+", default=[96, 192, 336, 720])
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--alpha", type=float, default=10.0, help="Pred weight (paper: 10)")
    p.add_argument("--beta", type=float, default=15.0, help="Align weight (paper: 15)")
    p.add_argument("--perceptual", type=float, default=0.0, help="observation-space loss weight (paper: 0)")
    p.add_argument("--step", type=int, default=None,
                   help="window stride for ALL splits; default = authors' value (60 for Electricity/Traffic). "
                        "Use 1 for the standard stride-1 test protocol.")
    p.add_argument("--device", choices=DEVICE_CHOICES, default="auto", help=DEVICE_HELP)
    # macOS spawns DataLoader workers (re-importing torch every epoch): 0 is ~10x faster there
    p.add_argument("--num-workers", dest="num_workers", type=int, default=0 if sys.platform == "darwin" else 4)
    p.add_argument("--encoder", choices=ENCODERS, default="ae", help=ENCODER_HELP)
    p.add_argument("--encoder-ckpt", "--vae-ckpt", dest="encoder_ckpt", default=None,
                   help="checkpoint.pth written by an add-on's train script (--vae-ckpt: older spelling)")
    p.add_argument("--des", default=None, help="run label (default: repro, or the --encoder name)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("extra", nargs=argparse.REMAINDER, help="anything after `--` is passed to my_train.py")
    args = p.parse_args()
    if args.extra and args.extra[0] == "--":
        args.extra = args.extra[1:]

    key = args.dataset.lower()
    if key not in CONFIG:
        p.error(f"unknown dataset {args.dataset!r}; choose from {', '.join(CONFIG)}")
    cfg = CONFIG[key]
    if not UPSTREAM.exists():
        p.error(f"{UPSTREAM} not found - run `bash Experiments/tools/setup.sh` first")
    if args.encoder in ENCODER_CONFIG:
        if args.mode != "latent":
            p.error(f"--encoder {args.encoder} only makes sense with --mode latent")
        if not args.encoder_ckpt or not Path(args.encoder_ckpt).exists():
            p.error(f"--encoder {args.encoder} needs --encoder-ckpt <.../checkpoint.pth> from an add-on's train script")
        if not Path(args.encoder_ckpt).with_name(ENCODER_CONFIG[args.encoder]).exists():
            p.error(f"no {ENCODER_CONFIG[args.encoder]} next to {args.encoder_ckpt}")
    if args.des is None:
        args.des = "repro" if args.encoder == "ae" else args.encoder
    if args.mode == "latent" and not encoder_checkpoint(args, cfg).exists():
        p.error(f"missing encoder checkpoint {encoder_checkpoint(args, cfg)}")
    if not (DATA / cfg["root"] / cfg["file"]).exists() and not args.dry_run:
        p.error(f"missing data file {DATA / cfg['root'] / cfg['file']} - run tools/setup.sh with this dataset")

    device = pick_device(args.device)
    env = run_env(device)
    env["LATENTTS_ENCODER"] = args.encoder

    print(f"[run_repro] device={device}  upstream={UPSTREAM}")
    failures = 0
    for seed in args.seeds:
        for pl in args.pred_lens:
            cmd = build_command(args, cfg, pl, seed, device)
            print("[run_repro]", shlex.join(cmd))
            if args.dry_run:
                continue
            rc = subprocess.call(cmd, cwd=WORKDIR, env=env)
            if rc != 0:
                failures += 1
                print(f"[run_repro] FAILED (exit {rc}) for pred_len={pl}, seed={seed}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
