"""
(This script was generated with the help of Claude Code, then examined thoroughly and modified in a few places.)
t-SNE visualisation of raw observations and learned TSF embeddings.

Given one or more forecasting checkpoints produced by my_train.py, this script
  1. rebuilds each model with the exact hyper-parameters encoded in its checkpoint
     folder name (LatentV20_* = latent-space training, OriginalV20_* = observation-space
     training),
  2. runs it over one split of the dataset and grabs the "decoder-pre" embedding,
     i.e. the input of the backbone's final output layer, with a forward hook,
  3. runs scikit-learn t-SNE on
       - the raw observations x_t (one point per time step),
       - the frozen AE latent states z_t = E(x_t) (latent checkpoints only),
       - the backbone embeddings (one point per input window),
     and colours every point by its time index, like the paper's figures. Each t-SNE
     plot is saved as its own .png (<prefix>_raw, <prefix>_<model>-latent-ae, <prefix>_<model>-<latent|orig>).

Latent vs. observation-space handling (mirrors my_train.py):
  * Latent:   X -> frozen AE encoder -> Z_X -> backbone(enc_in = c_out = d_model) -> Z_pred -> decoder
  * Original: X -> backbone(enc_in = c_out = #channels) -> Y_pred

The forecast MSE/MAE on the plotted windows (normalised scale) is printed for each model.

Examples
--------
  # Standard vs. LatentTSF SegRNN on ETTh1 (plots like Fig. 1)
  python tsne_embeddings.py \
      --checkpoint checkpoints/OriginalV20_long_term_forecast_Orig_SegRNN_ETTh1_pl720_* \
                   checkpoints/LatentV20_AE_MAE_long_term_forecast_Latent_SegRNN_ETTh1_pl720_*

  # A single checkpoint, training split, at most 2000 points per plot
  python tsne_embeddings.py --checkpoint checkpoints/LatentV20_..._TSMixer_ETTm1_... \
      --split train --max_points 2000
"""

import argparse
import contextlib
import copy
import glob
import io
import math
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.random_projection import SparseRandomProjection
from torch.utils.data import DataLoader

from my_utils import args_train, model_dict, set_seed
from my_AE import get_autoencoder
from my_MAE import MaskedAutoEncoder
from my_train import (build_dec_inp_latent, build_dec_inp_original,
                      encoder_decode, encoder_encode)
from data_provider.data_factory import data_provider


# Per-dataset settings, copied from run_train_all.sh (the training recipe).
DATASETS = {
    #  key            root_path                    data_path            data       enc_in patch_len
    "ETTh1":         ("./dataset/ETT-small/",     "ETTh1.csv",         "ETTh1",   7,   120),
    "ETTh2":         ("./dataset/ETT-small/",     "ETTh2.csv",         "ETTh2",   7,   120),
    "ETTm1":         ("./dataset/ETT-small/",     "ETTm1.csv",         "ETTm1",   7,   120),
    "ETTm2":         ("./dataset/ETT-small/",     "ETTm2.csv",         "ETTm2",   7,   120),
    "weather":       ("./dataset/weather/",       "weather.csv",       "custom",  21,  120),
    "exchange_rate": ("./dataset/exchange_rate/", "exchange_rate.csv", "custom",  8,   120),
    "electricity":   ("./dataset/electricity/",   "electricity.csv",   "custom",  321, 120),
    "traffic":       ("./dataset/traffic/",       "traffic.csv",       "custom",  862, 240),
    "Solar":         ("./dataset/Solar/",         "solar_AL.txt",      "Solar",   137, 120),
}

# Module whose *input* is the decoder-pre embedding, per backbone.
# Anything not listed falls back to the last nn.Linear of the model.
EMBED_MODULE = {
    "SegRNN": "predict",
    "TSMixer": "projection",
    "TimeFilter": "head",
    "TimesNet": "projection",
    "iTransformer": "projection",
    "PatchTST": "head",
    "TimeXer": "head",
    "Transformer": "decoder.projection",
    "Informer": "decoder.projection",
    "Autoformer": "decoder.projection",
    "FEDformer": "decoder.projection",
    "Nonstationary_Transformer": "decoder.projection",
}

CKPT_RE = re.compile(
    r"^(?P<mode>LatentV20|OriginalV20)_"
    r"(?:(?P<enc_type>AE|MAE)_(?P<ae_loss>MSE|MAE)_)?"
    r"(?P<task>long_term_forecast|short_term_forecast)_"
    r"(?P<head>.+)_ft(?P<features>MS|M|S)_"
    r"sl(?P<seq_len>\d+)_ll(?P<label_len>\d+)_pl(?P<pred_len>\d+)_st(?P<step>\d+)_"
    r"batch(?P<batch>\d+)_dm(?P<d_model>\d+)_nh(?P<n_heads>\d+)_el(?P<e_layers>\d+)_"
    r"dl(?P<d_layers>\d+)_df(?P<d_ff>\d+)_lr(?P<lr>[^_]+)_"
    r"(?:pw[^_]+_mw[^_]+_cw[^_]+_rw[^_]+_)?"
    r"lradj(?P<lradj>\d+)_(?P<des>.+)_(?P<itr>\d+)$"
)


# --------------------------------------------------------------------------- #
# Checkpoint / config resolution
# --------------------------------------------------------------------------- #
def parse_checkpoint(path):
    """Return (checkpoint .pth path, dict of hyper-parameters parsed from its folder name)."""
    if os.path.isdir(path):
        ckpt_dir, ckpt_file = path.rstrip("/"), os.path.join(path, "checkpoint.pth")
    else:
        ckpt_dir, ckpt_file = os.path.dirname(path), path
    if not os.path.isfile(ckpt_file):
        raise FileNotFoundError(f"No checkpoint file at {ckpt_file}")

    name = os.path.basename(ckpt_dir)
    m = CKPT_RE.match(name)
    if m is None:
        raise ValueError(f"Cannot parse checkpoint folder name (expected my_train.py naming): {name}")
    cfg = m.groupdict()
    cfg["name"] = name
    cfg["use_latent"] = cfg["mode"] == "LatentV20"

    # head = "<model_id>_<model>_<data>"; data has no underscore, model may have.
    head, cfg["data"] = cfg["head"].rsplit("_", 1)
    for model in sorted(model_dict, key=len, reverse=True):
        if head.endswith("_" + model):
            cfg["model"] = model
            cfg["model_id"] = head[: -len(model) - 1]
            break
    else:
        raise ValueError(f"Unknown backbone in checkpoint name: {name}")

    # Dataset key: the data name itself, or (for 'custom') a token of the model_id.
    if cfg["data"] in DATASETS:
        cfg["dataset"] = cfg["data"]
    else:
        tokens = cfg["model_id"].split("_")
        hits = [k for k in DATASETS if k in tokens or k in cfg["model_id"]]
        cfg["dataset"] = max(hits, key=len) if hits else None
    return ckpt_file, cfg


def find_autoencoder(cfg):
    """Locate the pretrained AE checkpoint matching a latent run (same naming as run_train_all.sh)."""
    pattern = os.path.join(
        "checkpoints",
        f"AutoEncoder_*_{cfg['ae_loss']}_{cfg['dataset']}_*_dm{cfg['d_model']}_dff{cfg['d_ff']}_*",
        "checkpoint.pth",
    )
    hits = sorted(glob.glob(pattern))
    if len(hits) != 1:
        raise FileNotFoundError(
            f"Expected exactly one AE checkpoint matching {pattern}, found {len(hits)}: {hits}. "
            f"Pass --ae_path explicitly.")
    return hits[0]


def build_args(cfg, cli, split_step):
    """Build the training-time argparse namespace via my_utils.args_train (same defaults as training)."""
    if cfg["dataset"] is None and cli.root_path is None:
        raise ValueError(f"Cannot infer dataset for {cfg['name']}; pass --dataset or --root_path/--data_path/--enc_in.")
    root_path, data_path, data, enc_in, patch_len = DATASETS.get(cfg["dataset"], (None, None, cfg["data"], None, 120))
    root_path = cli.root_path or root_path
    data_path = cli.data_path or data_path
    enc_in = cli.enc_in or enc_in

    argv = [
        "tsne_embeddings.py",
        "--task_name", cfg["task"], "--is_training", "0",
        "--model_id", cfg["model_id"], "--model", cfg["model"], "--data", cfg["data"],
        "--root_path", root_path, "--data_path", data_path, "--features", cfg["features"],
        "--seq_len", cfg["seq_len"], "--label_len", cfg["label_len"], "--pred_len", cfg["pred_len"],
        "--step", str(split_step),
        "--enc_in", str(enc_in), "--dec_in", str(enc_in), "--c_out", str(enc_in),
        "--d_model", cfg["d_model"], "--d_ff", cfg["d_ff"], "--n_heads", cfg["n_heads"],
        "--e_layers", cfg["e_layers"], "--d_layers", cfg["d_layers"],
        "--seg_len", "48", "--patch_len", str(patch_len), "--use_norm", "1", "--dropout", "0.1",
        "--batch_size", str(cli.batch_size), "--num_workers", str(cli.num_workers),
        "--des", cfg["des"], "--seed", str(cli.seed),
    ]
    if cfg["use_latent"]:
        argv += ["--use_latent", "--encoder_type", cfg["enc_type"], "--ae_type", "MLP",
                 "--ae_loss", cfg["ae_loss"]]
    # Free-form overrides, e.g. --set seg_len=24 patch_len=96
    for kv in cli.set:
        k, v = kv.split("=", 1)
        argv += [f"--{k}", v]

    saved = sys.argv
    sys.argv = [str(a) for a in argv]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            args = args_train()
    finally:
        sys.argv = saved
    return args


def load_state(module, path, device):
    state = torch.load(path, map_location=device)
    state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
    module.load_state_dict(state)


# --------------------------------------------------------------------------- #
# Feature extraction
# --------------------------------------------------------------------------- #
class Projector:
    """Streams features to a fixed width with a sparse random projection (JL; preserves distances)
    when they are too wide to keep in memory; otherwise passes them through unchanged."""

    def __init__(self, max_dim, seed):
        self.max_dim, self.seed, self.rp = max_dim, seed, None

    def __call__(self, feats):
        if feats.shape[1] <= self.max_dim:
            return feats
        if self.rp is None:
            self.rp = SparseRandomProjection(n_components=self.max_dim, dense_output=True,
                                             random_state=self.seed).fit(feats[:1])
        return self.rp.transform(feats).astype(np.float32)


def find_embed_module(model, model_name, override):
    name = override or EMBED_MODULE.get(model_name)
    modules = dict(model.named_modules())
    if name is not None:
        if name not in modules:
            raise KeyError(f"Module '{name}' not found in {model_name}. Available: {list(modules)[:40]} ...")
        return name, modules[name]
    linears = [(n, m) for n, m in modules.items() if isinstance(m, nn.Linear)]
    if not linears:
        raise RuntimeError(f"No nn.Linear in {model_name}; pass --embed_module.")
    print(f"[warn] no embedding hook registered for {model_name}; using input of last Linear '{linears[-1][0]}'")
    return linears[-1]


@torch.no_grad()
def extract(model, encoder, args, cfg, loader, device, embed_module, latent_norm, cli):
    """Run the model on `loader`; return window embeddings, AE latent of each step (latent only), metrics."""
    captured = {}

    def hook(_, inputs):
        captured["x"] = inputs[0]

    handle = embed_module.register_forward_pre_hook(hook)
    proj = Projector(cli.proj_dim, cli.seed)
    feats, sq_err, abs_err, n_el = [], 0.0, 0.0, 0
    f_dim = -1 if args.features == "MS" else 0
    encoder_type = getattr(args, "encoder_type", "AE")

    for batch_x, batch_y, batch_x_mark, batch_y_mark in loader:
        batch_x = batch_x.float().to(device)
        batch_y = batch_y.float().to(device)
        batch_x_mark = batch_x_mark.float().to(device)
        batch_y_mark = batch_y_mark.float().to(device)
        B = batch_x.size(0)

        if cfg["use_latent"]:
            z_x = encoder_encode(encoder, batch_x, encoder_type, latent_norm)
            dec_inp = build_dec_inp_latent(z_x, args.label_len, args.pred_len, args.d_model, device)
            z_pred = model(z_x, batch_x_mark, dec_inp, batch_y_mark)[:, -args.pred_len:, :]
            out = encoder_decode(encoder, z_pred, encoder_type)
        else:
            dec_inp = build_dec_inp_original(batch_y, args.label_len, args.pred_len, device)
            out = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[:, -args.pred_len:, :]

        err = out[:, :, f_dim:] - batch_y[:, -args.pred_len:, f_dim:]
        sq_err += err.pow(2).sum().item()
        abs_err += err.abs().sum().item()
        n_el += err.numel()

        # Hooked tensor may have the batch folded in (e.g. SegRNN: [1, B*C*M, d]); batch is
        # always the outermost index, so a plain reshape recovers one row per window.
        emb = captured.pop("x").contiguous().reshape(B, -1).float().cpu().numpy()
        feats.append(proj(emb))

    handle.remove()
    return np.concatenate(feats), {"mse": sq_err / n_el, "mae": abs_err / n_el}


@torch.no_grad()
def ae_latent_states(encoder, args, x, device, latent_norm, batch=4096):
    """Point-wise AE latent z_t = E(x_t) for every time step of x ([T, C])."""
    encoder_type = getattr(args, "encoder_type", "AE")
    zs = []
    for i in range(0, len(x), batch):
        xt = torch.from_numpy(x[i:i + batch]).float().to(device).unsqueeze(0)  # [1, T, C]
        zs.append(encoder_encode(encoder, xt, encoder_type, latent_norm)[0].cpu().numpy())
    return np.concatenate(zs)


# --------------------------------------------------------------------------- #
# t-SNE + plotting
# --------------------------------------------------------------------------- #
def run_tsne(feats, cli):
    x = feats.astype(np.float32)
    x = (x - x.mean(0)) / (x.std(0) + 1e-8) if cli.standardize else x - x.mean(0)
    if x.shape[1] > cli.pca_dim:
        x = PCA(n_components=min(cli.pca_dim, len(x) - 1), random_state=cli.seed).fit_transform(x)
    perplexity = min(cli.perplexity, max(5.0, (len(x) - 1) / 3))
    return TSNE(n_components=2, perplexity=perplexity, init="pca", learning_rate="auto",
                random_state=cli.seed).fit_transform(x)


def plot(panel, out_path):
    """Save one t-SNE scatter (coloured by time index) as its own figure."""
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    sc = ax.scatter(panel["xy"][:, 0], panel["xy"][:, 1], c=panel["t"], cmap="viridis", s=4, linewidths=0)
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label("time step", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    ax.set_title(panel["title"], fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def subsample_idx(n, max_points):
    return np.arange(n) if n <= max_points else np.linspace(0, n - 1, max_points).round().astype(int)


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", nargs="+", required=True,
                   help="One or more checkpoint folders (or their checkpoint.pth) from my_train.py. "
                        "All must use the same dataset; each gets its own plot.")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--max_points", type=int, default=3000, help="Max points per t-SNE plot.")
    p.add_argument("--window_step", type=int, default=None,
                   help="Stride between plotted windows (default: chosen so #windows <= max_points).")
    p.add_argument("--ae_path", default=None, help="Pretrained AE checkpoint (latent runs; default: auto-detect).")
    p.add_argument("--use_latent_norm", action="store_true",
                   help="Apply the fixed LayerNorm to Z_X. Only if training used --use_latent_norm "
                        "(run_train_all.sh does not).")
    p.add_argument("--dataset", default=None, choices=list(DATASETS),
                   help="Override the dataset inferred from the checkpoint name.")
    p.add_argument("--root_path", default=None)
    p.add_argument("--data_path", default=None)
    p.add_argument("--enc_in", type=int, default=None)
    p.add_argument("--set", nargs="*", default=[],
                   help="Extra training args that differ from run_train_all.sh, e.g. --set seg_len=24 patch_len=96")
    p.add_argument("--embed_module", default=None,
                   help="Module whose input is taken as the embedding (default: per-backbone final layer).")
    p.add_argument("--perplexity", type=float, default=30.0)
    p.add_argument("--pca_dim", type=int, default=50, help="PCA width before t-SNE.")
    p.add_argument("--proj_dim", type=int, default=1024,
                   help="Embeddings wider than this are random-projected to it while streaming.")
    p.add_argument("--standardize", action="store_true", help="z-score features before PCA/t-SNE.")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--device", default=None, help="cuda / cuda:0 / cpu (default: cuda if available).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=None, help="Output path prefix (default: result/tsne/<auto>). Each plot is saved as "
                        "<prefix>_<plot>.png; a single <prefix>.npz holds all 2-D coordinates.")
    cli = p.parse_args()

    device = torch.device(cli.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    set_seed(cli.seed)

    runs = [parse_checkpoint(c) for c in cli.checkpoint]
    for _, cfg in runs:
        if cli.dataset:
            cfg["dataset"] = cli.dataset
    datasets = {cfg["dataset"] for _, cfg in runs}
    if len(datasets) != 1:
        raise ValueError(f"All checkpoints must share one dataset, got {datasets}")
    dataset_name = datasets.pop()

    panels, raw_done, npz = [], False, {}
    for ckpt_file, cfg in runs:
        tag = f"{cfg['model']} ({'LatentTSF' if cfg['use_latent'] else 'Standard'})"
        print(f"\n=== {tag}: {cfg['name']}")

        # Probe the split length at step 1, then pick a stride that caps #windows.
        args = build_args(cfg, cli, 1)
        with contextlib.redirect_stdout(io.StringIO()):
            data_set, _ = data_provider(args, cli.split)
        step = cli.window_step or max(1, math.ceil(len(data_set) / cli.max_points))
        args.step = step
        data_set.step = step  # dataset reads self.step in __getitem__/__len__
        loader = DataLoader(data_set, batch_size=cli.batch_size, shuffle=False,
                            num_workers=cli.num_workers, drop_last=False)
        print(f"split={cli.split}: {len(data_set)} windows (stride {step}), "
              f"{len(data_set.data_x)} time steps, {data_set.data_x.shape[1]} channels")

        # ---- Raw observations (once): one point per time step ----
        if not raw_done:
            raw = np.asarray(data_set.data_x, dtype=np.float32)
            idx = subsample_idx(len(raw), cli.max_points)
            print(f"t-SNE on raw observations: {len(idx)} points x {raw.shape[1]} dims")
            xy = run_tsne(raw[idx], cli)
            panels.append(dict(xy=xy, t=idx, title=f"{dataset_name}: Raw Observations", name="raw"))
            npz["raw_xy"], npz["raw_t"] = xy, idx
            raw_done = True

        # ---- Build model exactly as my_train.py does ----
        encoder, latent_norm = None, None
        if cfg["use_latent"]:
            ae_path = cli.ae_path or find_autoencoder(cfg)
            print(f"AE: {ae_path}")
            encoder = (MaskedAutoEncoder(args) if cfg["enc_type"] == "MAE" else get_autoencoder(args)).float()
            load_state(encoder, ae_path, device)
            encoder.to(device).eval()
            if cli.use_latent_norm:
                latent_norm = nn.LayerNorm(args.d_model, elementwise_affine=False).to(device)
            model_args = copy.copy(args)
            model_args.enc_in = model_args.dec_in = model_args.c_out = args.d_model
        else:
            model_args = args
        model = model_dict[args.model].Model(model_args).float()
        load_state(model, ckpt_file, device)
        model.to(device).eval()

        # ---- AE latent states z_t (latent runs): one point per time step ----
        if encoder is not None and cfg["enc_type"] == "AE":
            raw = np.asarray(data_set.data_x, dtype=np.float32)
            idx = subsample_idx(len(raw), cli.max_points)
            z = ae_latent_states(encoder, args, raw[idx], device, latent_norm)
            print(f"t-SNE on AE latent states: {z.shape}")
            xy = run_tsne(z, cli)
            panels.append(dict(xy=xy, t=idx, title="AutoEncoder Latent States", name=f"{cfg['model']}-latent-ae"))
            npz[f"{cfg['model']}_latent_ae_xy"], npz[f"{cfg['model']}_latent_ae_t"] = xy, idx

        # ---- Backbone embeddings: one point per window ----
        mod_name, mod = find_embed_module(model, args.model, cli.embed_module)
        feats, metrics = extract(model, encoder, args, cfg, loader, device, mod, latent_norm, cli)
        t = np.arange(len(feats)) * step  # window start index within the split
        print(f"embeddings: input of '{mod_name}', {feats.shape}; "
              f"MSE {metrics['mse']:.4f} MAE {metrics['mae']:.4f}")
        xy = run_tsne(feats, cli)
        key = f"{cfg['model']}_{'latent' if cfg['use_latent'] else 'orig'}"
        panels.append(dict(xy=xy, t=t, title=tag, name=key.replace("_", "-")))
        npz[f"{key}_xy"], npz[f"{key}_t"] = xy, t

        del model, encoder
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out = cli.out
    if out is None:
        tags = "_".join(f"{c['model']}-{'latent' if c['use_latent'] else 'orig'}" for _, c in runs)
        out = os.path.join("result", "tsne", f"tsne_{dataset_name}_{cli.split}_{tags}.png")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    stem = os.path.splitext(out)[0]
    print()
    for panel in panels:
        path = f"{stem}_{panel['name']}.png"
        plot(panel, path)
        print(f"Saved {path}")
    np.savez(stem + ".npz", **npz)
    print(f"Saved {stem}.npz (2-D coordinates of every plot)")


if __name__ == "__main__":
    main()
