"""[OUR CODE] Launch an upstream LatentTSF script unchanged, with small compatibility shims.

Usage:  python upstream_entry.py <abs path to upstream my_train.py> <args...>

Shims (none edits the authors' files):
  * torch.backends.mps.empty_cache -> torch.mps.empty_cache
    Upstream calls a function that does not exist in PyTorch, which crashes the
    clean-up step after testing on Apple-silicon GPUs. CUDA/CPU paths are untouched.
  * LATENTTS_ENCODER=vae  (add-on experiments addon_vae_exp1 / addon_vae_exp2)
    my_train.py builds its frozen encoder with my_AE.get_autoencoder(args). We replace
    that one function so it builds the VariationalAutoEncoder from the experiment folder
    named in the vae_config.json next to --autoencoder_path ("experiment", default
    addon_vae_exp1). my_train.py then loads the VAE checkpoint, freezes it, and calls its
    encode() and decode() exactly as it does for the AE: same Stage-2 losses, same test
    loop, same MSE/MAE. exp1's encode() returns the posterior mean; exp2's returns a
    posterior sample (variational inference).
  * LATENTTS_ENCODER=vrnn  (add-on addon_vrnn)
    Same swap, building the VRNN from Experiments/addon_vrnn/vrnn.py with the widths in the
    vrnn_config.json next to --autoencoder_path. Its encode() runs the recurrence over the
    window and returns the posterior samples; decode() runs the generative recurrence.
"""
import importlib.util
import inspect
import json
import os
import runpy
import sys
from pathlib import Path

import torch

# Only matters when --gpu_type mps; a no-op on CUDA and CPU (and on builds without an MPS backend).
_mps_backend, _mps = getattr(torch.backends, "mps", None), getattr(torch, "mps", None)
if _mps_backend is not None and _mps is not None and not hasattr(_mps_backend, "empty_cache"):
    _mps_backend.empty_cache = _mps.empty_cache  # type: ignore[attr-defined]

EXPERIMENTS = Path(__file__).resolve().parents[1]  # Experiments/


def _load_class(experiment: str, module: str, cls: str):
    """<cls> from Experiments/<experiment>/<module>.py, loaded by path (add-ons may reuse module
    names, e.g. every VAE experiment has a vae.py, so a plain import would clash)."""
    path = EXPERIMENTS / experiment / f"{module}.py"
    spec = importlib.util.spec_from_file_location(f"{experiment}_{module}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, cls)


def _load_vae_class(experiment: str):
    """VariationalAutoEncoder from Experiments/<experiment>/vae.py."""
    return _load_class(experiment, "vae", "VariationalAutoEncoder")


def _check_widths(cfg: dict, args) -> None:
    if (cfg["enc_in"], cfg["d_model"], cfg["d_ff"]) != (args.enc_in, args.d_model, args.d_ff):
        raise ValueError(f"encoder checkpoint widths {cfg} do not match the run's "
                         f"enc_in/d_model/d_ff = {args.enc_in}/{args.d_model}/{args.d_ff}")


def _register_vrnn() -> None:
    import my_AE  # the authors' module (resolved from the upstream folder on sys.path)

    def get_autoencoder(args):
        cfg_path = Path(args.autoencoder_path).with_name("vrnn_config.json")
        cfg = json.loads(cfg_path.read_text())
        _check_widths(cfg, args)
        cls = _load_class(cfg.get("experiment", "addon_vrnn"), "vrnn", "VRNN")
        print(f"[addon] Using VRNN (rnn_hidden={cfg['rnn_hidden_size']}, mlp_layers={cfg['num_mlp_layers']}, "
              f"encode={cfg.get('encode', 'sample')}) from {cfg_path.parent.name}")
        return cls(cfg["enc_in"], cfg["d_model"], cfg["d_ff"],
                   rnn_hidden_size=cfg["rnn_hidden_size"], num_mlp_layers=cfg["num_mlp_layers"])

    my_AE.get_autoencoder = get_autoencoder


def _register_vae() -> None:
    import my_AE  # the authors' module (resolved from the upstream folder on sys.path)

    def get_autoencoder(args):
        cfg_path = Path(args.autoencoder_path).with_name("vae_config.json")
        cfg = json.loads(cfg_path.read_text())
        _check_widths(cfg, args)
        experiment = cfg.get("experiment", "addon_vae_exp1")
        cls = _load_vae_class(experiment)
        kwargs = {"latent_act": cfg["latent_act"]} if "latent_act" in inspect.signature(cls).parameters else {}
        print(f"[addon] Using {experiment} VAE (beta_kl={cfg['beta_kl']}, encode={cfg.get('encode', 'mean')}) "
              f"from {cfg_path.parent.name}")
        return cls(cfg["enc_in"], cfg["d_model"], cfg["d_ff"], **kwargs)

    my_AE.get_autoencoder = get_autoencoder  # my_train.py's `from my_AE import get_autoencoder` picks this up


if __name__ == "__main__":
    script, sys.argv = sys.argv[1], sys.argv[1:]
    # the upstream package imports (models, layers, utils, ...) resolve from the script's folder,
    # so the process can run from Experiments/runs/ and write nothing into the authors' tree
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    encoder = os.environ.get("LATENTTS_ENCODER", "ae").lower()
    if encoder == "vae":
        _register_vae()
    elif encoder == "vrnn":
        _register_vrnn()
    runpy.run_path(script, run_name="__main__")
