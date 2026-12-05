"""[OUR CODE] Launch an upstream LatentTSF script unchanged, with small compatibility shims.

Usage:  python upstream_entry.py <abs path to upstream my_train.py> <args...>

Shims (none edits the authors' files):
  * torch.backends.mps.empty_cache -> torch.mps.empty_cache
    Upstream calls a function that does not exist in PyTorch, which crashes the
    clean-up step after testing on Apple-silicon GPUs. CUDA/CPU paths are untouched.
  * LATENTTS_ENCODER=vae  (add-on experiment addon_vae_exp1: drop-in VAE)
    my_train.py builds its frozen encoder with my_AE.get_autoencoder(args). We replace
    that one function so it builds Experiments/addon_vae_exp1/vae.VariationalAutoEncoder (widths
    from the vae_config.json next to --autoencoder_path). my_train.py then loads the VAE
    checkpoint, freezes it, and uses encode() = posterior mean and decode() exactly as
    it uses the AE: same Stage-2 losses, same test loop, same MSE/MAE.
"""
import json
import os
import runpy
import sys
from pathlib import Path

import torch

if not hasattr(torch.backends.mps, "empty_cache") and hasattr(torch, "mps"):
    torch.backends.mps.empty_cache = torch.mps.empty_cache  # type: ignore[attr-defined]

ADDON = Path(__file__).resolve().parents[1] / "addon_vae_exp1"  # drop-in VAE experiment


def _register_vae() -> None:
    sys.path.insert(0, str(ADDON))
    import my_AE  # the authors' module (resolved from the upstream folder on sys.path)
    from vae import VariationalAutoEncoder

    def get_autoencoder(args):
        cfg_path = Path(args.autoencoder_path).with_name("vae_config.json")
        cfg = json.loads(cfg_path.read_text())
        if (cfg["enc_in"], cfg["d_model"], cfg["d_ff"]) != (args.enc_in, args.d_model, args.d_ff):
            raise ValueError(f"VAE checkpoint widths {cfg} do not match the run's "
                             f"enc_in/d_model/d_ff = {args.enc_in}/{args.d_model}/{args.d_ff}")
        print(f"[addon] Using drop-in VAE (latent_act={cfg['latent_act']}, beta_kl={cfg['beta_kl']}) "
              f"from {cfg_path.parent.name}; Stage 2 uses the posterior mean")
        return VariationalAutoEncoder(cfg["enc_in"], cfg["d_model"], cfg["d_ff"], cfg["latent_act"])

    my_AE.get_autoencoder = get_autoencoder  # my_train.py's `from my_AE import get_autoencoder` picks this up


if __name__ == "__main__":
    script, sys.argv = sys.argv[1], sys.argv[1:]
    # the upstream package imports (models, layers, utils, ...) resolve from the script's folder,
    # so the process can run from Experiments/runs/ and write nothing into the authors' tree
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    if os.environ.get("LATENTTS_ENCODER", "ae").lower() == "vae":
        _register_vae()
    runpy.run_path(script, run_name="__main__")
