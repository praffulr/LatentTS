"""[OUR CODE] Launch an upstream LatentTSF script unchanged, with small compatibility shims.

Usage:  python upstream_entry.py <abs path to upstream my_train.py> <args...>

Shims (no effect on results, only on whether the script can finish):
  * torch.backends.mps.empty_cache -> torch.mps.empty_cache
    Upstream calls a function that does not exist in PyTorch, which crashes the
    clean-up step after testing on Apple-silicon GPUs. CUDA/CPU paths are untouched.
"""
import os
import runpy
import sys

import torch

if not hasattr(torch.backends.mps, "empty_cache") and hasattr(torch, "mps"):
    torch.backends.mps.empty_cache = torch.mps.empty_cache  # type: ignore[attr-defined]

if __name__ == "__main__":
    script, sys.argv = sys.argv[1], sys.argv[1:]
    # the upstream package imports (models, layers, utils, ...) resolve from the script's folder,
    # so the process can run from Experiments/runs/ and write nothing into the authors' tree
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    runpy.run_path(script, run_name="__main__")
