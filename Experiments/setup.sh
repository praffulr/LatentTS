#!/usr/bin/env bash
# Fetch the official LatentTSF code (pinned commit) and the benchmark datasets.
# Portable: Linux and macOS (no GNU-only flags, no bash-4 features).
#
#   conda activate latentts_env
#   bash Experiments/setup.sh                       # code + the 8 datasets we use
#   bash Experiments/setup.sh ETTh1 weather         # code + only these datasets
#
# Everything lands in Experiments/third_party/ (git-ignored).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_URL="https://github.com/Muyiiiii/LatentTSF.git"
REPO_COMMIT="7c8ae947ee1220bf4e788ace6bc2f0f122cb26c2"   # state reviewed for the talk (22.05.2026)
DEST="$HERE/third_party/LatentTSF"

if [ "$#" -gt 0 ]; then
  DATASETS="$*"
else
  DATASETS="ETTh1 ETTh2 ETTm1 ETTm2 electricity traffic weather exchange_rate"
fi

# ---------------------------------------------------------------- code
if [ ! -d "$DEST/.git" ]; then
  mkdir -p "$HERE/third_party"
  git clone "$REPO_URL" "$DEST"
fi
git -C "$DEST" fetch --quiet origin "$REPO_COMMIT" 2>/dev/null || true
git -C "$DEST" checkout --quiet "$REPO_COMMIT"
echo "[setup] LatentTSF code at $(git -C "$DEST" rev-parse --short HEAD) in $DEST"

# ---------------------------------------------------------------- data
# Same files as upstream download_datasets.py (HF dataset repo
# thuml/Time-Series-Library), fetched as raw CSVs with curl and saved where
# the upstream loaders expect them (./dataset/... inside the code checkout).
HF_BASE="${HF_ENDPOINT:-https://huggingface.co}/datasets/thuml/Time-Series-Library/resolve/main"
for name in $DATASETS; do
  case "$name" in
    ETTh1|ETTh2|ETTm1|ETTm2) rel="ETT-small/$name.csv" ;;
    electricity|traffic|weather|exchange_rate) rel="$name/$name.csv" ;;
    *) echo "[setup] unknown dataset '$name' (valid: ETTh1 ETTh2 ETTm1 ETTm2 electricity traffic weather exchange_rate)" >&2; exit 1 ;;
  esac
  out="$DEST/dataset/$rel"
  if [ -s "$out" ]; then echo "[setup] $name: already present"; continue; fi
  mkdir -p "$(dirname "$out")"
  curl -fL --retry 3 -o "$out.part" "$HF_BASE/$rel"
  mv "$out.part" "$out"
  echo "[setup] $name: $(($(wc -l < "$out") - 1)) rows -> $out"
done

echo "[setup] done. Try: python Experiments/run_repro.py --dataset ETTh1 --model DLinear --mode latent --pred-lens 96 --epochs 1"
