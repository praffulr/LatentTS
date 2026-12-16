"""Copy our add-on figures from Source/Addon (gitignored) into figures/addon/, so the deck builds without Source/.

    python scripts/addon_extract/copy_addon_figures.py

Inputs (Source/Addon/):
  models.jpeg                                   screenshot of model_dict in the paper's released training code
  <B>-tsne/tsne_electricity_test_<B>-latent_<B>-orig_{raw,<B>-orig,<B>-latent}.png   (899 x 899 px each)
    one t-SNE panel per file: raw observations, <B> standard, <B> + LatentTSF (the -latent-ae panel is not used)
Outputs (figures/addon/):
  models_1.jpeg, models_2.jpeg: the code (left 600 px; the right half is empty editor) split after line 50 into
    two halves, shown side by side on the slide; tsne_raw.png (the raw panel is the same file for every backbone),
  tsne_<B>_standard.png, tsne_<B>_latenttsf.png;
  tsne_iTransformer_standard.png, tsne_iTransformer_latenttsf.png (our run of the paper's backbone, compared with
    the paper's Fig. 1 panels)
The t-SNE panels lose their matplotlib title (rows 0-51; the slide gives the headings); the colour bar stays.
Needs Pillow; macOS and Linux.
"""
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT.parent / "Source" / "Addon"
OUT = ROOT / "figures" / "addon"
BACKBONES = ["SegRNN", "TSMixer", "TimeFilter"]   # order of the add-on backbone slide
MODELS_RIGHT = 600                                # the code; the longest line ends at x ~545
MODELS_SPLIT = 439                                # blank row between line 50 (TSMixer) and line 51 (SegRNN)
TITLE_ROWS = 52                                   # title text ends at row ~47, plot frame starts at ~58


def crop(src: Path, dst: Path) -> None:
    img = Image.open(src)
    img.crop((0, TITLE_ROWS, img.width, img.height)).save(dst, optimize=True)
    print("wrote", dst.relative_to(ROOT))


OUT.mkdir(parents=True, exist_ok=True)
models = Image.open(SRC / "models.jpeg")
for k, (top, bottom) in enumerate([(0, MODELS_SPLIT), (MODELS_SPLIT, models.height)], start=1):
    models.crop((0, top, MODELS_RIGHT, bottom)).save(OUT / f"models_{k}.jpeg", quality=95)
    print("wrote", (OUT / f"models_{k}.jpeg").relative_to(ROOT))
for b in BACKBONES:
    stem = SRC / f"{b}-tsne" / f"tsne_electricity_test_{b}-latent_{b}-orig_"
    if b == BACKBONES[0]:
        crop(Path(f"{stem}raw.png"), OUT / "tsne_raw.png")
    crop(Path(f"{stem}{b}-orig.png"), OUT / f"tsne_{b}_standard.png")
    crop(Path(f"{stem}{b}-latent.png"), OUT / f"tsne_{b}_latenttsf.png")

# our iTransformer run, standard and + LatentTSF, for the comparison with the paper's Fig. 1 (last add-on slide)
stem = SRC / "iTransformer-tsne" / "tsne_electricity_test_iTransformer-latent_iTransformer-orig_"
crop(Path(f"{stem}iTransformer-orig.png"), OUT / "tsne_iTransformer_standard.png")
crop(Path(f"{stem}iTransformer-latent.png"), OUT / "tsne_iTransformer_latenttsf.png")
