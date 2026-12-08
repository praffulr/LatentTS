"""Cut the t-SNE panels of paper Fig. 7 (ETTh1, iTransformer) out of the paper PDF for the slides.

    python scripts/paper_extract/crop_tsne_panels.py [path/to/LatentTimeSeriesForecasting.pdf]
    (or: make tsne-panels)

The t-SNE scatter plots are embedded in the PDF as JPEG images at full resolution (1427 x 1234 px for
the raw data, 4583 x 1234 px for each strip of three training stages), so `pdfimages` gets them without
any loss; nothing is re-rendered. Each slide panel = the strip's own colour bar (time step, with its
tick numbers) + the panel at 100 % training, the same composition as the Fig. 1 panels
(figures/paper/fig1_tsne_*_scale.png). The numbers shown on the slides (distance, MAE) are typed in
sections/01_motivation.tex from notes/paper_results_full.md, not read from the images.

Writes figures/paper/fig7_tsne_{raw,standard,latenttsf}_scale.png.
Needs poppler (pdfimages) and Pillow/numpy (latentts_env). Runs on macOS and Linux.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PRES = HERE.parent.parent                                   # Presentation/
ROOT = PRES.parent                                          # repository root
PDF = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "Source" / "LatentTimeSeriesForecasting.pdf"
OUT = PRES / "figures" / "paper"

# figure: (PDF page, {panel: index of the embedded image on that page, as listed by `pdfimages -list`})
# Page 14 holds Fig. 7 (images 0-5) and Fig. 8 (images 6-11).
FIGURES = {
    "fig7": (14, {"raw": 1, "standard": 2, "latenttsf": 0}),
}
# Column layout of the embedded images (identical in Fig. 1, 7 and 8), in pixels:
COLOURBAR = (20, 300)     # colour bar + tick numbers at the left of each image
LAST_PANEL = (3170, 4510)  # third panel of a strip = 100 % training
RAW = (20, 1370)          # raw-data image: colour bar and scatter side by side


def extract(page: int, tmp: Path) -> list[Path]:
    subprocess.run(["pdfimages", "-f", str(page), "-l", str(page), "-png", str(PDF), str(tmp / "img")],
                   check=True, capture_output=True)
    return sorted(tmp.glob("img-*.png"))


def main() -> None:
    if not PDF.exists():
        sys.exit(f"paper PDF not found: {PDF}")
    for fig, (page, panels) in FIGURES.items():
        with tempfile.TemporaryDirectory() as t:
            imgs = extract(page, Path(t))
            for name, idx in panels.items():
                a = np.asarray(Image.open(imgs[idx]).convert("RGB"))
                if a.shape[1] < 2000:                                     # raw data: one panel
                    out = a[:, RAW[0]:RAW[1]]
                else:                                                     # strip: colour bar + 100 % panel
                    out = np.concatenate([a[:, COLOURBAR[0]:COLOURBAR[1]], a[:, LAST_PANEL[0]:LAST_PANEL[1]]], axis=1)
                dst = OUT / f"{fig}_tsne_{name}_scale.png"
                Image.fromarray(out).save(dst, optimize=True)
                print("wrote", dst.relative_to(PRES), out.shape[1], "x", out.shape[0])


if __name__ == "__main__":
    main()
