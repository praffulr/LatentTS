"""Cut the frequency-spectrum panels of paper Fig. 1 (Electricity, iTransformer; bottom row) out of the paper PDF.

    python scripts/paper_extract/crop_spectrum_panels.py [path/to/LatentTimeSeriesForecasting.pdf]
    (or: make spectrum-panels)

The spectra are embedded on p. 2 of the PDF as JPEG images at full resolution (1234 x 784 px for the raw
data, 3634 x 934 px for each strip of three training stages), so `pdfimages` gets them without loss;
nothing is re-rendered. Each slide panel = the strip's own y-axis tick labels + the panel at 100 % training,
the same composition as the t-SNE panels (crop_tsne_panels.py). The raw-data spectrum is used whole.

Writes figures/paper/fig1_spec_{raw,standard,latenttsf}_hr.png.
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

PAGE = 2
# panel: index of the embedded image on p. 2 (`pdfimages -list`): 0 raw spectrum, 3 / 5 spectrum strips
PANELS = {"raw": 0, "standard": 3, "latenttsf": 5}
# Column layout of the strips, in pixels (panel frames at 189-191, 1301-1303, 1341-1343, 2453-2455, 2492-2494, 3604-3606):
YLABELS = (0, 189)        # y-axis tick labels left of the first panel
LAST_PANEL = (2492, None)  # third panel = 100 % training, up to the right edge


def main() -> None:
    if not PDF.exists():
        sys.exit(f"paper PDF not found: {PDF}")
    with tempfile.TemporaryDirectory() as t:
        subprocess.run(["pdfimages", "-f", str(PAGE), "-l", str(PAGE), "-png", str(PDF), str(Path(t) / "img")],
                       check=True, capture_output=True)
        imgs = sorted(Path(t).glob("img-*.png"))
        for name, idx in PANELS.items():
            a = np.asarray(Image.open(imgs[idx]).convert("RGB"))
            if a.shape[1] < 2000:                                         # raw data: one panel
                out = a
            else:                                                         # strip: y labels + 100 % panel
                out = np.concatenate([a[:, YLABELS[0]:YLABELS[1]], a[:, LAST_PANEL[0]:LAST_PANEL[1]]], axis=1)
            dst = OUT / f"fig1_spec_{name}_hr.png"
            Image.fromarray(out).save(dst, optimize=True)
            print("wrote", dst.relative_to(PRES), out.shape[1], "x", out.shape[0])


if __name__ == "__main__":
    main()
