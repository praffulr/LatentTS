"""Cut the Stage 2 panel out of the paper's Fig. 2 (our label-corrected copy) for the two "How it connects" slides.

    python scripts/paper_extract/crop_fig2_stage2.py

Input:  figures/paper/fig2_paper_corrected.png (2710 x 1568 px; Stage 1 | Stage 2 | Ori)
Output: figures/paper/fig2_stage2.png, the middle dashed box with a small margin. Needs Pillow; macOS and Linux.
"""
from pathlib import Path

from PIL import Image

PAPER = Path(__file__).resolve().parents[2] / "figures" / "paper"
BOX = (735, 20, 2000, 1515)   # left, top, right, bottom in px: the Stage 2 box, Stage 1 and Ori left out

img = Image.open(PAPER / "fig2_paper_corrected.png").crop(BOX)
img.save(PAPER / "fig2_stage2.png", optimize=True)
print("wrote figures/paper/fig2_stage2.png", img.size)
