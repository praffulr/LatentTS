"""Cut the title ("The Information Bottleneck") off the web image; the slide title carries it instead.

    python scripts/paper_extract/crop_ib_image.py

Input:  figures/web/information_bottleneck.jpg (738 x 414 px; title text in rows 0-55, diagram from row 133)
Output: figures/web/information_bottleneck_notitle.jpg, the X -> Z -> Y diagram only. Needs Pillow; macOS and Linux.
"""
from pathlib import Path

from PIL import Image

WEB = Path(__file__).resolve().parents[2] / "figures" / "web"
BOX = (0, 100, 738, 414)   # left, top, right, bottom in px: title rows removed, ~30 px margin kept above the boxes

img = Image.open(WEB / "information_bottleneck.jpg").crop(BOX)
img.save(WEB / "information_bottleneck_notitle.jpg", quality=95)
print("wrote figures/web/information_bottleneck_notitle.jpg", img.size)
