"""Re-caption the Latent Chaos meme for the "Questions?" slide.

    python scripts/meme/make_latent_chaos_meme.py

Input:  figures/web/latent_chaos_meme_original.jpeg (645 x 589 px; copy of Source/latentChaos_Meme.jpeg)
Output: figures/web/latent_chaos_meme.jpg: the old caption (5 lines, x 183-402, y 23-152) painted white and replaced
        by CAPTION, centred in the same place, in a bold sans font close to the original.
Needs Pillow; macOS (Arial Bold) and Linux (DejaVu Sans Bold / Liberation Sans Bold).
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

WEB = Path(__file__).resolve().parents[2] / "figures" / "web"
CAPTION = ["They don't know", "that the authors", "didn't publish their", "plotting code"]
ERASE = [(176, 16, 412, 140),    # left, top, right, bottom: the old caption; the head ends at x = 169,
         (188, 140, 412, 158)]   # the shoulder reaches x = 181 below y = 140
CENTRE_X, CENTRE_Y = 296, 88     # centre of the old caption block
SIZE, LEADING = 22, 27           # px: as in the original (cap-to-descender ~21 px, 27 px between lines)
FONTS = ["/System/Library/Fonts/Supplemental/Arial Bold.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]

font = next(ImageFont.truetype(f, SIZE) for f in FONTS if Path(f).exists())
img = Image.open(WEB / "latent_chaos_meme_original.jpeg").convert("RGB")
draw = ImageDraw.Draw(img)
for box in ERASE:
    draw.rectangle(box, fill="white")
top = CENTRE_Y - LEADING * (len(CAPTION) - 1) / 2
for k, line in enumerate(CAPTION):
    draw.text((CENTRE_X, top + k * LEADING), line, font=font, fill="black", anchor="mm")
img.save(WEB / "latent_chaos_meme.jpg", quality=95)
print("wrote figures/web/latent_chaos_meme.jpg", img.size)
