"""Build notes/paper_results_full.md: every number the LatentTSF paper reports, with full tables.

    python scripts/paper_extract/build_paper_results.py [path/to/LatentTimeSeriesForecasting.pdf]

What it does (needs poppler: pdftotext, pdftocairo, pdfimages, pdftoppm; Python: numpy, Pillow):
  * Tables 1, 2, 7, 8, 9, 10 are parsed from `pdftotext -layout` (too many numbers to type by hand).
  * Tables 3-6 and 11-15 are short; their values are typed in below (TAB_* constants) and checked
    against the extracted text (every value must occur in the PDF text).
  * Fig. 3 is vector graphics: the exact curve vertices are read from an SVG of page 7 and mapped to
    values with the gridlines.
  * Fig. 4 is a raster heatmap: each cell's colour is matched to the colour bar, whose tick marks give
    the value scale. Checked against the 18 numbers printed on the figure.
  * Figures that cannot be turned into numbers are saved as images in notes/paper_figures/.
Runs on macOS and Linux (only poppler + the latentts_env Python packages).
"""
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PRES = HERE.parent.parent                                   # Presentation/
ROOT = PRES.parent                                          # repository root
PDF = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "Source" / "LatentTimeSeriesForecasting.pdf"
OUT_MD = PRES / "notes" / "paper_results_full.md"
FIG_DIR = PRES / "notes" / "paper_figures"

BACKBONES = ["CMoS", "DLinear", "PatchTST", "TimeBase", "TimeXer", "iTransformer"]   # column order in Tab. 1/7
DATASETS_T7 = ["ETTm1", "ETTm2", "ETTh1", "ETTh2", "Traffic", "Electricity"]        # row order in Tab. 1/7
HORIZONS = ["96", "192", "336", "720", "Avg."]
LRS = ["0", "1e-5", "5e-5", "1e-4", "0.001"]
NUM = r"\d\.\d{3}"


def run(*cmd):
    subprocess.run(cmd, check=True, capture_output=True)


def pdf_text(tmp):
    run("pdftotext", "-layout", str(PDF), str(tmp / "paper.txt"))
    return (tmp / "paper.txt").read_text()


def block(text, start, end):
    a = text.index(start)
    return text[a:text.index(end, a + len(start))]


# ---------------------------------------------------------------- Tables 1 and 7
def parse_tab1(text):
    """Tab. 1: dataset -> backbone -> (orig MSE, orig MAE, latent MSE, latent MAE)."""
    b = block(text, "Table 1. Performance comparison", "Datasets. To evaluate")
    out = {}
    for d, nums in re.findall(r"^\s*(ETTm1|ETTm2|ETTh1|ETTh2|Traffic|Electricity) Avg\.\s+((?:%s\s+){23}%s)" % (NUM, NUM), b, re.M):
        v = [float(x) for x in nums.split()]
        out[d] = {bb: tuple(v[4 * i:4 * i + 4]) for i, bb in enumerate(BACKBONES)}
    assert len(out) == 6, out.keys()
    return out


def parse_tab7(text):
    """Tab. 7: dataset -> horizon -> backbone -> (orig MSE, orig MAE, latent MSE, latent MAE)."""
    b = block(text, "Table 7. Performance comparison", "These results suggest")
    rows = re.findall(r"^\s*(?:[A-Za-z]\w*\s+)?(96|192|336|720|Avg\.)\s+((?:%s\s+){23}%s)" % (NUM, NUM), b, re.M)
    assert len(rows) == 30, len(rows)
    out = defaultdict(dict)
    for k, (h, nums) in enumerate(rows):
        d = DATASETS_T7[k // 5]
        assert h == HORIZONS[k % 5], (k, h)
        v = [float(x) for x in nums.split()]
        out[d][h] = {bb: tuple(v[4 * i:4 * i + 4]) for i, bb in enumerate(BACKBONES)}
    return dict(out)


# ---------------------------------------------------------------- AE grids (Tab. 2, 8, 9, 10)
def parse_ae_grid(text, start, end):
    """Returns (reference (MSE, MAE), {'pretrained': grid, 'untrained': grid}); grid[dec_lr][enc_lr] = (MSE, MAE)."""
    b = block(text, start, end)
    ref = re.search(r"\(\s*(%s)\s*/\s*(%s)\s*\)" % (NUM, NUM), b)
    rows = re.findall(r"(?:^|\s)(0|1e-5|5e-5|1e-4|0\.001)\s+((?:%s\s+){9}%s)\s*$" % (NUM, NUM), b, re.M)
    assert len(rows) == 10, (start, len(rows))
    grids = {}
    for name, part in (("pretrained", rows[:5]), ("untrained", rows[5:])):
        g = {}
        for lr, (dec, nums) in zip(LRS, part):
            assert dec == lr, (start, dec, lr)
            v = [float(x) for x in nums.split()]
            g[dec] = {e: (v[2 * i], v[2 * i + 1]) for i, e in enumerate(LRS)}
        grids[name] = g
    return (float(ref.group(1)), float(ref.group(2))), grids


# ---------------------------------------------------------------- small tables (typed in, checked below)
TAB4 = [("ETTm1", 7, "34465, 11521, 11521", "15 min"), ("ETTm2", 7, "34465, 11521, 11521", "15 min"),
        ("ETTh1", 7, "8545, 2881, 2881", "1 hour"), ("ETTh2", 7, "8545, 2881, 2881", "1 hour"),
        ("Electricity", 321, "18317, 2633, 5261", "1 hour"), ("Traffic", 862, "12185, 1757, 3509", "1 hour"),
        ("Weather", 21, "36792, 5271, 10540", "10 min")]
TAB5 = [("Seq Len (L)", "720"), ("Pred Lens (T)", "{96, 192, 336, 720}"), ("Train Epochs", "100"),
        ("Patience", "5"), ("Layers (E/D)", "2/1"), ("N-Heads", "4"), ("Dropout", "0.1"),
        ("LR Scheduler", "Cosine"), ("AE Type", "MLP"), ("AE Seq Len", "24"), ("AE Loss", "MAE"),
        ("MSE Weight (alpha)", "10.0"), ("Align Weight (beta)", "15.0"), ("Freeze AE", "True")]
TAB6 = [("ETTh1", 7, 32, 64, 256, "0.0003"), ("ETTh2", 7, 64, 128, 256, "0.0003"),
        ("ETTm1", 7, 32, 64, 256, "0.0003"), ("ETTm2", 7, 64, 128, 256, "0.0003"),
        ("Electricity", 321, 512, 1024, 32, "0.0010"), ("Traffic", 862, 512, 1024, 32, "0.0010")]
TAB11 = [("ETTh1", "Observation", "–", "2.86", "0.913"), ("ETTh1", "Latent", "0.015", "3.36", "0.983"),
         ("Electricity", "Observation", "–", "7.89", "0.894"), ("Electricity", "Latent", "0.023", "34.90", "0.967")]
TAB12_COLS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Electricity"]
TAB12 = [("(a) LatentTSF (full)", [0.4197, 0.4225, 0.3543, 0.2582, 0.1820]),
         ("(b) LatentTSF w/o L_Align", [0.4222, 0.4311, 0.3562, 0.2634, 0.1830]),
         ("(c) DLinear + L_Align on observation space", [0.4274, 0.5063, 0.3548, 0.2595, 0.1960]),
         ("(d) DLinear (baseline)", [0.4275, 0.5004, 0.3578, 0.2661, 0.2006])]
TAB13 = [("10% epochs (50 ep)", [0.4157, 0.3926, 0.1914]), ("30% epochs (150 ep)", [0.4193, 0.3998, 0.1954]),
         ("60% epochs (300 ep)", [0.4204, 0.4009, 0.2071]), ("100% epochs (500 ep)", [0.4216, 0.3989, 0.1951]),
         ("Observation-space baseline (DLinear)", [0.4275, 0.5004, 0.2006])]
TAB14_NOISE = [("0 (clean)", [0.4275, 0.4197, 0.4366, 0.4174]), ("0.1", [0.4279, 0.4202, 0.4374, 0.4171]),
               ("0.2", [0.4291, 0.4218, 0.4401, 0.4170]), ("0.5", [0.4379, 0.4323, 0.4624, 0.4266])]
TAB14_MISS = [("0%", [0.4275, 0.4197, 0.4366, 0.4174]), ("10%", [0.4453, 0.4369, 0.4490, 0.4261]),
              ("20%", [0.4713, 0.4635, 0.4698, 0.4443]), ("30%", [0.5125, 0.5057, 0.5044, 0.4761])]
TAB15 = [("512", "D < C (compression)", 0.786, 0.982), ("862", "D = C", 1.084, 1.297)]
# Figures 1, 6, 7, 8: green box = mean normalised Euclidean distance between adjacent steps (raw / standard
# at 100 % training / LatentTSF at 100 % training); brown box = forecasting MAE. Colour-bar max = highest
# tick of the "time step" colour bar of each t-SNE panel (a proxy for how many points are plotted).
LATENT_CHAOS = [
    ("Fig. 1", "Electricity", "iTransformer", "12.94", "94.03", "9.25", "0.375", "0.299", "4000 / 20000 / 4000", ""),
    ("Fig. 6", "Electricity", "TimeBase", "12.94", "80.70", "13.89", "0.322", "0.295", "4000 / 10000 / 4000",
     "panel (c) is titled 'iTransformer (LatentTSF)', but MAE 0.295 is TimeBase's (Tab. 7)"),
    ("Fig. 7", "ETTh1", "iTransformer", "10.98", "46.33", "5.41", "0.486", "0.459", "4000 / 1500 / 4000", ""),
    ("Fig. 8", "ETTh1", "TimeBase", "10.98", "88.91", "9.34", "0.423", "0.416", "4000 / 10000 / 4000", ""),
]


def check_typed(text):
    """Every typed-in value must appear in the PDF text (catches typos)."""
    flat = re.sub(r"\s+", " ", text)
    vals = [f"{v:.4f}" for _, r in TAB12 + TAB13 + TAB14_NOISE + TAB14_MISS for v in r]
    vals += [f"{a:.3f}" for *_, a, b in TAB15] + [f"{b:.3f}" for *_, a, b in TAB15]
    vals += [x for row in TAB11 for x in row[2:] if x != "–"]
    vals += [x for row in LATENT_CHAOS for x in row[3:8]]
    missing = sorted({v for v in vals if v not in flat})
    assert not missing, f"typed values not found in the PDF text: {missing}"


# ---------------------------------------------------------------- Fig. 3 (vector)
def fig3_values(tmp):
    """Exact MAE values of the 27 curves in Fig. 3, from the vector paths of page 7."""
    run("pdftocairo", "-svg", "-f", "7", "-l", "7", str(PDF), str(tmp / "p7.svg"))
    svg = (tmp / "p7.svg").read_text()
    colours = {"12.156677%, 46.665955%, 70.587158%": "iTransformer", "100%, 49.803162%, 5.490112%": "CMoS",
               "17.254639%, 62.744141%, 17.254639%": "DLinear"}
    series, hgrid = [], set()
    for p in re.findall(r"<path ([^>]*)/>", svg):
        m, d = re.search(r'stroke="rgb\(([^)]*)\)"', p), re.search(r' d="([^"]*)"', p)
        if not (m and d):
            continue
        pts = [tuple(map(float, xy)) for xy in re.findall(r"[ML] ([-\d.]+) ([-\d.]+)", d.group(1))]
        if 'stroke-width="2.2"' in p and m.group(1) in colours and pts[0][1] > 60:   # y <= 60: legend
            series.append((colours[m.group(1)], pts))
        elif m.group(1).startswith("69.018555%") and len(pts) == 2 and abs(pts[0][1] - pts[1][1]) < 1e-6:
            hgrid.add(round(pts[0][1], 3))
    # 7 horizontal gridlines, bottom to top: Electricity 0.3/0.4/0.5, ETTm1 0.35/0.40, ETTh1 0.40/0.45
    g = sorted(hgrid)
    assert len(g) == 7, g
    ymap = {"Electricity": ((g[0], 0.3), (g[2], 0.5)), "ETTm1": ((g[3], 0.35), (g[4], 0.40)),
            "ETTh1": ((g[5], 0.40), (g[6], 0.45))}
    sweeps = {"Perceptual": [0, 1, 5, 10], "Pred": [0, 5, 10], "Align": [0, 5, 10, 15]}
    out = {}
    for name, pts in series:
        y0 = pts[0][1]
        row = "ETTh1" if y0 > (g[4] + g[5]) / 2 else ("ETTm1" if y0 > (g[2] + g[3]) / 2 else "Electricity")
        (ya, va), (yb, vb) = ymap[row]
        x0 = pts[0][0]
        sweep = "Perceptual" if x0 < 300 else ("Pred" if x0 < 900 else "Align")
        assert len(pts) == len(sweeps[sweep]), (name, row, sweep, pts)
        out[(row, sweep, name)] = [va + (y - ya) * (vb - va) / (yb - ya) for _, y in pts]
    assert len(out) == 27, len(out)
    return out, sweeps


# ---------------------------------------------------------------- Fig. 4 (raster)
FIG4_PRINTED = {  # numbers printed on the heatmaps: (row, backbone, pred, align) -> MAE; '*' = marked best
    ("ETTh1", "iTransformer", 5, 15): "0.457*", ("ETTh1", "iTransformer", 10, 15): "0.459",
    ("ETTh1", "CMoS", 10, 5): "0.420*", ("ETTh1", "CMoS", 10, 15): "0.421",
    ("ETTh1", "DLinear", 5, 15): "0.427*", ("ETTh1", "DLinear", 10, 15): "0.428",
    ("ETTm1", "iTransformer", 5, 15): "0.393*", ("ETTm1", "iTransformer", 10, 15): "0.396",
    ("ETTm1", "CMoS", 5, 10): "0.375*", ("ETTm1", "CMoS", 10, 15): "0.376",
    ("ETTm1", "DLinear", 5, 15): "0.374*", ("ETTm1", "DLinear", 10, 15): "0.375",
    ("Electricity", "iTransformer", 5, 10): "0.299*", ("Electricity", "iTransformer", 10, 15): "0.300",
    ("Electricity", "CMoS", 0, 15): "0.281*", ("Electricity", "CMoS", 10, 15): "0.284",
    ("Electricity", "DLinear", 5, 10): "0.284*", ("Electricity", "DLinear", 10, 15): "0.284",
}


def fig4_values(tmp):
    """MAE per heatmap cell, read from the colours. Returns (values, max |read - printed|, colour-bar ranges)."""
    run("pdfimages", "-f", "7", "-l", "7", "-png", str(PDF), str(tmp / "img"))
    path = max(tmp.glob("img-*.png"), key=lambda p: p.stat().st_size)          # the 10184 x 5304 heatmap
    im = np.asarray(Image.open(path).convert("RGB")).astype(float)
    black = im.max(axis=2) < 70
    # panel frames = long black lines
    def groups(idx):
        out = []
        for i in idx:
            if out and i - out[-1][1] <= 1:
                out[-1][1] = i
            else:
                out.append([i, i])
        return out
    vx = groups(np.where(black.sum(axis=0) > 0.2 * im.shape[0])[0])
    hy = groups(np.where(black.sum(axis=1) > 0.2 * im.shape[1])[0])
    vx = vx[-8:]                                                                  # 3 panels + colour bar (left: y-label text)
    xs = [(vx[k][1] + 1, vx[k + 1][0] - 1) for k in (0, 2, 4)]                    # 3 backbone panels
    cb = (vx[6][1] + 1, vx[7][0] - 1)                                             # colour bar
    ys = [(hy[k][1] + 1, hy[k + 1][0] - 1) for k in (0, 2, 4)]                    # 3 dataset rows
    ticks = [[0.44, 0.46], [0.38, 0.40], [0.3, 0.4, 0.5]]                         # tick labels on the 3 bars
    rows, cols = ["ETTh1", "ETTm1", "Electricity"], ["iTransformer", "CMoS", "DLinear"]
    pred, align = [0, 5, 10], [0, 5, 10, 15]
    vals, ranges = {}, {}
    for r, (y0, y1) in enumerate(ys):
        lut_y = np.arange(y0, y1 + 1)
        lut_c = im[y0:y1 + 1, cb[0] + 20:cb[1] - 20].mean(axis=1)
        tick = black[y0:y1 + 1, cb[1] + 9:cb[1] + 26].all(axis=1)
        ty = np.where(tick)[0] + y0
        tp = sorted((g.mean() for g in np.split(ty, np.where(np.diff(ty) > 3)[0] + 1)), reverse=True)
        assert len(tp) == len(ticks[r]), (r, tp)
        a, b = np.polyfit(tp, ticks[r], 1)
        ranges[rows[r]] = (a * y1 + b, a * y0 + b)
        for c, (x0, x1) in enumerate(xs):
            w, h = (x1 - x0) / 4, (y1 - y0) / 3
            for i, p in enumerate(pred):
                for j, al in enumerate(align):
                    xa, ya = int(x0 + (j + 0.12) * w), int(y0 + (i + 0.12) * h)
                    col = np.median(im[ya:ya + int(0.25 * h), xa:xa + int(0.25 * w)].reshape(-1, 3), axis=0)
                    if col.min() > 245:
                        vals[(rows[r], cols[c], p, al)] = None                     # white = not run
                        continue
                    k = np.argmin(((lut_c - col) ** 2).sum(axis=1))
                    vals[(rows[r], cols[c], p, al)] = a * lut_y[k] + b
    err = max(abs(vals[k] - float(v.rstrip("*"))) for k, v in FIG4_PRINTED.items())
    return vals, err, ranges


# ---------------------------------------------------------------- figure images
def save_figure_images(tmp):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for src, dst in [("fig1_paper.png", "fig1_latent_chaos_electricity_itransformer.png"),
                     ("fig2_paper.png", "fig2_pipeline.png"), ("fig3_paper.png", "fig3_loss_weight_sensitivity.png"),
                     ("fig5_paper.png", "fig5_electricity_timebase.png")]:
        shutil.copy(PRES / "figures" / "paper" / src, FIG_DIR / dst)
    # Fig. 6-8: crops of pages 13-14 at 200 dpi (pixel boxes measured from the caption positions)
    for page, y, name in [(13, 1322, "fig6_electricity_timebase"), (14, 369, "fig7_etth1_itransformer"),
                          (14, 1281, "fig8_etth1_timebase")]:
        run("pdftoppm", "-f", str(page), "-l", str(page), "-r", "200", "-x", "139", "-y", str(y), "-W", "1422",
            "-H", "520", "-png", "-singlefile", str(PDF), str(FIG_DIR / name))
    path = max(tmp.glob("img-*.png"), key=lambda p: p.stat().st_size)
    Image.open(path).resize((2546, 1326), Image.LANCZOS).save(FIG_DIR / "fig4_pred_align_heatmaps.png")


# ---------------------------------------------------------------- markdown helpers
def red(o, n):
    return 100 * (o - n) / o


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(lines)


def f3(x):
    return f"{x:.3f}"


def build():
    tmp = Path(tempfile.mkdtemp())
    text = pdf_text(tmp)
    t1, t7 = parse_tab1(text), parse_tab7(text)
    ae = {"Tab. 2": ("iTransformer", "Electricity", *parse_ae_grid(text, "Table 2. AE learning-rate grid", "5.4. AutoEncoder Analysis")),
          "Tab. 8": ("iTransformer", "ETTh1", *parse_ae_grid(text, "Table 8. AE learning-rate grid", "Table 9.")),
          "Tab. 9": ("DLinear", "Electricity", *parse_ae_grid(text, "Table 9. AE learning-rate grid", "H. Decoupling")),
          "Tab. 10": ("DLinear", "ETTh1", *parse_ae_grid(text, "Table 10. AE learning-rate grid", "Table 11."))}
    check_typed(text)
    f3vals, sweeps = fig3_values(tmp)
    f4vals, f4err, f4ranges = fig4_values(tmp)
    save_figure_images(tmp)

    # ---- consistency checks between tables
    t1_vs_t7 = [(d, b) for d in DATASETS_T7 for b in BACKBONES if t1[d][b] != t7[d]["Avg."][b]]
    sys.path.insert(0, str(PRES / "scripts"))
    try:
        from _paper_tables import TAB1_AVG_MSE                                  # numbers used for the slides
        slide_mismatch = [(d, b) for d in DATASETS_T7 for b in BACKBONES
                          if (round(TAB1_AVG_MSE[d][b][0], 3), round(TAB1_AVG_MSE[d][b][1], 3)) != (t1[d][b][0], t1[d][b][2])]
    except Exception as e:                                                       # pragma: no cover
        slide_mismatch = [f"could not import _paper_tables: {e}"]

    L = []
    w = L.append
    w("# LatentTSF paper: every reported number, in full\n")
    w("Source: Yang et al., *From Observations to States: Latent Time Series Forecasting*, ICML 2026, 24 pages, "
      "15 tables, 8 figures. Lower MSE / MAE is better everywhere.\n")
    w("Generated by `scripts/paper_extract/build_paper_results.py` from `Source/LatentTimeSeriesForecasting.pdf`; "
      "do not edit by hand. Re-run the script to rebuild this file and `notes/paper_figures/`.\n")
    w("* **Paper values** are copied exactly (Tab. 1, 2, 7-10 parsed from the PDF text; the short tables typed in and "
      "checked against the text).\n"
      "* **Derived values** (marked *derived*: % reductions, counts) are computed by the script.\n"
      "* **Read from figures**: Fig. 3 is exact (vector paths in the PDF); Fig. 4 is read from the heatmap colours, "
      f"accurate to ±{max(f4err, 0.001):.3f} (checked against the 18 numbers printed on the figure).\n"
      "* MSE reduction (%) = 100 · (Original − LatentTSF) / Original; positive = LatentTSF better.\n"
      "* ⚠ marks a number that disagrees with another place in the paper.\n")
    w("## Contents\n\n1. Setup (Tab. 4, 5, 6 and App. D)\n2. Main accuracy: averages (Tab. 1)\n"
      "3. Main accuracy: every horizon (Tab. 7)\n4. Loss-weight sensitivity (Fig. 3)\n5. L_Pred × L_Align heatmaps (Fig. 4)\n"
      "6. AutoEncoder learning-rate grids (Tab. 2, 8, 9, 10)\n7. Latent-space structure (Tab. 3 = Tab. 11)\n"
      "8. Decoupling ablation (Tab. 12)\n9. Encoder pre-training budget (Tab. 13)\n10. Robustness (Tab. 14)\n"
      "11. Latent dimension (Tab. 15)\n12. Latent-chaos figures (Fig. 1, 5, 6, 7, 8) and saved images\n"
      "13. Numbers stated only in the text\n14. Inconsistencies and checks\n")

    # ---- 1 setup
    w("## 1. Setup\n\n### Tab. 4: datasets\n")
    w(md_table(["Dataset", "Channels", "Prediction lengths", "Size (train, val, test) time points", "Frequency"],
               [(d, c, "{96, 192, 336, 720}", s, f) for d, c, s, f in TAB4]) + "\n")
    w("Weather is listed but no result for it appears anywhere in the paper.\n")
    w("### Tab. 5: common hyperparameters\n")
    w(md_table(["Parameter", "Value"], TAB5) + "\n")
    w("### Tab. 6: dataset-specific hyperparameters\n")
    w(md_table(["Dataset", "Enc In", "d_model", "d_ff", "Batch size", "Learning rate"], TAB6) + "\n")
    w("### App. D.4 (text)\n\n* One NVIDIA 4090 (24 GB) GPU; Adam optimiser.\n"
      "* \"Learning rate selected from {1e-2, 1e-3}\" ⚠ (Tab. 6 lists 3e-4 for all ETT datasets).\n"
      "* Batch size 32 for Electricity and Traffic, 256 for the others.\n"
      "* Default loss weights (Sec. 5.3): Pred weight α = 10, Align weight β = 15; perceptual loss off.\n"
      "* AutoEncoder analysis (Sec. 5.4): all loss weights set to 10 unless stated otherwise.\n")

    # ---- 2 Tab. 1
    w("## 2. Main accuracy, averaged over T ∈ {96, 192, 336, 720} (Tab. 1)\n")
    w("Original = backbone trained in observation space; w/ LatentTSF = same backbone with LatentTSF. "
      "Tab. 1 is identical to the Avg. rows of Tab. 7" + (" ✓." if not t1_vs_t7 else f" except {t1_vs_t7} ⚠.") + "\n")
    rows = []
    for d in DATASETS_T7:
        for b in BACKBONES:
            om, oa, lm, la = t1[d][b]
            rows.append((d, b, f3(om), f3(lm), f"{red(om, lm):+.1f}", f3(oa), f3(la), f"{red(oa, la):+.1f}"))
    w(md_table(["Dataset", "Backbone", "MSE Original", "MSE w/ LatentTSF", "MSE red. % (derived)",
                "MAE Original", "MAE w/ LatentTSF", "MAE red. % (derived)"], rows) + "\n")
    wins_mse = sum(t1[d][b][2] < t1[d][b][0] for d in DATASETS_T7 for b in BACKBONES)
    wins_mae = sum(t1[d][b][3] < t1[d][b][1] for d in DATASETS_T7 for b in BACKBONES)
    ratios = np.array([t1[d][b][2] / t1[d][b][0] for d in DATASETS_T7 for b in BACKBONES])
    w(f"*Derived:* LatentTSF has the lower MSE in {wins_mse}/36 and the lower MAE in {wins_mae}/36 settings "
      f"(only loss: DLinear on Traffic, MSE 0.525 → 0.552). Geometric mean of MSE(LatentTSF)/MSE(Original) = "
      f"{np.exp(np.log(ratios).mean()):.3f}; range {ratios.min():.2f}–{ratios.max():.2f}.\n")
    w("*Derived*, median MSE reduction (%) over the 6 backbones per dataset:\n")
    w(md_table(["Dataset"] + DATASETS_T7[:0] + ["median", "min", "max"],
               [(d, f"{np.median([red(t1[d][b][0], t1[d][b][2]) for b in BACKBONES]):.1f}",
                 f"{min(red(t1[d][b][0], t1[d][b][2]) for b in BACKBONES):.1f}",
                 f"{max(red(t1[d][b][0], t1[d][b][2]) for b in BACKBONES):.1f}") for d in DATASETS_T7]) + "\n")

    # ---- 3 Tab. 7
    w("## 3. Main accuracy at every horizon (Tab. 7)\n")
    w("One table per dataset. Columns: MSE and MAE at each horizon T, then the 4-horizon average (Avg., = Tab. 1).\n")
    for d in DATASETS_T7:
        w(f"### {d}\n")
        rows = []
        for b in BACKBONES:
            for k, lab in ((0, "Original"), (2, "w/ LatentTSF")):
                rows.append([b if k == 0 else "", lab] + [f3(t7[d][h][b][k]) for h in HORIZONS]
                            + [f3(t7[d][h][b][k + 1]) for h in HORIZONS])
            rows.append(["", "MSE red. % (derived)"] + [f"{red(t7[d][h][b][0], t7[d][h][b][2]):+.1f}" for h in HORIZONS]
                        + [""] * 5)
        w(md_table(["Backbone", "Training"] + [f"MSE T={h}" for h in HORIZONS] + [f"MAE T={h}" for h in HORIZONS], rows) + "\n")
    w("*Derived*, median MSE reduction (%) over the 6 backbones, per dataset and horizon:\n")
    w(md_table(["Dataset"] + [f"T={h}" for h in HORIZONS[:4]],
               [[d] + [f"{np.median([red(t7[d][h][b][0], t7[d][h][b][2]) for b in BACKBONES]):.1f}" for h in HORIZONS[:4]]
                for d in DATASETS_T7]) + "\n")
    nonmono = [(d, b, [t7[d][h][b][0] for h in HORIZONS[:4]]) for d in DATASETS_T7 for b in BACKBONES
               if any(np.diff([t7[d][h][b][0] for h in HORIZONS[:4]]) < 0)]
    nonmono_l = [(d, b) for d in DATASETS_T7 for b in BACKBONES if any(np.diff([t7[d][h][b][2] for h in HORIZONS[:4]]) < 0)]
    w(f"*Derived:* error should grow with the horizon, but the **Original** MSE drops at a longer horizon in "
      f"{len(nonmono)}/36 runs (LatentTSF: {len(nonmono_l)}/36). The Original runs:\n")
    w(md_table(["Dataset", "Backbone", "Original MSE at T = 96 / 192 / 336 / 720"],
               [(d, b, " / ".join(f3(v) for v in o)) for d, b, o in nonmono]) + "\n")

    # ---- 4 Fig. 3
    w("## 4. Loss-weight sensitivity (Fig. 3, values exact)\n")
    w("MAE when one loss weight is swept and the results are \"averaged over the remaining settings\" (paper's wording). "
      "Rows: dataset × backbone; columns: the swept weight. Image: `paper_figures/fig3_loss_weight_sensitivity.png`.\n")
    for sweep, ws in sweeps.items():
        w(f"### {sweep} weight\n")
        rows = [[row, name] + [f3(v) for v in f3vals[(row, sweep, name)]]
                for row in ["ETTh1", "ETTm1", "Electricity"] for name in ["iTransformer", "CMoS", "DLinear"]]
        w(md_table(["Dataset", "Backbone"] + [f"w = {x}" for x in ws], rows) + "\n")
    same = all(abs(f3vals[(r, "Perceptual", n)][1] - f3vals[(r, "Perceptual", n)][3]) < 1e-9
               for r in ["ETTh1", "ETTm1", "Electricity"] for n in ["iTransformer", "CMoS", "DLinear"])
    drops = [v[0] - v[1] for (r, sw, n), v in f3vals.items() if sw in ("Pred", "Align")]
    tails = [abs(v[k] - v[1]) for (r, sw, n), v in f3vals.items() if sw in ("Pred", "Align") for k in range(2, len(v))]
    big, small = max(drops), max(tails)
    w("Observations:\n")
    if same:
        w("* ⚠ Perceptual weight 1 and 10 give **exactly the same** MAE in all 9 curves (identical plot coordinates).\n")
    w("* ⚠ The Fig. 3 values are lower than the final results in Tab. 7 at the default weights (e.g. ETTh1 CMoS: "
      f"Align = 15 → {f3vals[('ETTh1', 'Align', 'CMoS')][3]:.3f} here vs. 0.426 in Tab. 7; Electricity iTransformer "
      f"{f3vals[('Electricity', 'Align', 'iTransformer')][3]:.3f} vs. 0.299), although averaging over other weights "
      "should make them worse, not better. The averaging protocol is not specified.\n"
      f"* Pred 0 → 5 and Align 0 → 5 give the large drops (up to {big:.3f}); beyond weight 5 the MAE changes by "
      f"at most {small:.3f}.\n")

    # ---- 5 Fig. 4
    w("## 5. L_Pred × L_Align MAE heatmaps (Fig. 4, read from colours)\n")
    w("Rows = Pred weight {0, 5, 10}, columns = Align weight {0, 5, 10, 15}; (0, 0) was not run (white). "
      "Bold = number printed on the figure (* = marked best in that panel); other cells read from the colour, "
      f"±{max(f4err, 0.001):.3f}. Colour-bar ranges: "
      + "; ".join(f"{k} {a:.3f}–{b:.3f}" for k, (a, b) in f4ranges.items())
      + ". Image: `paper_figures/fig4_pred_align_heatmaps.png`.\n")
    for row in ["ETTh1", "ETTm1", "Electricity"]:
        for name in ["iTransformer", "CMoS", "DLinear"]:
            w(f"### {row} / {name}\n")
            rows = []
            for p in [0, 5, 10]:
                cells = []
                for al in [0, 5, 10, 15]:
                    v = f4vals[(row, name, p, al)]
                    printed = FIG4_PRINTED.get((row, name, p, al))
                    cells.append("–" if v is None else (f"**{printed}**" if printed else f"{v:.3f}"))
                rows.append([f"Pred {p}"] + cells)
            w(md_table(["", "Align 0", "Align 5", "Align 10", "Align 15"], rows) + "\n")
    w("Observations (from the values above):\n"
      "* The default cell (Pred 10, Align 15) equals Tab. 7's LatentTSF Avg. MAE for 7 of 9 panels; "
      "⚠ ETTh1 CMoS prints 0.421 vs. 0.426 in Tab. 7, Electricity iTransformer 0.300 vs. 0.299.\n"
      "* Pred 0 (alignment only): Align 5, 10 and 15 give the same MAE within 0.002 in every panel.\n"
      "* ⚠ The text says \"the best regions typically require both terms\", but the best cell for CMoS on Electricity "
      "is Pred 0 / Align 15 (alignment only, 0.281), and for iTransformer on ETTm1 alignment only (≈0.394) beats "
      "the default (0.396).\n"
      "* Alignment only fails badly for DLinear (ETTh1 ≈0.478, ETTm1 ≈0.406, Electricity ≈0.555 vs. ≈0.284 default).\n")

    # ---- 6 AE grids
    w("## 6. AutoEncoder learning-rate grids (Tab. 2, 8, 9, 10)\n")
    w("Avg. MSE / MAE over T ∈ {96, 192, 336, 720}, with the observation-space loss L_Perc switched on and all loss "
      "weights 10. Rows: AE-decoder learning rate; columns: encoder learning rate. Top block: pre-trained AE loaded and "
      "fine-tuned (Enc/Dec load ✓); bottom block: no pre-training, two randomly initialised 2-layer MLPs (✗). "
      "Reference = default LatentTSF (frozen pre-trained AE, no L_Perc), printed in the table as (MSE / MAE).\n")
    summary = []
    for tab, (bb, ds, ref, grids) in ae.items():
        w(f"### {tab}: {bb} on {ds} (reference {ref[0]:.3f} / {ref[1]:.3f})\n")
        for name, lab in (("pretrained", "Pre-trained AE, fine-tuned (✓ ✓)"), ("untrained", "No pre-training (✗ ✗)")):
            g = grids[name]
            w(f"**{lab}**, cells = MSE / MAE\n")
            w(md_table(["Dec LR \\ Enc LR"] + LRS, [[dec] + [f"{g[dec][e][0]:.3f} / {g[dec][e][1]:.3f}" for e in LRS]
                                                    for dec in LRS]) + "\n")
            best = min((g[dec][e][0], dec, e) for dec in LRS for e in LRS)
            summary.append((tab, bb, ds, lab.split(",")[0].split(" (")[0], f"{ref[0]:.3f}", f"{best[0]:.3f}",
                            f"Dec {best[1]} / Enc {best[2]}", f"{100 * (best[0] - ref[0]) / ref[0]:+.0f}"))
    w("*Derived*, best cell of each 5 × 5 grid vs. the reference. Dec 0 / Enc 0 means the AE weights are not "
      "updated at all (pre-trained AE kept frozen, or random MLPs kept at their initialisation); only L_Perc is "
      "added to the default losses.\n")
    w(md_table(["Table", "Backbone", "Dataset", "Variant", "Reference MSE", "Best grid MSE", "at", "% worse than reference"],
               summary) + "\n")

    # ---- 7 Tab. 3 / 11
    w("## 7. Latent-space structure (Tab. 3, repeated as Tab. 11)\n")
    w("CKA between observations and LatentTSF latents (lower = less like an identity copy); effective rank of the "
      "covariance spectrum; TTC = cosine similarity of consecutive states. Only observations vs. LatentTSF latents "
      "are measured; no standard-backbone embeddings.\n")
    w(md_table(["Dataset", "Space", "CKA ↓", "Eff. rank ↑", "TTC ↑"], TAB11) + "\n")
    w("Text (Sec. 5.6): effective rank 7.89 → 34.90 on Electricity (4.4×); TTC \"∼7 %\" better on both datasets.\n")

    # ---- 8 Tab. 12
    w("## 8. Decoupling ablation (Tab. 12)\n")
    w("DLinear backbone, MSE averaged over the 4 horizons.\n")
    base = TAB12[3][1]
    w(md_table(["Configuration"] + TAB12_COLS, [[c] + [f"{v:.4f}" for v in vs] for c, vs in TAB12]) + "\n")
    w("*Derived*, MSE reduction vs. (d) in %:\n")
    w(md_table(["Configuration"] + TAB12_COLS, [[c] + [f"{red(b0, v):+.1f}" for b0, v in zip(base, vs)] for c, vs in TAB12[:3]]) + "\n")
    w("Caption claims: (b) vs. (d) on Electricity 0.1830 vs. 0.2006 = 8.8 % lower; (c) on ETTh2 0.5063 vs. 0.5004 "
      "(worse than the baseline); ranking (a) > (b) > (c) ≈ (d) \"on every dataset\" ⚠ (ETTm1: (c) 0.3548 beats (b) 0.3562).\n")

    # ---- 9 Tab. 13
    w("## 9. Encoder pre-training budget (Tab. 13)\n")
    w("DLinear backbone, MSE averaged over the 4 horizons.\n")
    w(md_table(["Encoder pre-training", "ETTh1 MSE", "ETTh2 MSE", "Electricity MSE"],
               [[c] + [f"{v:.4f}" for v in vs] for c, vs in TAB13]) + "\n")
    w("Caption: maximum variation 1.4 % (ETTh1), 2.1 % (ETTh2), 8.2 % (Electricity); \"every configuration "
      "outperforms the observation-space baseline\" ⚠ (Electricity 60 %: 0.2071 > 0.2006).\n")

    # ---- 10 Tab. 14
    w("## 10. Robustness to corrupted inputs (Tab. 14)\n")
    w("ETTh1, MSE averaged over the 4 horizons.\n")
    for lab, tab in (("Additive Gaussian noise σ", TAB14_NOISE), ("Missing rate", TAB14_MISS)):
        w(f"**{lab}**\n")
        w(md_table([lab, "DLinear Original", "DLinear w/ LatentTSF", "red. % (derived)", "PatchTST Original",
                    "PatchTST w/ LatentTSF", "red. % (derived)"],
                   [[c, f"{v[0]:.4f}", f"{v[1]:.4f}", f"{red(v[0], v[1]):.1f}", f"{v[2]:.4f}", f"{v[3]:.4f}",
                     f"{red(v[2], v[3]):.1f}"] for c, v in tab]) + "\n")
    w("Text (App. J): \"most pronounced under heavy corruption (e.g. PatchTST under 30 % missing: 0.5044 → 0.4761)\".\n")

    # ---- 11 Tab. 15
    w("## 11. Latent dimension on Traffic (Tab. 15)\n")
    w("PatchTST backbone, MSE averaged over the 4 horizons; C = 862 channels. D > 862 ran out of GPU memory.\n")
    w(md_table(["Latent dim. D", "Relation to C", "LatentTSF MSE", "Baseline MSE"],
               [(d, r, f3(a), f3(b)) for d, r, a, b in TAB15]) + "\n")
    w("⚠ Two different baselines for the same setting (0.982 and 1.297); Tab. 7 has 0.982 / 0.719 (LatentTSF), "
      "not 0.786.\n")

    # ---- 12 latent-chaos figures
    w("## 12. Latent-chaos figures (Fig. 1, 5, 6, 7, 8) and saved images\n")
    w("Green box = mean normalised Euclidean distance between adjacent time steps (lower = smoother). Shown for "
      "raw data, the standard backbone after 100 % training and the LatentTSF backbone after 100 % training. "
      "Brown box = forecasting MAE. The 0 % / 50 % training snapshots and the spectra (bottom rows) carry no numbers, "
      "so the figures are saved as images.\n")
    w(md_table(["Figure", "Dataset", "Backbone", "Distance raw", "Distance standard", "Distance LatentTSF",
                "MAE standard", "MAE LatentTSF", "t-SNE colour-bar max (raw / std / LatentTSF)", "Note"],
               LATENT_CHAOS) + "\n")
    w("* The MAE values match the Avg. MAE of Tab. 7 for each backbone/dataset pair.\n"
      "* ⚠ Fig. 6: LatentTSF distance (13.89) is above the raw data (12.94), the only such case.\n"
      "* The t-SNE colour bars (time index) end at different values for the standard backbone (1,500 to 20,000) "
      "than for raw data and LatentTSF (4,000), so different numbers of points are embedded.\n"
      "* Fig. 5 (TimeBase on Electricity): t-SNE and spectra only, no numbers.\n"
      "* Fig. 2: method diagram, no numbers.\n")
    w("Saved images (`notes/paper_figures/`):\n")
    for p in sorted(FIG_DIR.glob("*.png")):
        w(f"* `{p.name}`")
    w("")

    # ---- 13 text-only numbers
    w("## 13. Numbers stated only in the text\n")
    w("* Intro: adjacent-step distance 94.03 (iTransformer latents) vs. 12.94 (raw observations), Electricity.\n"
      "* Sec. 5.2: improvements \"on most datasets in both MSE and MAE\".\n"
      "* Sec. 5.2, horizon: advantage \"generally grows with the forecasting horizon, especially at T = 720\".\n"
      "* Sec. 5.3: Pred weight 0 → 5 gives a \"substantial\" drop, 5 → 10 marginal; Align 0 → 5 sharp drop, plateau beyond 5–10.\n"
      "* Sec. 5.5 / Tab. 12: latent prediction alone (b vs. d) = 8.8 % lower MSE on Electricity.\n"
      "* Sec. 5.6: CKA 0.015 on ETTh1; effective rank 7.89 → 34.90 (4.4×) on Electricity; TTC 0.913 → 0.983 (ETTh1), "
      "0.894 → 0.967 (Electricity), \"∼7 %\".\n"
      "* App. I: max variation over encoder budgets 1.4 % / 2.1 % / 8.2 %; 10 % epochs slightly best on ETT.\n"
      "* App. J: PatchTST, 30 % missing: 0.5044 → 0.4761.\n"
      "* App. K: D > 862 exceeded GPU memory.\n")

    # ---- 14 inconsistencies
    w("## 14. Inconsistencies and checks\n")
    rows = [("DLinear + LatentTSF, ETTh1", "Tab. 7: 0.411", "Tab. 12 (a): 0.4197; Tab. 13: 0.4157–0.4216; Tab. 14: 0.4197"),
            ("DLinear + LatentTSF, ETTh2", "Tab. 7: 0.363", "Tab. 12 (a): 0.4225; Tab. 13: 0.3926–0.4009"),
            ("DLinear + LatentTSF, ETTm1", "Tab. 7: 0.349", "Tab. 12 (a): 0.3543"),
            ("DLinear + LatentTSF, ETTm2", "Tab. 7: 0.251", "Tab. 12 (a): 0.2582"),
            ("DLinear + LatentTSF, Electricity", "Tab. 7: 0.182", "Tab. 12 (a): 0.1820 ✓; Tab. 13: 0.1914–0.2071"),
            ("PatchTST + LatentTSF, ETTh1 clean", "Tab. 7: 0.409", "Tab. 14: 0.4174"),
            ("PatchTST baseline, Traffic", "Tab. 7: 0.982", "Tab. 15 (D = C row): 1.297"),
            ("PatchTST + LatentTSF, Traffic", "Tab. 7: 0.719", "Tab. 15 (D = 512): 0.786"),
            ("CMoS + LatentTSF, ETTh1 MAE", "Tab. 7: 0.426", "Fig. 4 default cell: 0.421"),
            ("iTransformer + LatentTSF, Electricity MAE", "Tab. 7: 0.299", "Fig. 4 default cell: 0.300"),
            ("Fig. 3 perceptual sweep", "weight 1", "weight 10: identical values in all 9 curves"),
            ("Fig. 3 vs. Tab. 7", "Fig. 3 averages", "lower than Tab. 7's final results"),
            ("Encoder-budget claim", "caption: all beat the baseline", "Electricity 60 %: 0.2071 > 0.2006"),
            ("Decoupling ranking", "caption: (a) > (b) > (c) on all 5", "ETTm1: (c) 0.3548 < (b) 0.3562"),
            ("Pred × Align claim", "\"best regions require both terms\"", "CMoS/Electricity best = Align only"),
            ("Learning rate", "App. D.4: {1e-2, 1e-3}", "Tab. 6: 3e-4 (ETT), 1e-3"),
            ("Weather", "Tab. 4 lists it", "no results anywhere"),
            ("Fig. 6 label", "panel (c) \"iTransformer\"", "numbers are TimeBase's")]
    w(md_table(["What", "Value A", "Value B"], rows) + "\n")
    w(f"Automatic checks: Tab. 1 = Tab. 7 Avg. rows: {'✓' if not t1_vs_t7 else t1_vs_t7}. "
      f"Numbers used on the slides (`scripts/_paper_tables.py`, Tab. 1) match Tab. 1: "
      f"{'✓' if not slide_mismatch else slide_mismatch}. Fig. 4 colour reading vs. printed numbers: "
      f"max error {f4err:.4f}.\n")

    OUT_MD.write_text("\n".join(L))
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"wrote {OUT_MD} and {FIG_DIR}/ (Fig. 4 max read error {f4err:.4f})")


if __name__ == "__main__":
    build()
