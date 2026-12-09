# Slides: "From Observations to States: Latent Time Series Forecasting"

Seminar on Foundation Models for Structured Data, Uni Freiburg, 17.12.2026.
Presenters: Prafful Ravuri, Ali Jafari; supervisor: Omar Swelam.

## Build (Linux, macOS, Overleaf)

```bash
cd Presentation
make            # -> build/main.pdf, copied to LatentTSF_slides.pdf
make nobackup   # -> build/main_nobackup.pdf: same slides, no backup slides (main_nobackup.tex)
make figures    # regenerate figures/generated/*.pdf (needs `conda activate latentts_env`)
make watch      # rebuild on save
```

Requirements: `pdflatex`, `bibtex`, `latexmk`, and the packages beamer, pgf/TikZ,
xcolor, colortbl, booktabs, natbib, helvet (+ the `helvetic` fonts). All are in
TeX Live and on Overleaf.
* Debian/Ubuntu: `sudo apt install texlive-latex-extra texlive-fonts-recommended latexmk`
* macOS (BasicTeX / TeX Live basic): `tlmgr --usermode install helvetic` if the
  Helvetica fonts are missing.
* Overleaf: upload this folder, set the main file to `main.tex`, compiler pdfLaTeX.

## Reproduce these exact slides

Everything the PDF needs is committed: the LaTeX sources, the theme, `references.bib`,
and all figures, **including the already-generated charts** in `figures/generated/`
and the paper crops in `figures/paper/`. Building does not need Python, data or a GPU.

```bash
git clone <repo-url> LatentTS && cd LatentTS
git checkout <branch-or-commit>      # the commit the slides were shared at
cd Presentation
make                                 # pdflatex + bibtex via latexmk
open LatentTSF_slides.pdf            # Linux: xdg-open LatentTSF_slides.pdf
```

Expected result: **77 pages**, main talk numbered `1/41` … `41/41`, backup slides
`A1` … `A23`, no LaTeX errors (`grep -n '^!' build/main.log` prints nothing). The trimmed
version (`make nobackup`) has **54 pages**: the same main talk, ending at "Questions?".
Built and checked with TeX Live 2026 (pdfTeX 1.40.29, latexmk 4.88). Older TeX Live
versions should give the same slides; the only version-specific code is the natbib/hyperref
work-around in `main.tex`, which is harmless on older releases. The PDF is never byte-identical
across machines (it embeds a timestamp and a random ID), but the page content is the same.

If the build fails or looks different:
* run `make clean && make` (stale `.aux`/`.nav` files from an older version cause wrong
  numbering or missing references);
* check that `latexmk` picks up `latexmkrc` (it does when run inside `Presentation/`);
* Overleaf: upload the whole `Presentation/` folder, including `latexmkrc` and `figures/`.

### Regenerating the charts (optional)

Only needed if you change a figure script. The committed PDFs in
`figures/generated/` are what the slides use; `make figures` overwrites them.

```bash
conda activate latentts_env                      # numpy, scipy, matplotlib, pandas
make figures && make                            # all charts
python scripts/results_7_robustness.py && make   # one chart: scripts/<name>.py -> figures/generated/<name>.pdf
```

One script per chart, named after the chart it writes and numbered in slide order:
`motivation_<n>_*`, `results_<n>_*`, `addon_<n>_*` (on slides), `review_<n>_*` (not on a slide yet).
Each script's docstring names its slide, the paper table / figure the numbers come from, and what
is plotted. Shared code: `_style.py` (colours, fonts, `save()`), `_paper_tables.py` (Tab. 1 and 7,
used by several charts), `_sensitivity.py` (Fig. 3 / 4 layout), `_etth1.py` (ETTh1 loader).
Numbers are typed in from the paper, except: `motivation_*` compute from `data/ETTh1.csv` (copy of
the ETTh1 file, see `data/README.md`; fixed seeds) and `addon_1_vae_mse.py` reads our own results in
`../Experiments/addon_vae_exp2/results/*_stage2_mse_mae.csv`.
Plot colours are fixed samples of the viridis colour map (viridis 0.3 blue = LatentTSF / latent
space, 0.8 green = observation space, then 0.55 teal, 0.0 purple); heatmaps use viridis itself
(reversed, yellow = best, as in the paper's Fig. 4).
The `figures/paper/fig*_*.png` files are fixed
crops of the paper's figures; the ETTh1 t-SNE panels (`fig7_tsne_*_scale.png`) and the Fig. 1 spectra (`fig1_spec_*_hr.png`) have scripts,
`scripts/paper_extract/crop_tsne_panels.py` (`make tsne-panels`) and `scripts/paper_extract/crop_spectrum_panels.py`
(`make spectrum-panels`), both need the paper PDF in `../Source/`. `figures/paper/fig2_paper_corrected.png` is
Fig. 2 with the swapped encoder/decoder labels corrected (used on the slides);
`fig2_paper.png` is the figure as published. `fig2_stage2.png` (Stage 2 panel only, on the two "How it connects" slides) is cut from
the corrected copy by `scripts/paper_extract/crop_fig2_stage2.py`.

## Who prepared which slide

`\workedby{PR}` inside a frame adds an asterisk (`*`) after that slide's title (on all
overlays of the frame). No slide is marked at the moment. To mark your own slides, add `\workedby{AJ}` (or any initials) as the first line of the
frame; the initials are not printed, they only document who did the slide. The asterisks are
currently **hidden** (`\UFRownermarksfalse` near the top of `main.tex`); set
`\UFRownermarkstrue` to show them again.

## Structure

```
main.tex                      title, metadata, section order
beamerthemeUniFreiburg.sty    layout copied from the "Time series - Jaris" deck
sections/01_motivation.tex    "Motivation" (opening included): latent prediction in images / video / time series,
                              questions 1-2 -> system view (ETTh1, 3 of 7 channels) -> question 3 -> optimisation view,
                              t-SNE plots, Latent Chaos defined, t-SNE of Fig. 1 (Electricity), spectra, three claims
sections/02_method.tex        Fig. 2 pipeline, Stage 1 (AutoEncoder), Stage 2 (losses)
sections/03_theory.tex        theoretical analysis: information bottleneck -> L_Pred, L_Align
sections/04_results.tex       "Results": evaluation setup, then paper results re-plotted from the tables
sections/05_review.tex        strengths; Concern 1 t-SNE evidence of Latent Chaos, Concern 2 limited combinations (backbone coverage)
sections/06_addon.tex         add-on 1: VAE instead of the AE (results); add-on 2: VRNN
                              (dashed placeholder); the earlier A/B/C plan is commented out
sections/0*_backup.tex        earlier method / evaluation sections, not part of the build
sections/07_takeaways.tex     four takeaways, then the "Questions?" slide
sections/appendix.tex         backup overview, spectra (Fig. 1), method/experiment/review
                              details, references (after "Questions?")
references.bib                every cited work
scripts/<name>.py             one chart each -> figures/generated/<name>.pdf (make_all.py runs all)
scripts/_*.py                 shared style, paper tables and data loader of the chart scripts
data/ETTh1.csv                input of scripts/motivation_*.py (licence: data/README.md)
figures/brand/                UniFR wordmark and seal (from the template deck)
figures/paper/                crops of paper Fig. 1-5 and the Fig. 7 t-SNE panels
figures/web/                  images from the web (source URL as a comment next to the slide)
figures/*.drawio               editable sources of hand-drawn diagrams
scripts/paper_extract/        build_paper_results.py: every number in the paper -> notes/
notes/paper_results_full.md   generated: all tables in full, Fig. 3/4 values, checks
notes/paper_figures/          generated: images of paper Fig. 1-8
notes/paper_results_summary.md  hand-written per-table summary
```

`make paper-notes` rebuilds `notes/paper_results_full.md` and `notes/paper_figures/` from
`../Source/LatentTimeSeriesForecasting.pdf` (needs poppler: `pdftotext`, `pdftocairo`,
`pdfimages`, `pdftoppm`; on Linux `apt install poppler-utils`). Tables 1, 2, 7-10 are parsed from
the PDF text, Fig. 3 values come from its vector paths (exact), Fig. 4 values from the heatmap
colours (checked against the numbers printed on the figure).

## Design rules used (from "How to give a good presentation", Omar C.)

* **Structure:** high level → details → high level. Hook first (Fig. 1); no
  outline as the first slide; takeaways + "Questions?" at the end; no
  thank-you slide; references live in the backup, not as the last talk slide.
* **One heading per slide:** the title states the slide's message; the
  section divider slides show where we are (no section line above titles).
* **Pictures over text:** results are charts re-plotted from the paper's tables.
* **Consistent colour meaning** across slides and plots (results slides: green only ever means
  observation space, blue only ever means latent space / LatentTSF; every legend sits in one row above the plot):
  every plot uses viridis: blue = LatentTSF / the paper's method; green =
  observation-space baseline; teal / purple = third and fourth series (e.g. published
  reference); heatmaps = viridis colour map. In slide text, `\pro{}` is the same blue and
  `\base{}` is a green swatch + black text (green text is unreadable when projected).
* **Readable when projected:** sans-serif (Helvetica), black or brand-coloured text only,
  **no grey text, no gridlines**; results plots are generated at their slide size with 9 pt text.
* **Few words per figure:** one plot plus at most one or two big numbers; no caption
  paragraphs or cards that re-explain the plot.
* **No pointers into the paper's structure** (no "Sec. 5.4", "App. G", "Remark 3.1"): say what
  the thing is instead. Table numbers are fine as data sources.
* **Credit:** every borrowed figure or number has a source line with a citation.

## Timing plan (30 min graded part)

| Section | Slides | Minutes |
|---|---|---|
| 01 Motivation (other modalities, questions 1-2, system view, question 3, optimisation view, question 4, t-SNE, Latent Chaos, t-SNE Electricity, spectra, claims) | 12 | 6 |
| 02 Method | 3 | 3 |
| 03 Theoretical analysis (IB picture + three-point slide hidden) | 6 | 4 |
| 04 Results (incl. 2 setup slides and the observation-space loss; table version of latent structure hidden; latent dimension in the backup) | 9 | 8 |
| 05 Critical review (strengths + Concern 1 Latent Chaos + Concern 2 coverage; dataset-coverage slide hidden) | 3 | 6 |
| 06 Add-on: Other Backbones (models image, 3 backbones, results, t-SNE per backbone ×3, iTransformer paper vs. ours) | 7 | 4 |
| Takeaways | 1 | 1 |

That gives 41 numbered slides for 30 minutes; trim results or review if a rehearsal runs long.

## Before the talk: to-do

- [ ] Replace the `\pending{...}` box on the VRNN slide (`sections/06_addon.tex`) with real
      results once the VRNN runs exist; update takeaway 4.
- [ ] Ask the buddy group (Group 1) for feedback on the slides.
