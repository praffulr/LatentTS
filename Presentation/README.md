# Slides: "From Observations to States: Latent Time Series Forecasting"

Seminar on Foundation Models for Structured Data, Uni Freiburg, 17.12.2026.
Presenters: Prafful Ravuri, Ali Jafari; supervisor: Omar Swelam.

## Build (Linux, macOS, Overleaf)

```bash
cd Presentation
make            # -> build/main.pdf, copied to LatentTSF_slides.pdf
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

Expected result: **65 pages**, main talk numbered `1/36` … `36/36`, backup slides
`A1` … `A19`, no LaTeX errors (`grep -n '^!' build/main.log` prints nothing).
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

Only needed if you change `scripts/make_figures.py`. The committed PDFs in
`figures/generated/` are what the slides use; `make figures` overwrites them.

```bash
conda activate latentts_env                      # numpy, scipy, matplotlib, pandas
bash ../Experiments/tools/setup.sh ETTh1         # only for the two motivation_*_real charts
make figures && make
```

All charts except `motivation_*_real.pdf` and `vae_addon.pdf` use numbers typed in from the paper's
tables. `vae_addon.pdf` reads our own add-on results from
`../Experiments/addon_vae_exp2/results/*_stage2_mse_mae.csv` (committed).
Plot colours are fixed samples of the viridis colour map, defined at the top of the script
(viridis 0.3 blue = LatentTSF / latent space, 0.8 green = observation space, then 0.55 teal,
0.0 purple); heatmaps use viridis itself (reversed, yellow = best, as in the paper's Fig. 4).
The two `motivation_*_real.pdf` charts read `Experiments/data/ETT-small/ETTh1.csv`
(gitignored, downloaded by `setup.sh`). The `figures/paper/fig*_*.png` files are fixed
crops of the paper's figures; no script makes them. `figures/paper/fig2_paper_corrected.png` is
Fig. 2 with the swapped encoder/decoder labels corrected (used on the slides);
`fig2_paper.png` is the figure as published.

## Who prepared which slide

`\workedby{PR}` inside a frame adds an asterisk (`*`) after that slide's title (on all
overlays of the frame). Prafful's slides (opening question, hook, outline, motivation, claims) and backup
`A2` are marked this way. To mark your own slides, add `\workedby{AJ}` (or any initials) as the first line of the
frame; the initials are not printed, they only document who did the slide. The asterisks are
currently **hidden** (`\UFRownermarksfalse` near the top of `main.tex`); set
`\UFRownermarkstrue` to show them again.

## Structure

```
main.tex                      title, metadata, section order
beamerthemeUniFreiburg.sty    layout copied from the "Time series - Jaris" deck
sections/01_motivation.tex    opening questions (dark slide), hook (Fig. 1 t-SNE), outline
                              pathway, why latent chaos, three claims
sections/02_method.tex        Fig. 2 pipeline, Stage 1 (AutoEncoder), Stage 2 (losses)
sections/03_theory.tex        theoretical analysis: information bottleneck -> L_Pred, L_Align
sections/04_results.tex       "Results": paper results, re-plotted from the tables
sections/05_review.tex        strengths, 4 conceptual concerns (Concern 1 over two slides)
sections/06_addon.tex         add-on 1: VAE instead of the AE (results); add-on 2: VRNN
                              (dashed placeholder); the earlier A/B/C plan is commented out
sections/0*_backup.tex        earlier method / evaluation sections, not part of the build
sections/07_takeaways.tex     four takeaways, then the "Questions?" slide
sections/appendix.tex         backup overview, spectra (Fig. 1), method/experiment/review
                              details, references (after "Questions?")
references.bib                every cited work
scripts/make_figures.py       all generated charts; numbers transcribed from the paper,
                              motivation_*_real from ETTh1
figures/brand/                UniFR wordmark and seal (from the template deck)
figures/paper/                crops of paper Fig. 1-5, each slide carries a source line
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
* **Consistent colour meaning** across slides and plots:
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
| 01 Motivation (incl. opening questions, hook, outline) | 7 | 4 |
| 02 Method | 3 | 3 |
| 03 Theoretical analysis | 6 | 4 |
| 04 Results | 9 | 8 |
| 05 Critical review (strengths + 4 concerns) | 6 | 6 |
| 06 Add-on | 4 | 4 |
| Takeaways | 1 | 1 |

That gives 36 numbered slides for 30 minutes; trim results or review if a rehearsal runs long.

## Before the talk: to-do

- [ ] Replace the `\pending{...}` box on the VRNN slide (`sections/06_addon.tex`) with real
      results once the VRNN runs exist; update takeaway 4.
- [ ] The Evaluation Setup slide (datasets, backbones) is only in `03_evaluation_backup.tex`;
      bring it back into `04_results.tex` if it is needed.
- [ ] Ask the buddy group (Group 1) for feedback on the slides.
