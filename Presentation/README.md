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

Expected result: **57 pages**, main talk numbered `1/28` … `28/28`, backup slides
`A1` … `A20`, no LaTeX errors (`grep -n '^!' build/main.log` prints nothing).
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

All charts except `motivation_*_real.pdf` use numbers typed in from the paper's tables.
The two `motivation_*_real.pdf` charts read `Experiments/data/ETT-small/ETTh1.csv`
(gitignored, downloaded by `setup.sh`). The `figures/paper/fig*_*.png` files are fixed
crops of the paper's figures; no script makes them.

## Who prepared which slide

`\workedby{PR}` inside a frame adds an asterisk (`*`) after that slide's title (on all
overlays of the frame). Prafful's slides are marked this way: main talk `1`–`11` and backup
`A2`. To mark your own slides, add `\workedby{AJ}` (or any initials) as the first line of the
frame; the initials are not printed, they only document who did the slide. To hide every
asterisk, e.g. for the graded talk, set `\UFRownermarksfalse` near the top of `main.tex`.

## Structure

```
main.tex                      title, metadata, section order
beamerthemeUniFreiburg.sty    layout copied from the "Time series - Jaris" deck
sections/01_motivation.tex    hook (Fig. 1 t-SNE), outline, why latent chaos, claims C1-C3
sections/02_method.tex        the three losses (Rec, Pred, Align)
sections/03_evaluation.tex    datasets, backbones, protocol
sections/04_results.tex       paper results, re-plotted from the tables
sections/05_review.tex        strengths, 4 concerns, verdict (review guidelines)
sections/06_addon.tex         add-on parts A/B/C (results = dashed placeholders)
sections/07_takeaways.tex     four takeaways, then the "Questions?" slide
sections/appendix.tex         backup overview, spectra (Fig. 1), method/experiment/review
                              details, references (after "Questions?")
references.bib                every cited work
scripts/make_figures.py       all generated charts; numbers transcribed from the paper,
                              motivation_*_real from ETTh1
figures/brand/                UniFR wordmark and seal (from the template deck)
figures/paper/                crops of paper Fig. 1-5, each slide carries a source line
figures/*.drawio               editable sources of hand-drawn diagrams
```

## Design rules used (from "How to give a good presentation", Omar C.)

* **Structure:** high level → details → high level. Hook first (Fig. 1); no
  outline as the first slide; takeaways + "Questions?" at the end; no
  thank-you slide; references live in the backup, not as the last talk slide.
* **Meaningful titles:** the kicker (`03 · Evaluation`) shows where we are;
  the title states the slide's message.
* **Pictures over text:** results are charts re-plotted from the paper's tables.
* **Consistent colour meaning** across slides and plots:
  blue = LatentTSF / the paper's method; orange = observation-space baseline;
  crimson = issues we raise; grey = neutral or published reference. Blue/orange
  is colour-blind safe.
* **Readable:** sans-serif (Helvetica), body ≥ 7.5 pt on a 16 × 9 cm page,
  labelled axes and legends on every plot.
* **Credit:** every borrowed figure or number has a source line with a citation.

## Timing plan (30 min graded part)

| Section | Slides | Minutes |
|---|---|---|
| 01 Motivation (incl. hook + outline) | 7 | 4 |
| 02 Method | 3 | 6 |
| 03 Evaluation | 1 | 2 |
| 04 Results | 5 | 6 |
| 05 Critical review | 7 | 7 |
| 06 Add-on | 4 | 4 |
| Takeaways | 1 | 1 |

That gives 28 numbered slides for 30 minutes; trim results or review if a rehearsal runs long.

## Before the talk: to-do

- [ ] Replace the `\pending{...}` boxes in `sections/06_addon.tex` with real
      results (`Experiments/results/results.csv`); update takeaway 4.
- [ ] Re-check the published baseline numbers on slide "Concern 1" against
      the original tables (iTransformer Tab. 2, PatchTST Tab. 3, DLinear Tab. 2).
- [ ] Ask the buddy group (Group 1) for feedback on the slides.
