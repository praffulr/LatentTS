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

## Structure

```
main.tex                      title, metadata, section order
beamerthemeUniFreiburg.sty    layout copied from the "Time series - Jaris" deck
sections/01_motivation.tex    hook (Fig. 1), why it matters, claims C1-C3 + roadmap
sections/02_method.tex        two stages, AE, loss, information-theoretic view
sections/03_evaluation.tex    datasets, backbones, protocol
sections/04_results.tex       paper results, re-plotted from the tables
sections/05_review.tex        strengths, 4 concerns, verdict (review guidelines)
sections/06_addon.tex         add-on parts A/B/C (results = dashed placeholders)
sections/07_takeaways.tex     four takeaways, then the "Questions?" slide
sections/appendix.tex         backup slides + references (after "Questions?")
references.bib                every cited work
scripts/make_figures.py       all generated charts; numbers transcribed from the paper
figures/brand/                UniFR wordmark and seal (from the template deck)
figures/paper/                crops of paper Fig. 1-5, each slide carries a source line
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
| 01 Motivation | 3 | 4 |
| 02 Method | 4 | 6 |
| 03 Evaluation | 1 | 2 |
| 04 Results | 5 | 6 |
| 05 Critical review | 7 | 7 |
| 06 Add-on | 4 | 4 |
| Takeaways | 1 | 1 |

That gives 25 slides for 30 minutes; trim results or review if a rehearsal runs long.

## Before the talk: to-do

- [ ] Replace the `\pending{...}` boxes in `sections/06_addon.tex` with real
      results (`Experiments/results/results.csv`); update takeaway 4.
- [ ] Re-check the published baseline numbers on slide "Concern 1" against
      the original tables (iTransformer Tab. 2, PatchTST Tab. 3, DLinear Tab. 2).
- [ ] Ask the buddy group (Group 1) for feedback on the slides.
