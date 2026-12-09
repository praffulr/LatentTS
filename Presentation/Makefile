# Build the slides. Works with any TeX Live (Linux/macOS) that has latexmk.
#   make            -> build/main.pdf and a copy at LatentTSF_slides.pdf
#   make nobackup   -> build/main_nobackup.pdf: the same slides without the backup slides
#   make figures    -> regenerate figures/generated/*.pdf (needs latentts_env); one chart:
#                      python scripts/<name>.py -> figures/generated/<name>.pdf
#   make paper-notes -> notes/paper_results_full.md + notes/paper_figures/ from the paper PDF (needs poppler)
#   make tsne-panels -> figures/paper/fig7_tsne_*_scale.png from the paper PDF (needs poppler)
#   make spectrum-panels -> figures/paper/fig1_spec_*_hr.png from the paper PDF (needs poppler)
#   make watch      -> rebuild on every save
#   make clean      -> remove build artefacts
PYTHON ?= python

.PHONY: all pdf nobackup figures paper-notes tsne-panels spectrum-panels watch clean

all: pdf

pdf:
	latexmk main.tex
	cp build/main.pdf LatentTSF_slides.pdf

nobackup:
	latexmk main_nobackup.tex

figures:
	$(PYTHON) scripts/make_all.py

paper-notes:
	$(PYTHON) scripts/paper_extract/build_paper_results.py

tsne-panels:
	$(PYTHON) scripts/paper_extract/crop_tsne_panels.py

spectrum-panels:
	$(PYTHON) scripts/paper_extract/crop_spectrum_panels.py

watch:
	latexmk -pvc -view=none main.tex

clean:
	latexmk -C main.tex
	latexmk -C main_nobackup.tex
	rm -rf build
