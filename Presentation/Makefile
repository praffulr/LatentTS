# Build the slides. Works with any TeX Live (Linux/macOS) that has latexmk.
#   make            -> build/main.pdf and a copy at LatentTSF_slides.pdf
#   make figures    -> regenerate figures/generated/*.pdf (needs latentts_env)
#   make watch      -> rebuild on every save
#   make clean      -> remove build artefacts
PYTHON ?= python

.PHONY: all pdf figures watch clean

all: pdf

pdf:
	latexmk main.tex
	cp build/main.pdf LatentTSF_slides.pdf

figures:
	$(PYTHON) scripts/make_figures.py

watch:
	latexmk -pvc -view=none main.tex

clean:
	latexmk -C main.tex
	rm -rf build
