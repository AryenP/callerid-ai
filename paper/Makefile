# Preprint build. Every number comes from ../results/results.csv through callerid.report.paper.
#   make            regenerate generated/ (and run the static check), then the PDF if latexmk is installed
#   make generated  numbers and tables only
#   make pdf        PDF only (latexmk -pdf; needs TeX Live with booktabs, mathptmx and IEEEtran)
PY ?= python

.PHONY: all generated pdf clean

all: generated pdf

generated:
	cd .. && PYTHONPATH=. $(PY) -m callerid.report.paper --check

pdf:
	@if command -v latexmk >/dev/null 2>&1; then \
		latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex; \
	else \
		echo "latexmk not found: generated/ is current; build with 'latexmk -pdf main.tex' or upload paper/ to Overleaf"; \
	fi

clean:
	rm -f main.aux main.bbl main.blg main.fdb_latexmk main.fls main.log main.out main.pdf
