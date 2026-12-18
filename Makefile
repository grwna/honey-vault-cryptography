REPORT_SRC  := report/main.tex
REPORT_SECS := $(wildcard report/sections/*.tex)
REPORT_BIBS := $(wildcard report/bib/*.bib)
OUT_DIR     := out

.PHONY: report clean

report: main.pdf

main.pdf: $(REPORT_SRC) $(REPORT_SECS) $(REPORT_BIBS) report/IEEEtran.cls report/IEEEtran.bst
	TEXINPUTS=$(CURDIR)/report:$$TEXINPUTS \
	BIBINPUTS=$(CURDIR)/report/bib:$$BIBINPUTS \
	BSTINPUTS=$(CURDIR)/report:$$BSTINPUTS \
	latexmk -pdf -interaction=nonstopmode -halt-on-error \
		-outdir=$(OUT_DIR) $(REPORT_SRC)
	cp $(OUT_DIR)/main.pdf main.pdf

clean:
	latexmk -C -outdir=$(OUT_DIR) $(REPORT_SRC) 2>/dev/null || true
	rm -rf $(OUT_DIR)
	rm -f main.pdf
