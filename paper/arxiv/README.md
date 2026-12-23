# Carbon 0 — arXiv LaTeX Source

Formal arXiv preprint source for **Carbon 0: A Backpropagation-Free Language Model That Learns New Facts in Sleep** (Vihaan Agrawal, UnikAI Lab, December 2026).

## Files
- `main.tex` — Complete LaTeX manuscript (styled to match the BIB-3 arXiv paper).
- `refs.bib` — Complete BibTeX bibliography with verified authors, titles, venues, and DOIs.

## Compiling Locally or on Overleaf / arXiv
To compile locally with TeX Live or MiKTeX:
```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

To upload to arXiv: zip `main.tex` and `refs.bib` (or upload `main.tex` + the generated `main.bbl`) directly to arXiv's submission portal.
