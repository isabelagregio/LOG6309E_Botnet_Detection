# Final report

Read [final_report.pdf](final_report.pdf) or edit the [LaTeX source](main.tex).
The uncertainty definition starts in [Method](sections/method.tex). The comparisons across all three budgets and the answers to RQ1 and RQ2 are in [Results](sections/results.tex). The implications and limitations are in [Discussion](sections/discussion.tex).

For Overleaf, upload \`main.tex\`, \`references.bib\`, \`sections/\`, and \`figures/\`. Set \`main.tex\` as the main document and use pdfLaTeX.

To build locally with pdfLaTeX, BibTeX, and IEEEtran, run this from \`report/\`.

\`\`\`sh
mkdir -p build
pdflatex -halt-on-error -output-directory=build main.tex
(cd build && BIBINPUTS=..: bibtex main)
pdflatex -halt-on-error -output-directory=build main.tex
pdflatex -halt-on-error -output-directory=build main.tex
\`\`\`

To regenerate the vector figures, use an environment with the repository's Python dependencies and run \`python report/generate_figures.py\` from the repository root. The figures use the committed scores and evaluation artifacts. They require no API calls.
