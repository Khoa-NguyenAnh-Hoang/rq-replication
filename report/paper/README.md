# rq-replication course paper (Springer LNCS)

LaTeX source for the DS310 report. Compiled status: **[UNVERIFIED]** — no local
LaTeX toolchain; compile on Overleaf (upload this directory as the project root,
compiler pdfLaTeX, then BibTeX, then pdfLaTeX twice) and fix any errors before
submitting.

## Structure

```
report/paper/
├── main.tex               % entry point
├── llncs.cls, splncs04.bst  % copied from Example_course_paper/
├── sections/              % 00_abstract … 08_conclusion + references.bib
├── tables/                % static hand-written tables + 7 GENERATED tables
└── figures/               % copied from outputs/figures (see figures/README.md)
```

## Generated tables

`tables/tab_auroc.tex`, `tab_alignment.tex`, `tab_robustness.tex`,
`tab_errors.tex` (RQ) and `tab_sraq.tex`, `tab_sraq_robustness.tex`,
`tab_transfer.tex` (SRAQ and cross-dataset transfer) are written by
`scripts/make_report_assets.py` from the
metrics records in `outputs/metrics/`. Regenerate them (from the repo root):

```bash
uv run python scripts/make_report_assets.py
```

They are overwritten on every run — edit the generator, not the tables. The
hand-written tables (`tab_positioning`, `tab_design`, `tab_metrics`,
`tab_deviations`) contain no measured numbers and are edited by hand.

## Numbers

Every measured number in `sections/` traces either to `report/assets/numbers.json`
(generated), to the metadata inside the artifacts, or, for the SRAQ duplicate
statistics in the threats section, to the dataset properties recorded in
`docs/EXPERIMENT_PROTOCOL.md` §1. Bibliography entries are
transcribed from the original paper's own reference list (pp. 164–165 of the
ACL 2026 PDF); check author spellings against that list when finalizing. The
two dataset papers carry their ACL Anthology entries (the SRAQ entry was
corrected against aclanthology.org on 2026-12-21).
