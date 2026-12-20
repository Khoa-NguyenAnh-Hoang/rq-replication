# rq-replication

Partial replication of **"Rhetorical Questions in LLM Representations: A Linear Probing Study"**
(Yao, Anand, Zhuang, Jiang — [ACL 2026](https://aclanthology.org/2026.acl-long.5/),
[official code](https://github.com/ruyi101/rq-representation-probing)) at reduced model scale
(Qwen3-4B on a free Colab T4), for DS310 (NLP).

The study probes whether rhetorical-question intent is linearly decodable from LLM hidden
states, and — the key point — that probes with similar AUROC can find *different* directions
(decodability ≠ representational alignment).

## Status

Phases 0–9 are done. In progress: the SRAQ extension (Tier 3) — its preparation step is done,
the extraction, analysis and transfer are pending. Phase 10 (reproduction pass per
[docs/REPRODUCTION_CHECKLIST.md](docs/REPRODUCTION_CHECKLIST.md)) remains and runs last.

| Phase | Scope | Status |
|---|---|---|
| 0 | Repo scaffolding, locked env, Colab smoke test | **done** (revision pinned via the smoke test) |
| 1–2 | Data layer + metrics (CPU) | **done** |
| 3 | Config + extraction pipeline (batched, resumable) | **done incl. real-data T4 run** |
| 4 | Per-layer PCA, both fit variants (`all`/`train`) | **done incl. real-data run** (App. A gate: evr ≤ 0.24% ≪ 1%) |
| 5 | Probes: diffmean + logistic/hinge × 37 layers (vendored trainer, lr sensitivity recorded) | **done incl. real-data run** (dev AUROC ≈ 0.89 mid-layer; test eval = Phase 6) |
| 6 | Layer-wise TEST evaluation → Tier 1 (AUROC + Hanley–McNeil CIs, Fig-1-style plot) | **done incl. real-data run** (M6 gate passed: trained probes ≈ 0.83 mid-layers, diffMean 0.77, shuffled-label control ≈ chance) |
| 7a | Alignment: cosine / Spearman / Jaccard between probes + map-back sanity (Tier 2, RQ3) | **done incl. real-data run** (cos logistic+hinge 0.92 ≫ diffMean pairs ≈ 0.52; top-Jaccard < bottom everywhere) |
| 7b | Mean-token pooling: T4 extraction → PCA/probes/eval + mean-vs-last (Tier 2) | **done incl. real-data run** (M7b gate passed: mean ≤ last everywhere — mid-layer Δ −0.18…−0.24; dissociation replicates) |
| 8 | Robustness & error analysis (length proxy, error buckets, 3-seed stability) | **done incl. real-data run** (length ruled out: bucketed AUROC flat 0.84–0.89; seed-robust mid-layer band; single-layer seed noise flagged) |
| 9 | Writing: report + slides from metrics JSONLs | **done 2026-11-28** — paper in `report/paper/` (LNCS LaTeX; compiled PDF [UNVERIFIED] until the Overleaf build), Vietnamese slide guide in `report/slides_guide.md` |
| 10 | Reproduction pass (fresh clone → Colab walkthrough → freeze) | pending — [docs/REPRODUCTION_CHECKLIST.md](docs/REPRODUCTION_CHECKLIST.md) |
| 11 | SRAQ (Tier 3): second dataset + cross-dataset transfer (RQ ↔ SRAQ) | **in progress** — steps A–D done 2026-12-19/21: `scripts/prepare_sraq.py`, `configs/sraq.yaml`, notebook `DATASET` option, both T4 artifacts verified, in-dataset pipeline on both, `rq-probe transfer` in both directions (paper's SRAQ and transfer patterns present at 4B; length a stronger proxy than on RQ); report and slide update pending |

Planning documents: [docs/HANDOFF.md](docs/HANDOFF.md) (status and remaining work; start here with [AGENTS.md](AGENTS.md)) ·
[docs/MASTER_PLAN.md](docs/MASTER_PLAN.md) ·
[EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md) ·
[REPOSITORY_DESIGN.md](docs/REPOSITORY_DESIGN.md) ·
[IMPLEMENTATION_ROADMAP.md](docs/IMPLEMENTATION_ROADMAP.md) ·
[RISK_REGISTER.md](docs/RISK_REGISTER.md) ·
[REPRODUCTION_DECISIONS.md](docs/REPRODUCTION_DECISIONS.md) ·
[COLAB_RUNBOOK.md](docs/COLAB_RUNBOOK.md) ·
[REPRODUCTION_CHECKLIST.md](docs/REPRODUCTION_CHECKLIST.md)

Colab: open [notebooks/colab_phase3_extraction.ipynb](notebooks/colab_phase3_extraction.ipynb)
on a T4 runtime — it runs the whole Phase 3 (clone → locked env → verified data → smoke
test → pilot → full extraction → artifact check → optional Drive save).
`DATASET` in cell 1 selects the dataset: RQ (default) or SRAQ.

## Setup

```bash
uv sync
uv run pytest          # once tests exist (Phase 1+)
```

## Colab smoke test (Phase 0)

In a GPU-enabled Colab notebook:

```python
!git clone <this-repo-url> && %cd rq-replication
!pip install uv && uv sync
!uv run python scripts/colab_smoke_test.py
```

The script prints the exact versions + HF revision to pin (task M0 acceptance).

## Data and licensing notes

- `data/raw/RQ.csv` ships with the upstream repository (no LICENSE file there) and is
  **not redistributed here** — download it from the upstream repo into `data/raw/`.
  Splits: 3,200 train / 797 dev / 1,000 test; 2,332 rhetorical of 4,997.
- SRAQ (Tier 3) is CC-BY-4.0 ([Abby-OGV/sraq](https://github.com/Abby-OGV/sraq)). `uv run python scripts/prepare_sraq.py`
  downloads it at a pinned commit, checks sha256 and writes `data/raw/sraq/SRAQ_paragraph.csv` (gitignored, deterministic).
  Splits: 384 train / 103 dev / 484 test; 609 rhetorical of 971. Run the pipeline on it with `-c configs/sraq.yaml`.
- Model: `Qwen/Qwen3-4B` (Apache-2.0). Fallback: `Qwen/Qwen3-8B` (8-bit).
- Our code: MIT. Vendored upstream code retains attribution headers.
- The paper PDF is ACL-copyrighted and gitignored.

This is a course-scale **partial replication**, not a full reproduction — claims are
scoped in [docs/REPRODUCTION_DECISIONS.md](docs/REPRODUCTION_DECISIONS.md) §D8.
