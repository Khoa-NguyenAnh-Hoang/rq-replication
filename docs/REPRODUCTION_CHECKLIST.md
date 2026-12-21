# REPRODUCTION CHECKLIST — Phase 10 (M10) pass

One pass on a fresh machine/runtime proving the repo reproduces end-to-end from the
committed code alone. Check items off; fix gaps before freezing the submission.
Expected numbers come from docs/EXPERIMENT_PROTOCOL.md §6 (recorded real runs,
2026-11-04 … 2026-12-21). Anything Colab-dependent is marked `[UNVERIFIED]` until
that step is executed on a live runtime.

## A. Fresh local environment (CPU)

- [ ] Fresh clone into an empty directory: `git clone https://github.com/Khoa-NguyenAnh-Hoang/rq-replication.git && cd rq-replication`
- [ ] `uv sync` — no resolution step, installs from the committed `uv.lock` (warns if the lock is out of date)
- [ ] `uv run pytest` — **95 passed** (CPU-only, no data/raw needed except one integration test that skips gracefully)
- [ ] `uv run rq-probe validate --file data/raw/RQ.csv` (after downloading the CSV per README) — sha256 `316ccc067eea564b96ea90ef23a09cc769efb922bddce1255c6d968ae7a75236`, splits 3,200/797/1,000, rhetorical 2,332
- [ ] `uv run python scripts/prepare_sraq.py` (downloads SRAQ at the pinned commit; needs network) — `data/raw/sraq/SRAQ_paragraph.csv`, sha256 `f17b40d4f283ecae00e43dceb23e88ddae8dacb96e6465613eb7f707f7824642`, splits 384/103/484, rhetorical 609
- [ ] `uv run rq-probe validate --file data/raw/sraq/SRAQ_paragraph.csv --text-column paragraph`

## B. GPU pipeline on a fresh Colab T4 `[UNVERIFIED until run]`

- [ ] Open `notebooks/colab_phase3_extraction.ipynb`, T4 runtime
- [ ] Cell 1: `DATASET` defaults to `RQ`. For a Tier-1 last-token reproduction set **`POOLING = "last_token"`** (the committed default is the Tier-2 `mean_token` run); for the Tier-2 artifact leave it
- [ ] Cells 1–4: GPU check → locked env → CSV checksum gate → smoke test prints the PIN block
- [ ] Cell 6 (full extraction, skip the pilot): ≈ 5–7 min compute at batch 16 fp16, 0/4,997 truncated
- [ ] Cell 7: artifact 4,997×37×2560 fp32, ids contract, all finite; cell 8 → Drive → download
- [ ] Same session or a second run with the other `POOLING` value for both artifacts
- [ ] SRAQ: set **`DATASET = "SRAQ"`** in cell 1 (cell 3 then downloads and checks SRAQ instead of RQ); both `POOLING` values → `SRAQ_paragraph_Qwen3-4B_{last_token,mean_token}.pt`, 971×37×2560, 0/971 truncated, all finite (the mean-token run needs the fp32 pooling fix of 2026-12-20, which is in `main`)

## C. CPU downstream on the fresh artifacts

- [ ] `uv run rq-probe pca --embedding outputs/embeddings/RQ_…_{last_token,mean_token}.pt` (both `--fit-split` values for last_token) — PCA is bit-identical on rerun (`svd_solver="full"`); 64th-component evr max ≪ 1% (recorded: 0.23–0.27%)
- [ ] `uv run rq-probe train` (+ `--fit-split train`): with the same seed (42) the probe artifacts are reproducible — test AUROC tables must match the recorded values within float noise (mid-layer means ≈ 0.825 last-token fit-all; mean-token ≈ 0.582–0.632)
- [ ] `uv run rq-probe evaluate` (+ `--fit-split train`, + `--pca …_mean_token_…`): **M6 gate** — trained probes ≈ 0.8–0.9 mid-layers, diffMean lower; negative control `--negative-control` ≈ 0.556 mean
- [ ] `uv run rq-probe analyze` (+ `--pca …_mean_token_…`): **M7a gate** — cosine logistic+hinge ≈ 0.92–0.98 ≫ diffMean pairs; top-20% Jaccard < bottom-20%; map-back |ΔAUROC| = 0
- [ ] `uv run rq-probe robustness`: length ruled out (word-count AUROC ≈ 0.58 ≪ 0.87; tercile AUROC flat); seed std caveat as recorded
- [ ] SRAQ, with `-c configs/sraq.yaml` and the SRAQ artifacts in place (exact commands: HANDOFF §3.2): `pca`, `train`, `evaluate --negative-control`, `analyze`, `robustness --seed-stability`; then the mean-token `pca --embedding …_mean_token.pt`, `train --pca`, `evaluate --pca`, `analyze --pca`. Expected: last-token mid-layer means ≈ 0.788 / 0.780 / 0.779; diffMean–trained cosine ≈ 0.50; word-count-only AUROC 0.676 (the length proxy is strong on SRAQ — expected, not a failure)
- [ ] `uv run rq-probe transfer -c configs/experiment.yaml --target-config configs/sraq.yaml`, then the reverse direction: mid-layer transfer AUROC ≈ 0.763 / 0.767 / 0.795 (RQ → SRAQ) and ≈ 0.714 / 0.697 / 0.748 (SRAQ → RQ); direction cosine ≈ 0.14 / 0.13 / 0.37
- [ ] `uv run python scripts/make_report_assets.py` — `report/assets/` regenerates incl. `numbers.json`; the generated tables `tab_sraq`, `tab_sraq_robustness` and `tab_transfer` appear beside the four RQ tables

## D. Freeze & submit

- [ ] `uv lock --check` (or `uv sync --locked`) — lock is in sync with `pyproject.toml`
- [ ] Docs updated with the pass results (README phase table row 10; PROTOCOL §6 one line)
- [ ] `git status` clean; artifacts remain in gitignored `outputs/`; no large files committed
- [ ] Course task §13 acceptance criteria 1–12 each demonstrably true `[UNVERIFIED — map to the task sheet]`
- [ ] Tag the submission commit (e.g. `git tag submission && git push --tags`)

## Known-good reference numbers (from the recorded runs)

| Quantity | Recorded value | Where it comes from |
|---|---|---|
| last-token mid-layer (13–25) mean AUROC | logistic/hinge 0.825, diffMean 0.771 | evaluate JSONL |
| logistic peak | 0.867 [0.844, 0.890] @ L28 | evaluate JSONL |
| shuffled-label control | 0.292/0.556/0.693 (min/mean/max) | evaluate --negative-control |
| cosine logistic+hinge | 0.922 (last) / 0.976 (mean) | analyze JSONL |
| fit-split max delta | ≤ 0.015 | evaluate both fits |
| mean-vs-last mid-layer Δ | −0.18 … −0.24 | pooling comparison |
| word-count-only AUROC | 0.576 (terciles 0.855/0.888/0.844) | robustness |
| seed std (across 42/1/2) | mean 0.033, max 0.133 (caveat) | robustness --seed-stability |
| SRAQ last-token mid-layer mean AUROC | logistic/hinge/diffMean 0.788 / 0.780 / 0.779 | evaluate, configs/sraq.yaml |
| SRAQ cosine diffMean–trained | 0.503 / 0.513 (all-layer mean) | analyze, configs/sraq.yaml |
| SRAQ word-count-only AUROC | 0.676 (strong length proxy; expected) | robustness, configs/sraq.yaml |
| transfer mid-layer AUROC | RQ → SRAQ 0.763 / 0.767 / 0.795; SRAQ → RQ 0.714 / 0.697 / 0.748 | transfer JSONL |
