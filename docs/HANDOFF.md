# HANDOFF: status, remaining work, and what the code does not show

Last updated 2026-11-26. Verified on `main` at `9f2bd18`, with local and origin in sync and a suite of 77 passed tests.

This file replaces the session memory of the previous agent's tool (ZCode). It holds only what the repository does not already say. If it disagrees with the code or with `docs/EXPERIMENT_PROTOCOL.md` §6, those win: fix this file.

Only §1 (Status) and §2 (Remaining work) change between phases. Update them in the same commit as the phase they describe.

## Kickoff prompt for a new agent

> Read `AGENTS.md`, then `docs/HANDOFF.md`, then the documents it lists. Do not re-audit the paper or the upstream repository. Tell me the current status and the next task, then wait for me to name a phase.

## 1. Status at a glance

- Phases 0–8 are complete, each with a run on real data. Every acceptance gate passed: the paper's App. A variance check (Phase 4), M6 (Tier 1), and M7a and M7b (Tier 2). Phase 8 left the conclusions unchanged and recorded one caveat.
- Phase 9 (writing) is scaffolded. The prose is not written.
- Phase 10 (reproduction pass) has a checklist that has not been executed.
- Recorded numbers live in `docs/EXPERIMENT_PROTOCOL.md` §6 and in the reference table at the end of `docs/REPRODUCTION_CHECKLIST.md`. They are not copied here.
- Phase N means milestone M N of `docs/IMPLEMENTATION_ROADMAP.md`. Phase 8 is M8.

| Phase | State | Where it is recorded |
|---|---|---|
| 0–2 | done | `git log`, README phase table |
| 3–4 | done: T4 extraction, PCA in both fits | PROTOCOL §3–4 |
| 5 | done: probes for all 37 layers | PROTOCOL §5, decisions D4 and D9 #4 |
| 6 | done: Tier 1, M6 gate passed | PROTOCOL §6 |
| 7a | done: alignment, M7a gate passed | PROTOCOL §6 |
| 7b | done: mean pooling, M7b gate passed | PROTOCOL §6 |
| 8 | done: one caveat recorded | PROTOCOL §6 |
| 9 | skeleton and asset generator only | `report/report.md` |
| 10 | checklist only | `docs/REPRODUCTION_CHECKLIST.md` |

The Phase 8 caveat must stay in the report: a single layer's AUROC varies with the training seed by more than the Hanley–McNeil interval accounts for, while band-level claims hold for every seed. See the robustness entry in PROTOCOL §6. Treat single-layer values, and the dips in Fig. 1, as seed noise.

## 2. Remaining work, in order

### 2.1 Phase 9: writing

- Fill the `_[TBD]_` prose in `report/report.md`. Cite numbers from `report/assets/numbers.json`, so that each one traces to an artifact.
- Regenerate the assets with `uv run python scripts/make_report_assets.py`. `report/assets/` is gitignored.
- Keep section 7 of the report (interpretation limits) as written, and follow the framing rules in `docs/REPRODUCTION_DECISIONS.md` D8.
- Mean pooling loses a lot of signal here, with AUROC near chance in the middle layers. Write that the direction agrees with the paper. Do not claim that the size of the effect matches the paper, whose pooling numbers come from larger models.
- The slides (ROADMAP M9: "report + slides") do not exist yet, and nothing is scaffolded for them.
- **Decision waiting for the owner:** should the headline figure stay the single-seed curve (seed 42, with the caveat), or become a seed average? An average curve for logistic and hinge can be drawn from `outputs/metrics/seedstability_RQ_question_with_context_Qwen3-4B_last_token_pca64_fit-all.jsonl` without retraining. diffMean has no seed.

### 2.2 Phase 10: reproduction pass (not droppable)

- Work through `docs/REPRODUCTION_CHECKLIST.md`. Sections A, C and D run on the local CPU. Section B needs one Colab T4 session, which the owner runs. Its items are still `[UNVERIFIED]`.
- The pass only proves something from a fresh clone. The current clone has `outputs/`, `data/raw/RQ.csv` and the paper PDF, which a fresh clone lacks.
- Record the peak VRAM. No measured value exists anywhere in the repo: PROTOCOL §3 and D9 #7 still say "not captured". The extractor prints the value at the end of a run.
- Map the course task's acceptance criteria (§13 of the task sheet). The task sheet is not in the repo. Ask the owner for it.
- Finish with `uv sync --locked`, the README and PROTOCOL updates, and a tag on the submission commit.

### 2.3 Small open items

Each takes a few lines. None of them blocks Phase 9.

1. **`auroc_pooling-comparison.md` has no generator.** `outputs/metrics/auroc_pooling-comparison.md` came from a throwaway script, so it exists only on the owner's machine. `scripts/make_report_assets.py` copies it when it is present, and nothing creates it. Fix: build the table inside `make_report_assets.py` from the two `auroc_*.jsonl` files. The script already computes the same differences for `numbers.json`.
2. **Dead pointer in `report/report.md` §5.** It cites `assets/errors_…_L28.csv`. The asset script reads that CSV but does not copy it. The file is `outputs/metrics/errors_RQ_question_with_context_Qwen3-4B_last_token_pca64_fit-all_L28.csv`.
3. **Stale test count.** `docs/REPRODUCTION_CHECKLIST.md` (section A) and `report/report.md` §8 say 76 tests. The suite has 77.
4. **README leftovers.** The phase table has no row for Phase 10. The Setup section still says "once tests exist (Phase 1+)". The "Colab smoke test" section shows a placeholder flow with `<this-repo-url>` that `notebooks/colab_phase3_extraction.ipynb` replaced.
5. **Vendoring provenance.** The header of `src/rq_probe/probes/trainable.py` names the upstream files but not the commit. They were vendored from `ruyi101/rq-representation-probing` at commit `27addf450563325cda446931469ca0daa758c703` on 2026-11-05.
6. **Audit finding 3: unsafe artifact loading.** `run_extraction` in `src/rq_probe/extraction.py` and `run_pca` in `src/rq_probe/pca_step.py` call `torch.load` with `weights_only=False`, which runs any code stored in the file. Fix: pass `weights_only=True`, and store `str(torch.__version__)` instead of `torch.__version__` in both metadata dicts, because `weights_only=True` rejects the `TorchVersion` object. The PCA artifacts already on disk contain that object. `src/rq_probe/probes/trainable.py` allowlists `TorchVersion` when it is imported, which is what lets `evaluate`, `analyze` and `robustness` load them. Keep that allowlist while those artifacts exist.
7. **Audit finding 4: dotted file names.** `pca_artifact_paths` in `src/rq_probe/pca_step.py` builds its output name with `base.with_suffix(".pt")`. For a source name with another dot, such as `x.v2.pt`, this drops the `_pca64_fit-all` tag, and two fits overwrite each other. Current names have no extra dot, so nothing breaks today. Fix: `base.parent / (base.name + ".pt")`, as the basis path on the next line already does.
8. **Audit finding 5: clone directory.** `scripts/colab_bootstrap.py` runs `git clone {REPO_URL}` and then `os.chdir("rq-replication")`. It fails unless the repository has exactly that name. Fix: clone into an explicit directory, as the notebook does.
9. **`.zcode/` is untracked.** It holds a plan file written by ZCode. It is not part of the project. Keep it out of commits.

### 2.4 Documented skips

These were decided, not forgotten. Do not add them unless the owner asks.

- Mean pooling has probes for the fit-all PCA only. There are no fit-train probes, negative control or robustness run for mean pooling. The fit comparison on last-token pooling showed differences of 0.015 or less.
- The negative control shuffles training labels only. A control that also shuffles validation labels was not run. PROTOCOL §6 explains the small offset above 0.5.
- Tier 3 (the SRAQ transfer dataset) and the paper's causal-steering, Grassmann, ModernBERT and pooling-grid appendices are out of scope (`docs/REPRODUCTION_DECISIONS.md` D2 and D7).

## 3. What the code does not tell you

### 3.1 Files that exist only on the owner's machine

All of these are gitignored. A fresh clone has none of them.

| Path | What it is | How to get it back |
|---|---|---|
| `outputs/embeddings/RQ_question_with_context_Qwen3-4B_last_token.pt` (1.89 GB) | Tier 1 GPU output, 2026-11-04 | Colab T4 notebook with `POOLING = "last_token"` |
| `outputs/embeddings/RQ_question_with_context_Qwen3-4B_mean_token.pt` (1.89 GB) | Tier 2 GPU output, 2026-11-08 | Colab T4 notebook with `POOLING = "mean_token"` |
| `outputs/pca/`, `outputs/probes/`, `outputs/metrics/`, `outputs/figures/` | everything downstream of the embeddings | §3.2, about 40 minutes of CPU |
| `data/raw/RQ.csv` | the dataset (upstream licence) | download from the upstream repository; the URL is in the notebook's cell 3, the sha256 in PROTOCOL §1 |
| `2026.acl-long.5.pdf` | the paper (ACL copyright) | aclanthology.org |
| `report/assets/` | tables and figures for the report | `uv run python scripts/make_report_assets.py` |

The two embedding files are the only outputs that need a GPU. Treat them as irreplaceable: never delete or overwrite them. Whether a copy exists outside this machine is `[UNVERIFIED]`.

### 3.2 The exact sequence that produced the current results

Run from the repository root. Commands without `--pca` or `--fit-split` use the configured default: last-token pooling, PCA fitted on all rows.

```bash
S=RQ_question_with_context_Qwen3-4B
E=outputs/embeddings
uv run rq-probe validate
# GPU, in the Colab notebook: produces $E/${S}_last_token.pt and $E/${S}_mean_token.pt
uv run rq-probe pca --embedding $E/${S}_last_token.pt --fit-split all
uv run rq-probe pca --embedding $E/${S}_last_token.pt --fit-split train
uv run rq-probe pca --embedding $E/${S}_mean_token.pt --fit-split all
uv run rq-probe pca --embedding $E/${S}_mean_token.pt --fit-split train
uv run rq-probe train                                   # last-token, fit-all
uv run rq-probe train --fit-split train                 # last-token, fit-train
M=outputs/pca/${S}_mean_token_pca64_fit-all.pt
uv run rq-probe train --pca $M                          # mean-token, fit-all
uv run rq-probe evaluate --negative-control             # last-token fit-all: AUROC, Fig. 1, control
uv run rq-probe evaluate --fit-split train              # also writes the fit comparison table
uv run rq-probe evaluate --pca $M
uv run rq-probe analyze                                 # last-token, fit-all
uv run rq-probe analyze --pca $M
uv run rq-probe robustness --seed-stability
uv run python scripts/make_report_assets.py
```

No command produces the pooling comparison table (open item 1).

### 3.3 Traps

- **`rq-probe train --layers` or `--lr` overwrites the real probe file.** A partial run saves to the same `outputs/probes/` file as a full run, with NaN in the untrained layers. Rerun `rq-probe train` for that PCA file to restore it.
- **The notebook's `POOLING` default is `mean_token`.** Set it to `last_token` to reproduce the Tier 1 artifact.
- **The notebook clones the repository from GitHub.** Push first, or Colab runs old code.
- **The notebook file was last edited with a script, as JSON.** Git normalises its line endings to LF.
- **`outputs/metrics/errors_*.csv` contains dataset text.** It must stay out of git. `report/assets/` is gitignored too.
- **`torch.load` with `weights_only=True` rejects the old artifacts' metadata** (open item 6). Do not remove the `TorchVersion` allowlist in `src/rq_probe/probes/trainable.py`.
- **`rq-probe validate` hashes the CSV on every load.** A Windows checkout with autocrlf gives a different sha256 for identical content (PROTOCOL §1).
- **RQ.csv names the split `dev`; the code expects `validation`.** `src/rq_probe/data.py` maps the names. The upstream trainer crashed on this.
- **One lock file, two Pythons.** The local machine runs Python 3.12 with CPU-only torch. Colab runs Python 3.13 with CUDA torch. Both come from `uv.lock` (D9 #1).

## 4. How the owner likes to work

Observed over Phases 5 to 10.

- The owner asks for one phase at a time, by name. For anything larger than a small fix they expect a plan first, approved before implementation, often with an estimate of the work and the time.
- The plan so far: the owner writes the report prose. The agent supplies code, runs, tables, figures and the records in `docs/`.
- GPU steps are run by the owner in Colab. The agent prepares the notebook, then does everything downstream on the CPU.
- Replies work best as a short summary with results first, a small table where numbers are involved, then one line on what was skipped and one risk.
- Checklists and ordered task lists are welcome. The owner tracks progress against them.
- The owner moves between agents and sessions and prefers a self-contained handoff to chat history: documents to read in order, verified state, next work, working rules, no stale commit lists, unknowns marked `[UNVERIFIED]`.
