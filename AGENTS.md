# AGENTS.md

Working guide for coding agents in this repository. Read it before changing anything.

**What this repo is:** a partial replication of "Rhetorical Questions in LLM Representations: A Linear Probing Study" (Yao et al., ACL 2026) at reduced scale: Qwen3-4B, the RQ dataset, one free Colab T4 for the GPU step. A second dataset, SRAQ (Tier 3), is being added: its preparation, extraction, in-dataset pipeline and cross-dataset transfer are done; the report update is pending in `docs/HANDOFF.md` §2.2. It is a DS310 course project. Every result is a *partial replication at reduced scale*.

## Read first, in this order

1. `docs/HANDOFF.md`: status, remaining work, open items, traps.
2. `README.md`: phase table and setup.
3. `docs/MASTER_PLAN.md`: research goals and the audit of the upstream code.
4. `docs/EXPERIMENT_PROTOCOL.md`: the scientific protocol, with the recorded real-data results in §6.
5. `docs/IMPLEMENTATION_ROADMAP.md`: milestones M0–M10, test plan, drop rules.
6. `docs/REPRODUCTION_DECISIONS.md`: decisions D1–D10 and what may and may not be claimed.

Also available: `docs/REPOSITORY_DESIGN.md` (layout, CLI, artifact naming), `docs/RISK_REGISTER.md`, `docs/COLAB_RUNBOOK.md`, `docs/REPRODUCTION_CHECKLIST.md` (the Phase 10 pass).

Do not re-audit the paper or the upstream repository (`ruyi101/rq-representation-probing`). That work is done and recorded in `docs/MASTER_PLAN.md` §4.

## Environment

- Windows with Git Bash. Python only through uv: always `uv run ...`.
- The local machine is CPU-only with 8 cores. Every stage except extraction runs there.
- The GPU stage runs only in `notebooks/colab_phase3_extraction.ipynb` on a Colab T4. The owner runs the notebook by hand and copies the artifact back. The agent prepares the notebook and the commands, and does everything downstream on the CPU.
- Setup is `uv sync`. Tests are `uv run pytest`, which take about a minute.

## Working rules

These are the owner's standing instructions.

- One phase at a time. The owner names the phase. Do not start the next one unasked.
- Make the smallest complete change that solves the task. No unrequested features, options, files or refactors. Reuse what the repo already has.
- End every reply with what you skipped and the one risk the owner must know.
- `uv run pytest` must be green before every commit.
- After each completed phase, commit and push to `main`. Update the README phase table, the relevant docs section and the status block of `docs/HANDOFF.md` in the same commit.
- Never modify `data/raw/RQ.csv` or any dataset label or split.
- Probes train on the train split only. The test split is read only by the evaluation stages (`evaluate`, `analyze`, `robustness`) and is never used to select anything.
- No causal claims anywhere. A probe shows that information is decodable, not that the model uses it.
- Mark anything you could not verify as `[UNVERIFIED]`. Never invent a number.
- `outputs/` is gitignored and holds the GPU results. Never commit it. Never delete it.

## Pipeline

Commands in order. Each one takes `-c configs/experiment.yaml`, which is the default.

| Step | Command | Runs on | Time |
|---|---|---|---|
| Validate the dataset | `uv run rq-probe validate` | CPU | seconds |
| Extract hidden states | `uv run rq-probe extract --pooling last_token` (or `mean_token`) | Colab T4, through the notebook | 5–7 min, plus one 8 GB download |
| PCA-64 per layer | `uv run rq-probe pca --fit-split all` (or `train`) | CPU | about 5 min per fit |
| Train the probes | `uv run rq-probe train` | CPU | a few minutes |
| Test AUROC with CIs, Fig. 1 | `uv run rq-probe evaluate` | CPU | seconds |
| Alignment and map-back | `uv run rq-probe analyze` | CPU | about 2 min |
| Errors, length proxy, seeds | `uv run rq-probe robustness` | CPU | seconds, or 5 min with `--seed-stability` |
| Cross-dataset transfer (SRAQ) | `uv run rq-probe transfer -c configs/experiment.yaml --target-config configs/sraq.yaml`, then the reverse | CPU | about 2–3 min per direction |
| Report tables and figures | `uv run python scripts/make_report_assets.py` | CPU | seconds |

`docs/HANDOFF.md` §3.2 lists the exact sequence that produced the current results, including the flags for the other PCA fit and for mean pooling.

SRAQ (Tier 3) runs through the same commands with `-c configs/sraq.yaml`. Its CSV is built by `uv run python scripts/prepare_sraq.py` (download at a pinned commit, sha256 check, conversion to the RQ schema), and the notebook's `DATASET` parameter selects it for the GPU step. `validate` needs `--text-column paragraph` for it. `rq-probe transfer -c <source config> --target-config <target config>` scores one dataset's probes on the other's test split, in the original hidden-state space.

## If documents disagree

The code, the metadata stored inside each artifact, and `docs/EXPERIMENT_PROTOCOL.md` §6 are the source of truth. If any other document disagrees with them, including this one or `docs/HANDOFF.md`, trust those three and fix the document.
