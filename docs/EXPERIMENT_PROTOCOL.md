# EXPERIMENT PROTOCOL

Scientific protocol for the reduced-scope replication. Paper refs: sections/pages of [2026.acl-long.5](https://aclanthology.org/2026.acl-long.5.pdf); code refs: files of ruyi101/rq-representation-probing @ default branch (audited 2026-11-01). Untested choices are marked `[UNVERIFIED]`.

## 1. Dataset

**RQ** (Zhuang & Riloff, ACL SRW 2020), distributed verbatim in the official repo (`data/RQ.csv`).

Verified statistics (computed from the shipped CSV, 2026-11-01; canonical sha256 `316ccc067eea564b96ea90ef23a09cc769efb922bddce1255c6d968ae7a75236` — the upstream git blob as served on Linux; a Windows checkout with autocrlf hashes differently while content stays identical, re-verified by `rq-probe validate` on every load):

| Split | Rows | Rhetorical (1) | Informational (0) |
|---|---|---|---|
| train | 3,200 | 1,508 | 1,692 |
| dev (→ validation) | 797 | 367 | 430 |
| test | 1,000 | 457 | 543 |
| **total** | **4,997** | **2,332** | **2,665** |

Matches paper §3.1 p.156 ("4,997 instances, 2,332 rhetorical, 3,200/797/1,000"). Columns: `context, question, label, dataset, id, question_with_context, binary_label`. Verified invariants: `label` ≡ `binary_label`; `id` = 0…4996 sequential = row order; no empty `question_with_context`. Text formulation: `question_with_context` (prior tweet + target question concatenated), paper main setting. Mean length 38.9 Llama-3.3-70B tokens (paper; Qwen3 tokenizer count to be reported at M3).

**SRAQ** (Ikumariegbe, Blanco & Riloff, EMNLP 2025) — Tier 3, opened 2026-12-19 (decision D10). Source: [github.com/Abby-OGV/sraq](https://github.com/Abby-OGV/sraq) at commit `ee076c2306ee78207a92c0ef118932f38f7891a1` (CC-BY-4.0), files `data/{train,dev,test}.jsonl`. Verified 2026-12-19 from the files themselves: they are **not** JSON lines but sequences of pretty-printed JSON objects with no separators; 384 / 103 / 484 records; label strings `rhetorical` / `informational`, 609 rhetorical of 971 (matches paper §3.1); no id field; sha256 `8b6924cd…`, `228300f7…`, `e6341cd8…` (full values in `scripts/prepare_sraq.py`). `scripts/prepare_sraq.py` downloads them at the pinned commit, checks the hashes and writes `data/raw/sraq/SRAQ_paragraph.csv` in the RQ schema: ids 0…970 in file order train → dev → test, `paragraph` as the text column (the paper's Paragraph formulation), rhetorical → 1 and informational → 0, splits from the file names (`dev` → validation). The CSV's sha256 is `f17b40d4f283ecae00e43dceb23e88ddae8dacb96e6465613eb7f707f7824642` (LF line endings, written explicitly; verified identical on Colab — the 2026-12-20 embedding artifact records this hash). Pipeline settings: `configs/sraq.yaml`, identical to `experiment.yaml` except the dataset block.

| Split | Rows | Rhetorical (1) | Informational (0) |
|---|---|---|---|
| train | 384 | 228 | 156 |
| dev (→ validation) | 103 | 62 | 41 |
| test | 484 | 319 | 165 |
| **total** | **971** | **609** | **362** |

Properties of the published data, left untouched: `paragraph` averages 45.6 words (paper: 58.5 Llama-3.3-70B tokens; the longest is 377 words), 522 of 971 paragraphs begin with a `Person_X:` author prefix, 13 paragraphs occur more than once: 10 of them in both train and test (22 of the 484 test rows, 4.5%, share their text with a training row), 15 extra copies inside test, and 5 of the 13 groups carry conflicting labels (checked 2026-12-21). `full_turn` is not used (66 of 971 rows exceed 512 words). The RQ pipeline reads none of these files.

**Data integrity checks (run before every stage, `rq-probe validate`):** schema; unique sequential ids; split mapping {dev,val,validation}→validation; label ∈ {0,1}; no missing text; per-split class distribution recorded; embeddings joined to labels **by id, never by assumed order**; truncation statistics (n > max_length) reported after tokenization.

## 2. Model

| | Primary | Fallback |
|---|---|---|
| Checkpoint | `Qwen/Qwen3-4B` @ revision `1cfa9a7208912126459214e8b04321603b3df60c` (pinned 2026-11-04; stable since the 2026-11-01 audit) | `Qwen/Qwen3-8B` (+ 8-bit loading) |
| Why | Official README's own example model; same family as paper's Qwen3-32B; ungated, Apache-2.0 | Exact paper appendix model (Figs. 13–15 report Qwen3-8B on RQ/last-token) |
| Config (from HF config.json, 2026-11-01) | 36 layers, hidden 2,560, bf16 checkpoint | 36 layers, hidden 4,096 |
| fp16 weights ≈ | 8.1 GB → fits T4-16G with activation headroom | 16.4 GB fp16 → does NOT fit; int8 ≈ 8.5 GB via bitsandbytes |
| Deviation from paper | Smaller model (paper main: 32B/70B; appendix: 8B) | Quantized activations ≠ paper's precision `[UNVERIFIED]` effect on probe AUROC |

Excluded: `Llama-3.1-8B-Instruct` (gated — HF token + license acceptance; access risk for graders), `gpt-oss-20b` (paper App. G reports unstable results for it), Qwen3-32B / Llama-3.3-70B (do not fit T4). If budget allows (~$10–20), Colab Pro L4 (24 GB) runs Qwen3-8B in bf16 unquantized as a stretch option.

## 3. Representation extraction

Paper §3.2 p.157. For each example, one forward pass with `output_hidden_states=True`; hidden states = tuple of L+1 = 37 tensors (embedding output + 36 layers).

- **last_token** (primary): hidden state of the final *valid* token. Upstream uses `h[0,-1,:]` — safe at batch=1 only. We batch, so per-example index = `attention_mask.sum(dim=1) − 1` (verified by test vs batch=1 reference).
- **mean_token** (Tier 2): Σ h_t·m_t / Σ m_t with attention mask m (upstream mean over all tokens at batch=1 ≡ unmasked mean; identical there, ours correct when batched). Special tokens included, matching upstream tokenizer defaults. The sum is accumulated in fp32 since 2026-12-20: hidden dimensions 0 and 4 carry values of several hundred at most positions (mean |h| 523 and 314 at layer 35 of the RQ mean-token artifact), so an fp16 sum exceeds its range of 65,504 for sequences longer than roughly 130 tokens. The first SRAQ mean-token run (2026-12-19, 971 rows) failed with `non-finite hidden states in batch starting at id 0` for that reason; a regression test reproduces the message. The RQ mean-token artifact (2026-11-08) came from the earlier fp16-sum path: it is all finite, and fp32 accumulation is expected to move its values only within fp16 rounding `[UNVERIFIED] on real data, not re-extracted`.
- **SRAQ last-token artifact (2026-12-20):** 971 × 37 × 2,560 fp32, 367,901,670 bytes, all finite; 0 of 971 rows exceed max_length=512 (Qwen3 tokenizer); pinned revision; `dataset_sha256` equal to the locally built CSV; torch 2.15.0+cu132, transformers 5.22.1, Python 3.13.18. The mean-token artifact of the same day passes the same checks, produced with the fp32 fix above; its largest per-layer mean |h| reaches 2,850 (layer 34, dim 4), the scale that overflowed the fp16 sum.
- Precision: fp16 weights, fp32 accumulation of saved embeddings; upstream saved bf16 and upcast later — we save fp32 directly (≈ 1.9 GB per artifact for Qwen3-4B: 4,997 × 37 × 2,560 × 4 B).
- Truncation: `max_length=512` with statistics reported (upstream had none). Measured on the real run (2026-11-04): **0/4,997 rows truncated** — max_length is a no-op on RQ with the Qwen3 tokenizer.
- Loop requirements (task §7): `model.eval()`, `torch.inference_mode()`, no grad, configurable batch/device/dtype, shard checkpoint every 500 examples + resume, progress log, ordering = CSV id order.
- CPU vs GPU: extraction = GPU — **measured on a free Colab T4 (2026-11-04)**: batch 16 fp16, 0.04–0.09 s/example, full 4,997-example run ≈ 5–7 min compute + ~8 GB model download once per runtime; peak VRAM not captured in that first run (est. < 9 GB; the extractor now self-reports). PCA = CPU (sklearn, minutes); probes = CPU; metrics = CPU.

## 4. PCA procedure

Paper §3.2 + App. A (p.166): k=64, per dataset×model×formulation, all probes in the same projected space per setting.

- Implementation: sklearn `PCA(n_components=64)` per layer, float32, CPU (port of `pca_transform.py`), with one deliberate engineering deviation: **`svd_solver="full"`** — sklearn's default auto-selects randomized SVD at this scale, which is nondeterministic without a fixed seed; the exact solver is deterministic, seed-free, and numerically equivalent up to SVD precision. Re-runs are bit-identical (unit-tested).
- **Fit split — the known contradiction:** paper App. B p.166 says the PCA mean µ is "computed on the training split", but `pca_transform.py` fits PCA on **all N rows (train+dev+test together)**. We run BOTH:
  - `fit_split: all` — published protocol, primary results (documented as containing test-set information in the basis; implication assessed in the report);
  - `fit_split: train` — leakage-controlled variant, reported side-by-side. If AUROC deltas are ≪ CI width (App. A found <1 pp for full-space vs PCA-64), conclusions stand under both.
- **First real-data run (2026-11-04, Qwen3-4B last-token artifact, 8-core CPU):** 64th-component explained variance min/median/max = **0.13% / 0.21% / 0.23%** across all 37 layers (both fit variants) — consistent with paper App. A (< 1%). The 64 PCs capture ~64% of total variance (median layer). All-vs-train mean divergence is small: relative ‖mean_all − mean_train‖ / ‖mean_all‖ median 0.84%, max 1.32%. The decisive comparison is probe AUROC under both fits (Phase 6).
- Basis saved (components, means, explained_variance_ratio) for map-back; layer ℓ of the artifact uses layer ℓ of the basis only — no cross-layer or cross-basis mixing (unit-tested).

## 5. Probes

Paper §3.3. All fit on **train split only** in PCA-64 space; hyperparameters from upstream `train.py` defaults `[UNVERIFIED]` (see REPRODUCTION_DECISIONS #4):

| Probe | Objective | Upstream code (reused) | Our protocol |
|---|---|---|---|
| diffMean | w = µ⁺ − µ⁻ (class means, Eq. 2) | `diffmean_analysis.ipynb` | train split; unit-normalized before projection (AUROC-invariant, kept for fidelity) |
| logistic | BCEWithLogits, linear, no bias | `model.py`, `trainer.py`, `utils.py` | SGD lr 0.1, wd 0, batch 256, ≤1000 epochs, early stop patience 20 on validation loss, best state restored, seeds 42 |
| hinge | mean clamp(1 − y·logit), y∈{−1,1} | `utils.hinge_loss` | same trainer/protocol |

- **Validation split:** used only for early stopping/model selection (upstream intent; broken upstream due to `dev` naming — fixed).
- **Test split:** touched only by final evaluation; no threshold tuning on it (AUROC is threshold-free anyway).
- Known upstream quirk kept deliberately: probes have **no bias term** although App. B's map-back math includes b — b≡0 upstream, bias-free scoring changes neither AUROC nor rankings (affine shift), and map-back reduces to `w_x = Wᵀw_z`, `b_x = −w_xᵀµ`. Documented, unit-tested.
- lr sensitivity check (3 values × 1 layer) before the full sweep; recorded in REPRODUCTION_DECISIONS. Measured (2026-11-05, logistic, layer 18, fit-all): dev AUROC 0.889 / 0.901 / 0.902 for lr 0.1 / 0.01 / 0.001 — spread ≈ 1.3 pp, moderately insensitive; upstream default kept.

## 6. Evaluation metrics

Paper §3.4. Split discipline: per-layer metrics on **test** split (paper §3.3: "all results below are reported on the test split"); train/dev numbers also logged for diagnosis, clearly labeled.

- **AUROC** (primary): sklearn `roc_auc_score` on probe-score projections, per layer. 95% CI: Hanley–McNeil analytic formula (exact port of upstream `auc_confint_hanley_mcneil`, z=1.96). Tier 3 adds bootstrap CI over examples (resampling unit = test examples, B=2000).
- **Cosine similarity** between probe directions: unit-normalized vectors, per layer, PCA space (matches upstream `within_dataset_cosine.ipynb`); transfer cosine in original space after map-back (matches `map_back.ipynb` + Fig. 4).
- **Spearman ρ** between two probes' test-split scores (raw projections, PCA space); bootstrap CI n=2000, seed=0, unit=examples (port of `spearman_ci`).
- **Jaccard overlap** of top-20% and bottom-20% sets by each probe's scores on test split, `argpartition`, frac=0.2 (paper Fig. 2 caption; upstream transfer notebook's frac=0.1 is treated as a bug).
- Metric-space table (what runs where — verified from upstream):

| Metric | Space | Scores used | Split |
|---|---|---|---|
| AUROC | PCA-64 | projection on unit direction | test (+train/dev logged) |
| cosine | PCA-64 (within) / original (transfer) | normalized W vectors | all layers |
| Spearman | PCA-64 (within) / original (transfer) | raw projection scores | test |
| Jaccard | PCA-64 (within) / original (transfer) | raw projection scores | test, top/bottom 20% |

- **First real-data run (2026-11-07, fit-all + fit-train, test n=1,000): M6 gate passed.** Trained probes mid-layer (13–25) mean test AUROC **0.825** (logistic peak 0.867 [0.844, 0.890] @ L28; hinge peak 0.860), diffMean lower throughout (mid-layer 0.771, peak 0.799), early-layer signal present (L0 ≈ 0.63–0.64). The paper Fig. 1 col. 1 pattern is replicated qualitatively at 4B scale.
- **Negative control** (shuffled train labels → logistic retrained per layer → untouched real test labels): AUROC min/mean/max = 0.292/0.556/0.693. *Correction (2026-11-28):* the earlier reading attributed the offset from 0.5 to early stopping on real dev labels; that explanation is wrong — shuffling the validation labels as well leaves the spread unchanged (mean 0.539). A label-free probe is an arbitrary direction, and arbitrary directions in this 64-dim PCA space are not a fair coin: 95% of 500 random unit directions per layer score between ~0.31 and ~0.70. The real logistic probe is above the 97.5th percentile of that reference at 36/37 layers (exception: layer 25, also flagged by the seed analysis). `evaluate --negative-control` now records the random-direction reference next to the control.
- **PCA fit-split comparison:** *correction (2026-11-28) of the earlier "≤ 0.015 per (probe, layer)" claim.* Per-layer deltas reach **0.205** (hinge, layer 34) and **0.125** (logistic, layer 25) — trained probes converge to different solutions at isolated layers — while diffMean never exceeds 0.001 and every mid-layer band mean moves by ≤ 0.015 (logistic 0.825 → 0.840, hinge 0.825 → 0.816, diffMean 0.771 → 0.771). Band-level conclusions unchanged, as predicted by paper App. A and D3; single-layer values are not comparable across fits.
- **Alignment (Phase 7a, 2026-11-07, fit-all, test split): M7a gate passed.** Direction cosine: logistic+hinge mean **0.922** (min 0.727) ≫ logistic+diffmean 0.518 / hinge+diffmean 0.548 — probes with near-identical AUROC find substantially different directions relative to diffMean: the paper's decodability ≠ alignment dissociation (Fig. 2) at 4B scale. Jaccard: top-20% < bottom-20% for all three pairs (0.533<0.646, 0.298<0.525, 0.364<0.535) — paper §5 pattern. Map-back (App. B closed form): original-space AUROC equals PCA-space AUROC with max |Δ| = 0.00000 across 3 probes × 37 layers.
- **Mean pooling (Phase 7b, 2026-11-08, fit-all, test n=1,000): M7b gate passed.** mean_token does **not** beat last_token anywhere that matters: mid-layer (13–25) mean AUROC 0.582–0.632 vs 0.771–0.825 last-token (Δ −0.18 to −0.24); mean wins only 11/111 (probe, layer) cells; mean-token peaks ≈ 0.74–0.76 vs last-token 0.86–0.87. Last-token representations carry the rhetorical signal (D8 claim 3, consistent with the paper). App. A gate also green on the mean artifact (64th-comp evr max 0.27% ≪ 1%, both fits). Alignment dissociation replicates under mean pooling: logistic+hinge cosine mean 0.976 ≫ diffMean pairs 0.37–0.39; top-20% Jaccard < bottom-20% in all pairs.
- **Robustness & error analysis (Phase 8, 2026-11-08, fit-all, operating layer L28): conclusions unchanged, one caveat recorded.** (i) *Length is not the probe* (paper §7 Table 2 analog): word-count-only test AUROC 0.576 vs logistic 0.867; length-tercile AUROC is flat (0.855 / 0.888 / 0.844 short→long); logistic mid-layer |ρ(score, word length)| mean 0.171 (max 0.267; all-layer max 0.418 at the weak hinge L35). (ii) *Errors at L28* (threshold 0): logistic tp=375 fp=145 fn=82 tn=398; logistic+hinge prediction agreement 0.914 ≫ diffMean pairs (0.709/0.793) — mirrors the cosine dissociation; per-example CSV in outputs/metrics. (iii) *3-seed stability (42/1/2, logistic+hinge):* mid-layer (13–25) mean AUROC per seed 0.825/0.820/0.798 (logistic) and 0.825/0.810/0.795 (hinge) — the trained-probe band and the trained > diffMean ordering hold for every seed. **Caveat:** single-layer seed std reaches 0.133 (logistic L24: 0.844/0.832/0.608), exceeding the mean Hanley–McNeil CI width (0.056) — the analytic CI covers sampling noise only, not training-seed noise; single-layer AUROC values (and the visible mid-layer dips in Fig. 1) must be read as seed-noisy, aggregate/band-level claims are the robust ones.

- **SRAQ, in-dataset (Tier 3, 2026-12-20; Paragraph formulation; PCA fit-all; test n=484 = 319 rhetorical / 165 informational; Qwen3-4B; seed 42).** Artifacts `SRAQ_paragraph_Qwen3-4B_{last_token,mean_token}`. PCA gates hold: 64th-component evr max 0.267% (last-token) and 0.212% (mean-token); 64 PCs hold a median 67.1% and 99.9% of the variance. (i) *Last-token AUROC:* mid-layer (13–25) means logistic 0.788, hinge 0.780, diffMean 0.779; peaks logistic 0.814 [0.777, 0.851] at L27, hinge 0.813 [0.776, 0.850] at L26, diffMean 0.808 [0.771, 0.846] at L32; no layer below 0.5; layer 0 is already at 0.680. Trained probes beat diffMean at 26/37 (logistic) and 23/37 (hinge) layers, by +0.009 and +0.001 in the mid band (RQ at 4B: +0.054 for both). (ii) *Alignment, last-token:* logistic+hinge cosine 0.860 / 0.949 / 0.983 (min / mean / max), Spearman mean 0.893; the diffMean pairs reach cosine 0.503 and 0.513 (range 0.298–0.981), Spearman 0.683 and 0.694; top-20% Jaccard mean is below bottom-20% for every pair — 0.613 vs 0.713 (logistic+hinge), 0.355 vs 0.541, 0.348 vs 0.530 — at 27/37, 35/37 and 32/37 layers. Map-back sanity: max |ΔAUROC| = 0.00002. (iii) *Mean-token:* mid-layer means logistic 0.583, hinge 0.625, diffMean 0.677; the early layers peak at L3 (0.797 / 0.794) and the mid layers are unstable (minima 0.329 at L17 and 0.328 at L16; 6 and 2 layers below 0.5); logistic+hinge cosine mean 0.771 with a mid-band Spearman of 0.091. (iv) *Robustness, last-token, operating layer L27:* word-count-only AUROC **0.676** (RQ: 0.576); rhetorical paragraphs average 52.8 words against 28.4; |ρ(score, words)| mid-band mean 0.485 (logistic), 0.444 (hinge), 0.670 (diffMean); inside the length terciles at L27 logistic 0.804 / 0.736 / 0.828, hinge 0.802 / 0.759 / 0.728, diffMean 0.775 / 0.723 / 0.837 (short → long). Confusion at L27: logistic tp=221 fp=40 fn=98 tn=125. Negative control: shuffled-train-label logistic 0.264 / 0.515 / 0.724; the random-direction null's 95% range spans 0.274–0.723; the real logistic probe is above its 97.5th percentile at 34/37 layers (not at L0, L23, L35). (v) *3-seed stability (42/1/2):* mid-layer mean per seed logistic 0.788 / 0.783 / 0.778, hinge 0.780 / 0.768 / 0.762; single-layer std up to 0.128 (logistic L31: 0.804 / 0.581 / 0.801) and 0.144 (hinge L26: 0.813 / 0.817 / 0.565) against a mean Hanley–McNeil CI width of 0.081; std exceeds that width at 3/37 layers per probe. **Reading:** every SRAQ pattern the paper reports in §4–5 (p.159–160) is present at 4B — probes well above chance, trained probes only marginally above diffMean, hinge ≈ logistic, diffMean about half-aligned with them (paper: "≈ 0.5"), top-ranked overlap below bottom-ranked overlap, and mean pooling useful only at early layers and unstable. **Caveats:** length is a far stronger proxy on SRAQ than on RQ, so SRAQ AUROC must not be read as length-independent; the probes still reach 0.73–0.83 inside every length tercile, and the closeness of the layer-0 AUROC (0.680) to the length baseline (0.676) is an observation, not evidence that they are the same signal. With 384 training and 103 validation rows, single-layer values are seed-noisy: state conclusions per band.

- **Cross-dataset transfer (Tier 3, 2026-12-21; last-token, PCA fit-all; `rq-probe transfer`):** a direction learned on one dataset is mapped back to the original space (App. B) and scored on the other dataset's test split; nothing is fitted on target rows (§7 #6, D5). *RQ → SRAQ* (484 target test rows): mid-band (13–25) transfer AUROC logistic 0.763, hinge 0.767, diffMean 0.795, against SRAQ-native 0.788 / 0.780 / 0.779 (Δ −0.026 / −0.013 / +0.015); all-layer means 0.749 / 0.750 / 0.773; at least 0.7 at 31, 32 and 35 of 37 layers; peaks 0.814 [0.777, 0.851] (L24), 0.810 [0.773, 0.848] (L27), 0.813 [0.775, 0.850] (L31). *SRAQ → RQ* (1,000 target test rows): mid-band transfer AUROC 0.714 / 0.697 / 0.748 against RQ-native 0.825 / 0.825 / 0.771 (Δ −0.111 / −0.128 / −0.023); all-layer means 0.655 / 0.657 / 0.722; peaks 0.770 [0.740, 0.799] (L21), 0.772 [0.743, 0.802] (L26), 0.793 [0.764, 0.821] (L30). *Direction cosine in the original space* (identical in both directions, as it must be): logistic −0.007 / 0.140 / 0.313, hinge 0.012 / 0.133 / 0.399, diffMean 0.219 / 0.371 / 0.488 (min / mean / max over layers); mid-band means 0.211, 0.177, 0.407. *Ranking agreement with the target-native probe* (Spearman, mid band): RQ → SRAQ 0.584 / 0.569 / 0.810; SRAQ → RQ 0.471 / 0.415 / 0.824. Top-20% Jaccard is below bottom-20% in the mid band for every probe (RQ → SRAQ 0.260 / 0.241 / 0.369 against 0.445 / 0.447 / 0.459; SRAQ → RQ 0.226 / 0.210 / 0.375 against 0.313 / 0.289 / 0.433) and at 33–36 of 37 layers (RQ → SRAQ) and 23–25 of 37 (SRAQ → RQ). *Length check:* transferred RQ probes track SRAQ word count (|ρ| mid-band mean 0.441 / 0.496 / 0.608); inside the word-count terciles of the SRAQ test rows the transfer AUROC averages 0.727 / 0.731 / 0.759 in the mid band (minima 0.623 / 0.637 / 0.708) against a word-count-only baseline of 0.676. SRAQ → RQ: |ρ| 0.238 / 0.209 / 0.390; tercile means 0.705 / 0.688 / 0.735 (minima 0.589 / 0.544 / 0.680) against a baseline of 0.576. **Reading:** the paper's §6 (p.160) pattern is present at 4B — a modest AUROC drop under transfer that stays around 0.7–0.8 in the mid layers, only moderate rank agreement for the trained probes and higher for diffMean, top-ranked overlap below bottom-ranked overlap, and a low cosine between the two datasets' directions. Two observations to carry into the report: diffMean transfers as well as or better than the trained probes, and it is also the probe whose two dataset directions are the most aligned (the paper notes the higher diffMean similarity in its Fig. 4 discussion); and SRAQ-trained probes transfer worse to RQ (Δ −0.111 / −0.128) than the reverse, in line with the weaker SRAQ probes. **Caveats:** transfer into SRAQ is not length-independent (see the length check); the trained directions' cosine (0.140 and 0.133 mean) is below the paper's "typically around 0.2–0.4"; transfer scores are decodability results, not evidence that the model uses a shared direction.

## 7. Leakage checks (task §6.2)

1. PCA fit split recorded in every artifact; both variants reported (§4).
2. diffMean + probes: train split only — asserted in code (no all-split means).
3. Early stopping/selection: validation loss only.
4. Test set: read exactly once per (probe, layer) at evaluation; no test-derived statistics fed back anywhere.
5. Join-by-id between CSV rows, embedding rows, and labels — never positional assumption without check (upstream checked max id; we keep that test).
6. Transfer protocol (Tier 3): source direction trained on source-train, mapped back to original space (App. B), applied to target embeddings; scored on target **test** split (upstream committed cell used all rows — corrected). Implemented as `rq-probe transfer` and run on 2026-12-21 in both directions (§6); a test corrupts the target's train and validation rows and checks that no transfer number moves.

## 8. Expected outputs

1. Dataset statistics table (§1). 2. Embedding artifacts + metadata. 3. Layer-wise AUROC table (3 probes × 37 layers, with CIs). 4. Fig-1-style AUROC×layer plot. 5. Probe comparison table (RQ2). 6. Alignment panel: cosine / Spearman / Jaccard curves (RQ3). 7. Leakage-variant comparison table. 8. Error analysis: agreement/disagreement examples, length statistics (§7-style, Tier 2/3).

## 9. Interpretation limits (mandatory in the report)

A linear probe establishes **decodability**, not causal use. The paper itself separates separability (Fig. 1) from alignment (Figs. 2–4) and from causal steering (App. F — excluded here). Our report claims only: (i) linear decodability at reduced scale, (ii) (dis)agreement among probes, (iii) consistency with the paper's qualitative pattern. No "LLMs understand rhetorical questions" phrasing. Cross-model claim ("rhetoric is heterogeneously encoded") is reported as *consistent-with*, not *demonstrated-by*, our 4B single-model experiment.

## 10. Deviations from the paper (summary — full rationale in REPRODUCTION_DECISIONS.md)

1. Model scale: Qwen3-4B (or 8B int8) instead of 32B/70B — hardware.
2. Datasets: RQ only in Tiers 1–2 — SRAQ access/effort; Tier 3 adds it (it is publicly available, CC-BY-4.0; opened 2026-12-19, D10 — Paragraph formulation only).
3. max_length=512 truncation added (upstream: none).
4. PCA fit-split variant added (paper-protocol run kept as primary).
5. Transfer evaluation restricted to test split (correcting upstream notebook state toward the paper's stated protocol).
6. Excluded: steering (App. F), Grassmann geometry (App. C), ModernBERT (App. E), pooling grid (App. D — optional Tier 3).
7. Probe hyperparameters: upstream code defaults `[UNVERIFIED]` which produced the paper figures.
