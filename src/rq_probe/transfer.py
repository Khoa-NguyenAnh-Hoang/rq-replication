"""Cross-dataset transfer (Tier 3; paper section 6, Figs. 3-4).

A probe direction learned on a SOURCE dataset is mapped back to the original
hidden-state space (the App. B closed form, the same `map_back` as the
within-dataset sanity check) and scored on the TARGET dataset's test rows.
Nothing is fitted on target rows: the source side contributes its PCA basis
and its probes, the target contributes raw embeddings and labels for scoring
and its own probes for comparison (PROTOCOL section 7 #6; D5: target test
split only, Jaccard frac 0.2). Both datasets code rhetorical as 1, so scores
and cosines are directly comparable.

Per layer and probe, one record:
- transfer AUROC with Hanley-McNeil CI on the target test split, next to the
  target-native probe's AUROC on the same rows (paper Fig. 3, first row);
- Spearman (bootstrap CI) and top/bottom-20% Jaccard between the transferred
  scores and the target-native scores (paper Fig. 3, rows 2-3);
- cosine between the source and the target direction, both in the original
  space (paper Fig. 4);
- a length check, as in `robustness`: Spearman between the transferred scores
  and the target's word counts, and the transfer AUROC inside each word-count
  tercile of the target test rows, next to the word-count-only baseline.

Artifacts: outputs/metrics/transfer_{source}_to_{target}_{pooling}.jsonl (+ table,
figures under outputs/figures). Like `evaluate` and `analyze`, this stage
reads the target test split once and feeds nothing back.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from .alignment import cosine_directions, map_back
from .config import PROBE_NAMES, Config
from .data import load_dataset
from .evaluate import METRICS_DIR, _write_jsonl, read_records, resolve_pca, split_masks
from .metrics import auroc, auroc_hanley_mcneil, spearman, spearman_bootstrap, top_bottom_jaccard
from .plotting import fig3_transfer, fig4_transfer_cosine
from .probes.trainable import probe_artifact_path


class TransferError(RuntimeError):
    pass


def _load_side(cfg: Config, pca_path: Path) -> dict:
    """PCA embeddings, basis, probes and provenance of one dataset."""
    obj = torch.load(pca_path, map_location="cpu", weights_only=True)
    X = obj["embeddings"].float()
    N, L, K = X.shape
    if obj.get("ids") != list(range(N)):
        raise TransferError(f"{pca_path}: ids violate the row-alignment contract (ids must be 0..N-1)")

    basis_path = pca_path.parent / f"{pca_path.stem}_basis.pt"  # pca_step naming: same stem + _basis
    if not basis_path.is_file():
        raise TransferError(f"PCA basis not found: {basis_path} (run `rq-probe pca` first)")
    basis = torch.load(basis_path, map_location="cpu", weights_only=True)

    probes = [p for p in cfg.probes if p in PROBE_NAMES and probe_artifact_path(pca_path, p).is_file()]
    if not probes:
        raise TransferError(f"no probe artifacts under {pca_path.stem} (run `rq-probe train` first)")
    W = {
        p: torch.load(probe_artifact_path(pca_path, p), map_location="cpu", weights_only=True)["W"].float()
        for p in probes
    }
    return {
        "X": X,
        "labels": torch.tensor(obj["labels"], dtype=torch.long),
        "splits": list(obj["splits"]),
        "components": basis["components"].float(),  # [L, K, D]
        "means": basis["means"].float(),  # [L, D]
        "probes": probes,
        "W": W,
        "meta": obj.get("meta", {}),
    }


def run_transfer(
    cfg: Config,
    *,
    target_cfg: Config,
    source_pca: str | Path | None = None,
    target_pca: str | Path | None = None,
    log=print,
) -> Path:
    """Score the source dataset's probes on the target dataset's test split.

    `cfg` describes the source, `target_cfg` the target; both default to their
    configured fit-all PCA artifact. Returns the transfer JSONL path.
    """
    source_pca = resolve_pca(cfg, source_pca, None)
    target_pca = resolve_pca(target_cfg, target_pca, None)
    src, tgt = _load_side(cfg, source_pca), _load_side(target_cfg, target_pca)

    L, K, D = src["components"].shape
    src_meta, tgt_meta = src["meta"].get("source_meta", {}), tgt["meta"].get("source_meta", {})
    for key in ("model_checkpoint", "pooling"):
        if src_meta.get(key) != tgt_meta.get(key):
            raise TransferError(
                f"source and target differ in {key}: {src_meta.get(key)!r} vs {tgt_meta.get(key)!r}"
            )
    if tuple(tgt["components"].shape) != (L, K, D):
        raise TransferError(
            f"incompatible shapes: source {tuple(src['components'].shape)} vs target "
            f"{tuple(tgt['components'].shape)} (layers, components, dimensions)"
        )

    orig_path = Path(tgt["meta"]["source_artifact"]) if tgt["meta"].get("source_artifact") else None
    if orig_path is None or not orig_path.is_file():
        raise TransferError(f"target embedding artifact not found: {orig_path} (transfer scores in the original space)")
    X_orig = torch.load(orig_path, map_location="cpu", weights_only=True)["embeddings"].float()
    if X_orig.shape[0] != tgt["X"].shape[0] or X_orig.shape[2] != D or X_orig.shape[1] != L:
        raise TransferError(
            f"target embedding artifact {orig_path} has shape {tuple(X_orig.shape)}, expected "
            f"({tgt['X'].shape[0]}, {L}, {D})"
        )

    probes = [p for p in src["probes"] if p in tgt["probes"]]
    dropped = sorted(set(src["probes"]) ^ set(tgt["probes"]))
    if dropped:
        log(f"skipping probes missing on one side: {dropped}")
    if not probes:
        raise TransferError("no probe is available on both datasets")

    masks = split_masks(tgt["splits"])
    y_test = tgt["labels"][masks["test"]]
    if len(torch.unique(y_test)) < 2:
        raise TransferError("target test split has a single class — AUROC is undefined")
    n_test = int(masks["test"].sum())

    # length check (as in `robustness`): is the transferred probe more than a length detector on
    # the target? Word counts come from the target CSV, whitespace tokens.
    dataset = load_dataset(target_cfg.dataset.file, text_column=target_cfg.dataset.text_column)
    if dataset.n_rows != tgt["X"].shape[0]:
        raise TransferError(f"target CSV rows ({dataset.n_rows}) != artifact rows ({tgt['X'].shape[0]})")
    words_test = torch.tensor([len(t.split()) for t in dataset.texts], dtype=torch.float32)[masks["test"]]
    cuts = np.quantile(words_test.numpy(), [1 / 3, 2 / 3])
    terciles = np.digitize(words_test.numpy(), cuts)  # 0, 1, 2
    y_np = y_test.numpy()

    pooling = src_meta.get("pooling", "unknown")
    tag = f"{cfg.dataset.name}_to_{target_cfg.dataset.name}_{pooling}"

    meta_common = {
        "source_artifact": str(source_pca),
        "target_artifact": str(target_pca),
        "source_dataset": cfg.dataset.name,
        "target_dataset": target_cfg.dataset.name,
        "n_test": n_test,
        "n_pos_test": int((y_test == 1).sum()),
        "n_neg_test": int((y_test == 0).sum()),
        "length_baseline_auroc": auroc(y_np, words_test.numpy()),  # word count alone on the target test rows
        "seed": cfg.experiment.seed,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    records = []
    t0 = time.time()
    for layer in range(L):
        native = {p: (tgt["X"][:, layer, :] @ tgt["W"][p][layer])[masks["test"]] for p in probes}
        for p in probes:
            w_x_src, b_x_src = map_back(src["W"][p][layer], src["components"][layer], src["means"][layer])
            transferred = (X_orig[:, layer, :] @ w_x_src + b_x_src)[masks["test"]]
            w_x_tgt = tgt["components"][layer].T @ tgt["W"][p][layer]
            auc_tr, lo_tr, hi_tr = auroc_hanley_mcneil(y_np, transferred.numpy())
            auc_nat, lo_nat, hi_nat = auroc_hanley_mcneil(y_np, native[p].numpy())
            rho, rho_lo, rho_hi = spearman_bootstrap(transferred.numpy(), native[p].numpy())
            j_top, j_bot = top_bottom_jaccard(transferred.numpy(), native[p].numpy())
            s_np = transferred.numpy()
            in_tercile = [
                float(auroc(y_np[terciles == b], s_np[terciles == b])) if len(np.unique(y_np[terciles == b])) == 2 else None
                for b in (0, 1, 2)
            ]
            records.append(
                {
                    "layer": layer,
                    "probe": p,
                    "auroc_transfer": auc_tr,
                    "ci95_lo": lo_tr,
                    "ci95_hi": hi_tr,
                    "auroc_native": auc_nat,
                    "native_ci95_lo": lo_nat,
                    "native_ci95_hi": hi_nat,
                    "delta": auc_tr - auc_nat,
                    "spearman": rho,
                    "spearman_ci_lo": rho_lo,
                    "spearman_ci_hi": rho_hi,
                    "jaccard_top": j_top,
                    "jaccard_bottom": j_bot,
                    "cosine_original": cosine_directions(w_x_src, w_x_tgt),
                    "spearman_length": spearman(s_np, words_test.numpy()),
                    "auroc_length_tercile": in_tercile,  # transfer AUROC inside each word-count tercile, short → long
                    "meta": meta_common,
                }
            )
        if (layer + 1) % 10 == 0 or layer == L - 1:
            log(f"transfer: layer {layer + 1}/{L} done ({time.time() - t0:.0f}s)")

    jsonl_path = METRICS_DIR / f"transfer_{tag}.jsonl"
    _write_jsonl(jsonl_path, records)
    _write_transfer_table(jsonl_path, probes)
    title_scope = f"{cfg.dataset.name} → {target_cfg.dataset.name}, {pooling}, {cfg.model.checkpoint.split('/')[-1]}, PCA-{K}"
    fig3 = fig3_transfer(
        jsonl_path, Path("outputs/figures") / f"fig3_transfer_{tag}.png", title=f"Cross-dataset transfer ({title_scope})"
    )
    # the cosine panel is narrower: name the datasets and model only, or the title is clipped
    fig4 = fig4_transfer_cosine(
        jsonl_path,
        Path("outputs/figures") / f"fig4_transfer_cosine_{tag}.png",
        title=f"Source vs target direction cosine ({cfg.dataset.name} → {target_cfg.dataset.name}, {cfg.model.checkpoint.split('/')[-1]})",
    )

    log(f"transfer {cfg.dataset.name} -> {target_cfg.dataset.name}: "
        f"scored on {n_test} target test rows ({meta_common['n_pos_test']} rhetorical / {meta_common['n_neg_test']} informational); "
        f"word-count-only AUROC on the same rows {meta_common['length_baseline_auroc']:.3f}")
    for p in probes:
        rows = [r for r in records if r["probe"] == p]
        cos = [r["cosine_original"] for r in rows]
        terc = [t for r in rows for t in r["auroc_length_tercile"] if t is not None]
        log(
            f"{p}: AUROC transfer mean {sum(r['auroc_transfer'] for r in rows) / len(rows):.3f} "
            f"(min {min(r['auroc_transfer'] for r in rows):.3f}, max {max(r['auroc_transfer'] for r in rows):.3f}) "
            f"vs target-native mean {sum(r['auroc_native'] for r in rows) / len(rows):.3f}; "
            f"cosine min/mean/max {min(cos):.3f}/{sum(cos) / len(cos):.3f}/{max(cos):.3f}; "
            f"Spearman mean {sum(r['spearman'] for r in rows) / len(rows):.3f}; "
            f"Jaccard top mean {sum(r['jaccard_top'] for r in rows) / len(rows):.3f} vs bottom "
            f"{sum(r['jaccard_bottom'] for r in rows) / len(rows):.3f}; "
            f"|rho(score, words)| mean {sum(abs(r['spearman_length']) for r in rows) / len(rows):.3f}; "
            f"transfer AUROC inside length terciles mean {sum(terc) / len(terc):.3f} (min {min(terc):.3f})"
        )
    log(f"saved {len(records)} records to {jsonl_path}")
    log(f"saved figures to {fig3} and {fig4}")
    return jsonl_path


def _write_transfer_table(jsonl_path: Path, probes: list[str]) -> Path:
    by_layer: dict[int, dict[str, dict]] = {}
    for r in read_records(jsonl_path):
        by_layer.setdefault(r["layer"], {})[r["probe"]] = r
    header = ["layer"]
    for p in probes:
        header += [f"{p} transfer [95% CI]", f"{p} native", f"{p} cos", f"{p} ρ", f"{p} Jtop", f"{p} Jbot"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for layer in sorted(by_layer):
        row = [str(layer)]
        for p in probes:
            r = by_layer[layer].get(p)
            row += (
                [
                    f"{r['auroc_transfer']:.3f} [{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}]",
                    f"{r['auroc_native']:.3f}",
                    f"{r['cosine_original']:.3f}",
                    f"{r['spearman']:.3f}",
                    f"{r['jaccard_top']:.3f}",
                    f"{r['jaccard_bottom']:.3f}",
                ]
                if r
                else ["—"] * 6
            )
        lines.append("| " + " | ".join(row) + " |")
    out = jsonl_path.parent / f"transfer_table_{jsonl_path.stem.removeprefix('transfer_')}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
