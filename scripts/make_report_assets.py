"""Generate report assets (Phase 9): tables, figures, headline numbers.

Reads the metrics JSONLs / tables / figures under outputs/ and the dataset CSV,
then writes:

report/assets/ (gitignored; regenerate any time with this script)
- numbers.json            machine-readable headline numbers (traceability: every
                          report number should come from here)
- dataset_stats.md        split/class table (recomputed from the CSV)
- probe_comparison.md     per stem: mid-layer mean + peak per probe (RQ2)
- robustness_summary.md   negative control, length proxy, seed stability, errors
- copies of the generated AUROC/alignment/comparison tables and figures

report/paper/tables/ (committed; the paper's measured tables)
- tab_auroc.tex, tab_alignment.tex, tab_robustness.tex, tab_errors.tex
- tab_sraq.tex, tab_sraq_robustness.tex, tab_transfer.tex (Tier 3; only when
  the SRAQ and transfer records exist)
  A table is written only when its source records exist, so a fresh clone
  keeps the committed versions.

Dataset dimension: RQ stems start with "RQ_", SRAQ stems with "SRAQ_". The
RQ-only derived numbers (fit-split comparison, mean-versus-last delta, the
RQ tables) never read an SRAQ stem; SRAQ has its own `numbers["sraq"]` block.

Usage: uv run python scripts/make_report_assets.py [--metrics-dir ... --csv ... --sraq-csv ... --out-dir ...]
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import statistics
from collections import defaultdict
from pathlib import Path

from rq_probe.data import load_dataset

MID_LO, MID_HI = 13, 25  # "mid layers" band used throughout the docs
TRAINABLE = ("logistic", "hinge", "diffmean")
PAIRS = ("logistic+hinge", "logistic+diffmean", "hinge+diffmean")
PROBE_LABEL = {"logistic": "logistic", "hinge": "hinge", "diffmean": "diffMean"}
# Vietnamese names of the two representations, as used in the paper's tables
POOLING_LABEL = {"last_token": "token cuối", "mean_token": "trung bình token"}
AUROC_LAYERS = (0, 6, 12, 18, 24, 30, 36)  # fixed rule; the figure shows every layer
LATEX_TABLES = Path("report/paper/tables")


def _records(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def _mid_peak(records: list[dict], probe: str) -> dict | None:
    rows = [r for r in records if r.get("probe") == probe and "auroc_test" in r]
    if not rows:
        return None
    mid = [r["auroc_test"] for r in rows if MID_LO <= r["layer"] <= MID_HI]
    peak = max(rows, key=lambda r: r["auroc_test"])
    return {
        "mid_layer_mean": round(_mean(mid), 6) if mid else None,
        "peak_layer": peak["layer"],
        "peak_auroc": round(peak["auroc_test"], 6),
        "peak_ci": [round(peak.get("ci95_lo", peak["auroc_test"]), 6), round(peak.get("ci95_hi", peak["auroc_test"]), 6)],
    }


def _split_pooling_fit(stem: str) -> tuple[str, str]:
    pooling = "mean_token" if "mean_token" in stem else "last_token"
    fit = "train" if stem.endswith("_fit-train") else "all"
    return pooling, fit


def _dataset_of(stem: str) -> str:
    """Which dataset a PCA stem belongs to; anything not prefixed SRAQ_ is RQ."""
    return "SRAQ" if stem.startswith("SRAQ_") else "RQ"


def _pooling_label(pooling: str) -> str:
    return POOLING_LABEL.get(pooling, pooling)


def _tex(path: Path, caption: str, label: str, colspec: str, header: list[str], rows: list[str], note: str = "") -> None:
    """Write one booktabs table, shaped like the paper's hand-written tables."""
    body = [
        "% Bảng do scripts/make_report_assets.py sinh ra từ các bản ghi kết quả. Không sửa tay; hãy chạy lại script.",
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        rf"\begin{{tabular}}{{{colspec}}}",
        r"\toprule",
        " & ".join(header) + r" \\",
        r"\midrule",
        *[r if r == r"\midrule" else r + r" \\" for r in rows],
        r"\bottomrule",
        r"\end{tabular}",
    ]
    if note:
        body.append(rf"\par\smallskip\parbox{{\textwidth}}{{\footnotesize {note}}}")
    body.append(r"\end{table}")
    path.parent.mkdir(parents=True, exist_ok=True)
    _write(path, "\n".join(body) + "\n")


def _ci(r: dict) -> str:
    return f"{r['auroc_test']:.3f} [{r['ci95_lo']:.3f}, {r['ci95_hi']:.3f}]"


def _latex_auroc(recs: dict, stem: str) -> None:
    """recs: {(probe, layer): record} for one PCA artifact."""
    layers = sorted({layer for _, layer in recs})
    if not layers:
        return

    def cell(probe, layer):
        r = recs.get((probe, layer))
        return "--" if r is None else _ci(r)

    rows = [f"Tầng {layer} & " + " & ".join(cell(p, layer) for p in TRAINABLE) for layer in AUROC_LAYERS if layer in layers]
    means, best_layers, best = [], [], []
    for p in TRAINABLE:
        values = [(recs[(probe, layer)]["auroc_test"], layer) for probe, layer in recs if probe == p]
        mid = [v for v, layer in values if MID_LO <= layer <= MID_HI]
        means.append(f"{_mean(mid):.3f}" if mid else "--")
        best_layer = max(values)[1] if values else None
        best_layers.append("--" if best_layer is None else str(best_layer))
        best.append("--" if best_layer is None else _ci(recs[(p, best_layer)]))
    # Short row labels and a legend in the note: the full Vietnamese wording overflows the text width.
    rows.append(f"TB tầng {MID_LO}--{MID_HI} & " + " & ".join(means))
    rows.append("Tầng tốt nhất & " + " & ".join(best_layers))
    rows.append("AUROC tốt nhất & " + " & ".join(best))

    pooling, fit = _split_pooling_fit(stem)
    any_rec = next(iter(recs.values()))
    n_test = any_rec.get("n_pos_test")
    n_test = f", $n = {n_test + any_rec.get('n_neg_test', 0)}$" if n_test is not None else ""
    _tex(
        LATEX_TABLES / "tab_auroc.tex",
        rf"AUROC trên tập test theo tầng, kèm khoảng tin cậy 95\% Hanley--McNeil. Biểu diễn {_pooling_label(pooling)}, "
        rf"PCA fit trên {'riêng các dòng train' if fit == 'train' else 'toàn bộ dữ liệu'}{n_test}.",
        "tab:auroc",
        "lccc",
        ["", "logistic", "hinge", "diffMean"],
        rows,
        note=rf"TB tầng {MID_LO}--{MID_HI}: AUROC trung bình trên các tầng {MID_LO}--{MID_HI}. Tầng tốt nhất được chọn trên tập test nên khoảng tin cậy của nó lạc quan.",
    )


def _latex_alignment(numbers: dict) -> None:
    groups = []
    for stem, entry in numbers.get("alignment", {}).items():
        if not stem.endswith("_fit-all") or _dataset_of(stem) != "RQ":
            continue
        pooling, _ = _split_pooling_fit(stem)
        groups.append((pooling, [(pair, entry[pair]) for pair in PAIRS if pair in entry]))
    groups.sort(key=lambda g: g[0] != "last_token")
    if not any(rows for _, rows in groups):
        return

    def cell(entry, key):
        return "--" if key not in entry else f"{entry[key]:.3f}"

    rows = []
    for i, (pooling, pairs) in enumerate(groups):
        if i:
            rows.append(r"\midrule")
        for j, (pair, e) in enumerate(pairs):
            a, b = pair.split("+")
            rows.append(" & ".join([
                _pooling_label(pooling) if j == 0 else "",
                f"{PROBE_LABEL[a]} + {PROBE_LABEL[b]}",
                cell(e, "cosine_mean"), cell(e, "cosine_min"), cell(e, "spearman_mean"),
                cell(e, "jaccard_top_mean"), cell(e, "jaccard_bottom_mean"),
            ]))
    _tex(
        LATEX_TABLES / "tab_alignment.tex",
        r"Mức thẳng hàng giữa các probe, trung bình theo tầng. PCA fit trên toàn bộ dữ liệu.",
        "tab:alignment",
        "llccccc",
        ["Biểu diễn", "Cặp probe", "Cos.", "Cos. min", r"$\rho$", r"$J$ cao", r"$J$ thấp"],
        rows,
        note=rf"Cos.: cosine trung bình giữa hướng hai probe; Cos. min: giá trị nhỏ nhất theo tầng; $\rho$: Spearman giữa điểm của hai probe trên tập test; $J$ cao và $J$ thấp: Jaccard của 20\% ví dụ xếp cao nhất và thấp nhất.",
    )


def _latex_robustness(
    numbers: dict, primary: str, *, filename: str = "tab_robustness.tex",
    caption: str = "Các phép kiểm định độ chắc chắn trên tập test.", label: str = "tab:robustness",
) -> None:
    rows = []
    # the fit-split comparison exists for RQ only (SRAQ is run with PCA fitted on all rows)
    fit = None if _dataset_of(primary) == "SRAQ" else numbers.get("fit_split", {}).get(_split_pooling_fit(primary)[0])
    if fit:
        def pair(probe, key):
            return "--" if probe not in fit or fit[probe].get(key) is None else f"{fit[probe][key]:.3f}"

        rows.append(
            "PCA chỉ fit trên các dòng train & AUROC trung bình vùng giữa, fit trên toàn bộ dữ liệu / riêng các dòng train: "
            + ", ".join(f"{PROBE_LABEL[p]} {pair(p, 'mid_layer_mean_fit_all')} / {pair(p, 'mid_layer_mean_fit_train')}" for p in TRAINABLE if p in fit)
            + "; thay đổi lớn nhất tại một tầng: "
            + ", ".join(f"{PROBE_LABEL[p]} {fit[p]['max_layer_delta']:.3f}" for p in TRAINABLE if p in fit)
        )

    nc = numbers.get("negative_control", {}).get(primary)
    if nc:
        rows.append(
            "Đối chứng xáo trộn nhãn & probe logistic huấn luyện lại trên nhãn train bị xáo trộn rồi chấm trên nhãn test "
            f"thật: AUROC test nhỏ nhất / trung bình / lớn nhất = {nc['min']:.3f} / {nc['mean']:.3f} / {nc['max']:.3f} trên {nc['layers']} tầng"
        )
        if "real_above_null_q975_layers" in nc:
            rows.append(
                "Các hướng ngẫu nhiên & "
                rf"95\% trong đó đạt AUROC từ {nc['null_q025_range'][0]:.3f} đến {nc['null_q975_range'][1]:.3f}; probe logistic "
                f"thật vượt phân vị 97.5 ở {nc['real_above_null_q975_layers']} trên {nc['layers']} tầng"
            )

    lp = numbers.get("length_proxy", {}).get(primary)
    if lp and lp.get("word_count_only_auroc") is not None:
        rows.append(f"Chỉ dùng độ dài & số từ làm điểm: AUROC test {lp['word_count_only_auroc']:.3f}")
        terciles = {b["bucket"]: b["auroc"] for b in lp["bucketed_auroc"] if b.get("probe") == "logistic" and b["auroc"] is not None}
        if terciles:
            rows.append("Probe logistic trong từng nhóm độ dài & ngắn / trung bình / dài: " + " / ".join(f"{terciles[b]:.3f}" for b in sorted(terciles)))

    ss = numbers.get("seed_stability", {}).get(primary)
    if ss:
        mids = ss.get("mid_layer_mean_per_seed", {})

        def seq(probe):
            values = mids.get(probe)
            return "--" if not values else " / ".join("--" if v is None else f"{v:.3f}" for v in values)

        rows.append(
            f"Seed {', '.join(str(s) for s in ss['seeds'])} & AUROC trung bình vùng giữa: logistic {seq('logistic')}; hinge {seq('hinge')}"
        )
        probe, layer = ss["max_std_at"]
        rows.append(
            f"Biến thiên theo seed & độ lệch chuẩn theo tầng tới {ss['max_std']:.3f} ({PROBE_LABEL[probe]}, tầng {layer}), "
            rf"trung bình {ss['mean_std']:.3f}; khoảng tin cậy 95\% trung bình rộng {ss['mean_hm_ci_width']:.3f}"
        )

    if rows:
        _tex(LATEX_TABLES / filename, caption, label, "p{3.5cm}p{7.7cm}", ["Phép kiểm", "Kết quả"], rows)


def _latex_sraq(numbers: dict, auroc_records: dict) -> None:
    """SRAQ in-dataset: AUROC and agreement with diffMean per representation."""
    stems = numbers.get("sraq", {}).get("stems", {})
    if not stems:
        return
    recs = auroc_records.get(stems.get("last_token", ""), {})
    n_test = next(iter(recs.values())).get("n_pos_test") if recs else None
    n_test = f" ($n = {n_test + next(iter(recs.values())).get('n_neg_test', 0)}$)" if n_test is not None else ""
    lp = numbers.get("length_proxy", {}).get(stems.get("last_token", ""), {})
    rows = []
    for pooling in ("last_token", "mean_token"):
        stem = stems.get(pooling)
        if stem is None:
            continue
        if rows:
            rows.append(r"\midrule")
        align = numbers.get("alignment", {}).get(stem, {})
        for probe in TRAINABLE:
            s = numbers["auroc"].get(stem, {}).get(probe)
            if not s:
                continue
            pair = align.get(f"{probe}+diffmean") or align.get(f"diffmean+{probe}") or {}
            rows.append(" & ".join([
                _pooling_label(pooling),
                PROBE_LABEL[probe],
                "--" if s["mid_layer_mean"] is None else f"{s['mid_layer_mean']:.3f}",
                f"{s['peak_layer']} ({s['peak_auroc']:.3f} [{s['peak_ci'][0]:.3f}, {s['peak_ci'][1]:.3f}])",
                "--" if probe == "diffmean" or "cosine_mean" not in pair else f"{pair['cosine_mean']:.3f}",
                "--" if probe == "diffmean" or "spearman_mean" not in pair else f"{pair['spearman_mean']:.3f}",
            ]))
    if not rows:
        return
    note = (
        rf"TB tầng 13--25: AUROC trung bình trên các tầng 13--25. Tầng tốt nhất: số tầng và AUROC [khoảng tin cậy 95\%], "
        r"chọn trên tập test nên khoảng tin cậy lạc quan. "
        r"Cos. và $\rho$: cosine giữa hướng và Spearman giữa điểm với diffMean trên tập test, trung bình trên mọi tầng."
    )
    if lp.get("word_count_only_auroc") is not None:
        note += rf" Riêng số từ đạt AUROC {lp['word_count_only_auroc']:.3f}."
    _tex(
        LATEX_TABLES / "tab_sraq.tex",
        rf"SRAQ, trong cùng bộ dữ liệu: AUROC test và mức thẳng hàng với probe diffMean{n_test}, PCA fit trên toàn bộ dữ liệu.",
        "tab:sraq",
        "llcccc",
        ["Biểu diễn", "Probe", "TB tầng 13--25", "Tầng tốt nhất", "Cos.", r"$\rho$"],
        rows,
        note=note,
    )


def _latex_transfer(numbers: dict) -> None:
    """Cross-dataset transfer, both directions, mean over the mid layers."""
    # keys are the file stems minus "transfer_": RQ_to_SRAQ_<pooling>, sorted RQ -> SRAQ first
    transfer = numbers.get("transfer", {})
    rows = []
    for e in transfer.values():
        if rows:
            rows.append(r"\midrule")
        for probe in TRAINABLE:
            p = e["probes"].get(probe)
            if not p:
                continue
            rows.append(" & ".join([
                rf"{e['source']} $\rightarrow$ {e['target']}",
                PROBE_LABEL[probe],
                f"{p['mid_layer_mean_transfer']:.3f}",
                f"{p['mid_layer_mean_native']:.3f}",
                f"{p['mid_layer_mean_delta']:+.3f}",
                f"{p['cosine_mean']:.3f}",
                f"{p['spearman_mid_layer_mean']:.3f}",
                f"{p['jaccard_top_mid_layer_mean']:.3f}",
                f"{p['jaccard_bottom_mid_layer_mean']:.3f}",
            ]))
    if not rows:
        return
    # word-count-only AUROC on each target test split, target by target
    baselines = ", ".join(
        f"{e['target']} {e['length_baseline_auroc']:.3f}"
        for e in transfer.values() if e.get("length_baseline_auroc") is not None
    )
    note = (
        r"Chuyển: probe của bộ nguồn, ánh xạ ngược về không gian gốc, chấm trên tập test của bộ đích; "
        r"không gì được fit trên dữ liệu của bộ đích. Đích: probe riêng của bộ đích; $\Delta$ = chuyển trừ đích. "
        r"Cos.: cosine giữa hướng của hai probe; $\rho$ và $J$: so điểm chuyển giao với điểm của probe bộ đích "
        r"($J$: Jaccard của 20\% xếp cao nhất và thấp nhất). Các cột là trung bình trên tầng 13--25; cosine trên mọi tầng."
    )
    if baselines:
        note += rf" Riêng số từ đạt AUROC {baselines}."
    _tex(
        LATEX_TABLES / "tab_transfer.tex",
        r"Chuyển giao hướng của probe giữa hai bộ dữ liệu, biểu diễn token cuối.",
        "tab:transfer",
        "llccccccc",
        ["Hướng", "Probe", "Chuyển", "Đích", r"$\Delta$", "Cos.", r"$\rho$", r"$J$ cao", r"$J$ thấp"],
        rows,
        note=note,
    )


def _latex_errors(numbers: dict) -> None:
    items = list(numbers.get("robustness", {}).items())
    if not items:
        return
    key, entry = items[0]
    layer = key.rsplit("_L", 1)[1] if "_L" in key else "?"
    rows = []
    for p in TRAINABLE:
        if p in entry:
            c = entry[p]
            rows.append(f"{PROBE_LABEL[p]} & {c['tp']} & {c['fp']} & {c['fn']} & {c['tn']} & {(c['tp'] + c['tn']) / entry['n']:.3f}")
    if "agreement" in entry:
        agreed = "; ".join(f"{' + '.join(PROBE_LABEL[q] for q in pair.split('+'))} {value:.3f}" for pair, value in entry["agreement"].items())
        rows.append(rf"\multicolumn{{6}}{{p{{7.7cm}}}}{{Mức đồng thuận trong dự đoán trên tập test: {agreed}.}}")
    _tex(
        LATEX_TABLES / "tab_errors.tex",
        rf"Dự đoán trên tập test tại tầng {layer} với ngưỡng 0 ($n = {entry['n']}$ ví dụ).",
        "tab:errors",
        "lccccc",
        ["Probe", "TP", "FP", "FN", "TN", "Độ chính xác"],
        rows,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metrics-dir", default="outputs/metrics")
    ap.add_argument("--figures-dir", default="outputs/figures")
    ap.add_argument("--csv", default="data/raw/RQ.csv")
    ap.add_argument("--sraq-csv", default="data/raw/sraq/SRAQ_paragraph.csv")
    ap.add_argument("--out-dir", default="report/assets")
    args = ap.parse_args(argv)

    metrics, figures, out = Path(args.metrics_dir), Path(args.figures_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    numbers: dict = {}

    # ---------- dataset ----------
    ds = load_dataset(args.csv)
    numbers["dataset"] = {"sha256": ds.sha256, "n_rows": ds.n_rows, "counts": ds.counts()}
    lines = ["| split | total | rhetorical | informational |", "|---|---|---|---|"]
    for split, c in ds.counts().items():
        lines.append(f"| {split} | {c['total']} | {c['rhetorical']} | {c['informational']} |")
    lines.append(f"\nCanonical sha256: `{ds.sha256}`")
    _write(out / "dataset_stats.md", "\n".join(lines) + "\n")
    if Path(args.sraq_csv).is_file():  # Tier 3 second dataset; optional
        ds2 = load_dataset(args.sraq_csv, text_column="paragraph")
        numbers["dataset_sraq"] = {"sha256": ds2.sha256, "n_rows": ds2.n_rows, "counts": ds2.counts()}
        lines = ["| split | total | rhetorical | informational |", "|---|---|---|---|"]
        for split, c in ds2.counts().items():
            lines.append(f"| {split} | {c['total']} | {c['rhetorical']} | {c['informational']} |")
        lines.append(f"\nsha256: `{ds2.sha256}`")
        _write(out / "dataset_stats_sraq.md", "\n".join(lines) + "\n")

    # ---------- AUROC per stem ----------
    auroc_paths = sorted(p for p in metrics.glob("auroc_*.jsonl") if not p.stem.endswith("_shuffled"))
    numbers["auroc"] = {}
    auroc_records: dict[str, dict] = {}
    comparison_rows = []
    for p in auroc_paths:
        stem = p.stem.removeprefix("auroc_")
        records = _records(p)
        auroc_records[stem] = {(r["probe"], r["layer"]): r for r in records}
        per_probe = {probe: _mid_peak(records, probe) for probe in TRAINABLE}
        numbers["auroc"][stem] = per_probe
        table = metrics / f"auroc_table_{stem}.md"
        if table.is_file():
            shutil.copy(table, out / table.name)
        pooling, fit = _split_pooling_fit(stem)
        for probe in TRAINABLE:
            s = per_probe[probe]
            if s:
                comparison_rows.append((_dataset_of(stem), pooling, fit, probe, s["mid_layer_mean"], s["peak_layer"], s["peak_auroc"]))

        shuffled = metrics / f"auroc_{stem}_shuffled.jsonl"
        if shuffled.is_file():
            srecs = [r for r in _records(shuffled) if "auroc_test" in r]
            aucs = [r["auroc_test"] for r in srecs]
            entry = {"min": round(min(aucs), 6), "mean": round(_mean(aucs), 6), "max": round(max(aucs), 6), "layers": len(aucs)}
            nulls = [r["random_direction_null"] for r in srecs if r.get("random_direction_null")]
            if nulls:
                entry["null_directions_per_layer"] = nulls[0]["n"]
                entry["null_q025_range"] = [round(min(n["q025"] for n in nulls), 6), round(max(n["q025"] for n in nulls), 6)]
                entry["null_q975_range"] = [round(min(n["q975"] for n in nulls), 6), round(max(n["q975"] for n in nulls), 6)]
                entry["real_above_null_q975_layers"] = sum(1 for r in srecs if r.get("real_above_null_q975"))
                entry["real_not_above_null_layers"] = [r["layer"] for r in srecs if r.get("real_above_null_q975") is False]
            numbers.setdefault("negative_control", {})[stem] = entry

    # ---------- probe comparison (RQ2) ----------
    lines = ["| dataset | pooling | fit | probe | mid-layer mean | peak layer | peak AUROC |", "|---|---|---|---|---|---|---|"]
    for dataset, pooling, fit, probe, mid, peak_l, peak in comparison_rows:
        lines.append(f"| {dataset} | {pooling} | {fit} | {probe} | {'—' if mid is None else f'{mid:.3f}'} | {peak_l} | {peak:.3f} |")
    _write(out / "probe_comparison.md", "\n".join(lines) + "\n")

    # ---------- PCA fit split and pooling comparisons (RQ only; SRAQ has its own block) ----------
    by_pooling: dict[str, dict[str, dict]] = defaultdict(dict)
    stems: dict[tuple[str, str], str] = {}
    for stem, per_probe in numbers["auroc"].items():
        if _dataset_of(stem) != "RQ":
            continue
        pooling, fit = _split_pooling_fit(stem)
        by_pooling[pooling][fit] = per_probe
        stems[(pooling, fit)] = stem
    numbers["fit_split"] = {}
    for pooling, fits in by_pooling.items():
        if "all" not in fits or "train" not in fits:
            continue
        all_recs, train_recs = auroc_records[stems[(pooling, "all")]], auroc_records[stems[(pooling, "train")]]
        per_probe = {}
        for probe in TRAINABLE:
            if not (fits["all"].get(probe) and fits["train"].get(probe)):
                continue
            deltas = sorted(
                ((abs(all_recs[k]["auroc_test"] - train_recs[k]["auroc_test"]), k[1]) for k in all_recs if k[0] == probe and k in train_recs),
                reverse=True,
            )
            per_probe[probe] = {
                "mid_layer_mean_fit_all": fits["all"][probe]["mid_layer_mean"],
                "mid_layer_mean_fit_train": fits["train"][probe]["mid_layer_mean"],
                "max_layer_delta": round(deltas[0][0], 6),
                "max_layer_delta_at": deltas[0][1],
                "median_layer_delta": round(statistics.median(d for d, _ in deltas), 6),
                "layers": len(deltas),
            }
        numbers["fit_split"][pooling] = per_probe
    if "last_token" in by_pooling and "mean_token" in by_pooling:
        deltas = {}
        for probe in TRAINABLE:
            a = by_pooling["last_token"]["all"].get(probe)
            b = by_pooling["mean_token"]["all"].get(probe)
            if a and b:
                deltas[probe] = round(b["mid_layer_mean"] - a["mid_layer_mean"], 6)
        numbers["mean_vs_last_mid_layer_delta"] = deltas

    # ---------- SRAQ (Tier 3): derived numbers of the second dataset ----------
    sraq_stems = {
        _split_pooling_fit(stem)[0]: stem
        for stem in numbers["auroc"]
        if _dataset_of(stem) == "SRAQ" and _split_pooling_fit(stem)[1] == "all"
    }
    numbers["sraq"] = {"stems": sraq_stems}
    for pooling, stem in sraq_stems.items():
        by = {(probe, layer): r["auroc_test"] for (probe, layer), r in auroc_records[stem].items()}
        entry = {}
        for probe in TRAINABLE:
            values = [v for (p, _), v in by.items() if p == probe]
            if not values:
                continue
            e = {"layers_below_half": sum(1 for v in values if v < 0.5), "layer0_auroc": by.get((probe, 0))}
            if probe != "diffmean":
                compared = [l for l in range(max(layer for _, layer in by) + 1) if (probe, l) in by and ("diffmean", l) in by]
                e["layers_above_diffmean"] = sum(1 for l in compared if by[(probe, l)] > by[("diffmean", l)])
                e["layers_compared"] = len(compared)
            entry[probe] = e
        numbers["sraq"][pooling] = entry
    if "last_token" in sraq_stems and "mean_token" in sraq_stems:
        deltas = {}
        for probe in TRAINABLE:
            a = numbers["auroc"][sraq_stems["last_token"]].get(probe)
            b = numbers["auroc"][sraq_stems["mean_token"]].get(probe)
            if a and b and a["mid_layer_mean"] is not None and b["mid_layer_mean"] is not None:
                deltas[probe] = round(b["mid_layer_mean"] - a["mid_layer_mean"], 6)
        numbers["sraq"]["mean_vs_last_mid_layer_delta"] = deltas

    # ---------- alignment ----------
    numbers["alignment"] = {}
    for p in sorted(metrics.glob("alignment_*.jsonl")):
        stem = p.stem.removeprefix("alignment_")
        pairs: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
        mapback = []
        for r in _records(p):
            if "cosine" in r:
                for key, field in (("cos", "cosine"), ("rho", "spearman"), ("jtop", "jaccard_top"), ("jbot", "jaccard_bottom")):
                    if field in r:
                        pairs[r["pair"]][key].append(r[field])
            elif "auroc_pca" in r:
                mapback.append(abs(r["auroc_pca"] - r["auroc_original"]))
        entry = {}
        for pair, v in pairs.items():
            e = {}
            if v["cos"]:
                e |= {"cosine_mean": round(_mean(v["cos"]), 6), "cosine_min": round(min(v["cos"]), 6), "cosine_max": round(max(v["cos"]), 6)}
            if v["rho"]:
                e |= {"spearman_mean": round(_mean(v["rho"]), 6), "spearman_min": round(min(v["rho"]), 6)}
            if v["jtop"]:
                e["jaccard_top_mean"] = round(_mean(v["jtop"]), 6)
            if v["jbot"]:
                e["jaccard_bottom_mean"] = round(_mean(v["jbot"]), 6)
            entry[pair] = e
        if mapback:
            entry["mapback_max_abs_auroc_delta"] = round(max(mapback), 5)
        numbers["alignment"][stem] = entry
        table = metrics / f"alignment_table_{stem}.md"
        if table.is_file():
            shutil.copy(table, out / table.name)

    # ---------- robustness ----------
    numbers["robustness"] = {}
    for p in sorted(metrics.glob("errors_*.csv")):
        with open(p, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        probes = [c.removesuffix("_pred") for c in rows[0] if c.endswith("_pred")]
        entry = {"n": len(rows)}
        for probe in probes:
            entry[probe] = {
                name: sum(1 for r in rows if r["label"] == str(y) and r[f"{probe}_pred"] == str(pred))
                for name, y, pred in (("tp", 1, 1), ("fp", 0, 1), ("fn", 1, 0), ("tn", 0, 0))
            }
        entry["agreement"] = {
            f"{probes[i]}+{probes[j]}": round(sum(1 for r in rows if r[f"{probes[i]}_pred"] == r[f"{probes[j]}_pred"]) / len(rows), 6)
            for i in range(len(probes)) for j in range(i + 1, len(probes))
        }
        numbers["robustness"][p.stem.removeprefix("errors_")] = entry
    for p in sorted(metrics.glob("lengthproxy_*.jsonl")):
        recs = _records(p)
        baseline = next((r for r in recs if r.get("probe") == "word_count"), None)
        rhos: dict[str, list] = defaultdict(list)
        for r in recs:
            if "spearman_length" in r:
                rhos[r["probe"]].append((abs(r["spearman_length"]), r["layer"]))
        numbers.setdefault("length_proxy", {})[p.stem.removeprefix("lengthproxy_")] = {
            "word_count_only_auroc": None if baseline is None else round(baseline["auroc_test"], 6),
            "bucketed_auroc": [
                {"probe": r["probe"], "bucket": r["bucket"], "n": r["n"], "word_range": r["word_range"],
                 "auroc": None if r["auroc_test"] is None else round(r["auroc_test"], 6)}
                for r in recs if "bucket" in r
            ],
            "abs_spearman_length": {
                probe: {
                    "mean": round(_mean(x for x, _ in v), 6), "max": round(max(x for x, _ in v), 6),
                    "max_layer": max(v)[1], "layers": len(v),
                    "mid_mean": round(_mean(x for x, layer in v if MID_LO <= layer <= MID_HI), 6)
                    if any(MID_LO <= layer <= MID_HI for _, layer in v) else None,
                }
                for probe, v in rhos.items()
            },
        }
    for p in sorted(metrics.glob("seedstability_*.jsonl")):
        recs = _records(p)
        seeds = recs[0]["seeds"]
        by_probe: dict[str, list] = defaultdict(list)
        for r in recs:
            by_probe[r["probe"]].append(r)
        mids = {}
        for probe, rows in by_probe.items():
            mids[probe] = [
                round(_mean(r["auroc_per_seed"][i] for r in rows if MID_LO <= r["layer"] <= MID_HI), 6)
                if any(MID_LO <= r["layer"] <= MID_HI for r in rows) else None
                for i in range(len(seeds))
            ]
        worst = max(recs, key=lambda r: r["std"])
        numbers.setdefault("seed_stability", {})[p.stem.removeprefix("seedstability_")] = {
            "seeds": seeds,
            "max_std": round(worst["std"], 6),
            "max_std_at": [worst["probe"], worst["layer"]],
            "mean_std": round(_mean(r["std"] for r in recs), 6),
            "mean_hm_ci_width": round(_mean(r["hm_ci_width_canonical"] for r in recs), 6),
            "mid_layer_mean_per_seed": mids,
        }

    # ---------- cross-dataset transfer (Tier 3) ----------
    numbers["transfer"] = {}
    for p in sorted(metrics.glob("transfer_*.jsonl")):
        recs = _records(p)
        meta = recs[0].get("meta", {})
        entry = {
            "source": meta.get("source_dataset"),
            "target": meta.get("target_dataset"),
            "n_test": meta.get("n_test"),
            "n_pos_test": meta.get("n_pos_test"),
            "length_baseline_auroc": None if meta.get("length_baseline_auroc") is None else round(meta["length_baseline_auroc"], 6),
            "probes": {},
        }
        for probe in TRAINABLE:
            rows = sorted((r for r in recs if r.get("probe") == probe), key=lambda r: r["layer"])
            if not rows:
                continue
            band = [r for r in rows if MID_LO <= r["layer"] <= MID_HI] or rows
            terciles = [t for r in band for t in r.get("auroc_length_tercile", []) if t is not None]
            peak = max(rows, key=lambda r: r["auroc_transfer"])
            entry["probes"][probe] = {
                "layers": len(rows),
                "mid_layer_mean_transfer": round(_mean(r["auroc_transfer"] for r in band), 6),
                "mid_layer_mean_native": round(_mean(r["auroc_native"] for r in band), 6),
                "mid_layer_mean_delta": round(_mean(r["delta"] for r in band), 6),
                "mean_transfer_all_layers": round(_mean(r["auroc_transfer"] for r in rows), 6),
                "min_transfer": round(min(r["auroc_transfer"] for r in rows), 6),
                "layers_transfer_at_least_0_7": sum(1 for r in rows if r["auroc_transfer"] >= 0.7),
                "peak_layer": peak["layer"],
                "peak_transfer": round(peak["auroc_transfer"], 6),
                "peak_ci": [round(peak["ci95_lo"], 6), round(peak["ci95_hi"], 6)],
                "cosine_mean": round(_mean(r["cosine_original"] for r in rows), 6),
                "cosine_min": round(min(r["cosine_original"] for r in rows), 6),
                "cosine_max": round(max(r["cosine_original"] for r in rows), 6),
                "cosine_mid_layer_mean": round(_mean(r["cosine_original"] for r in band), 6),
                "spearman_mid_layer_mean": round(_mean(r["spearman"] for r in band), 6),
                "jaccard_top_mid_layer_mean": round(_mean(r["jaccard_top"] for r in band), 6),
                "jaccard_bottom_mid_layer_mean": round(_mean(r["jaccard_bottom"] for r in band), 6),
                "layers_top_below_bottom": sum(1 for r in rows if r["jaccard_top"] < r["jaccard_bottom"]),
                "abs_spearman_length_mid_mean": (
                    round(_mean(abs(r["spearman_length"]) for r in band), 6) if all("spearman_length" in r for r in band) else None
                ),
                "tercile_mid_mean": round(_mean(terciles), 6) if terciles else None,
                "tercile_mid_min": round(min(terciles), 6) if terciles else None,
            }
        numbers["transfer"][p.stem.removeprefix("transfer_")] = entry

    # ---------- robustness_summary.md ----------
    lines = ["# Robustness summary (generated)\n"]
    for stem, nc in numbers.get("negative_control", {}).items():
        text = f"- Negative control ({stem}): shuffled-train-labels AUROC min/mean/max = {nc['min']}/{nc['mean']}/{nc['max']}"
        if "real_above_null_q975_layers" in nc:
            text += (
                f"; random directions: 95% range {nc['null_q025_range'][0]} to {nc['null_q975_range'][1]}; "
                f"real logistic probe above the 97.5th percentile at {nc['real_above_null_q975_layers']} of {nc['layers']} layers"
            )
        lines.append(text)
    for stem, lp in numbers.get("length_proxy", {}).items():
        lines.append(f"- Length proxy ({stem}): word-count-only AUROC {lp['word_count_only_auroc']}; max |rho| per probe {lp['abs_spearman_length']}")
    for stem, ss in numbers.get("seed_stability", {}).items():
        lines.append(
            f"- Seed stability ({stem}): seeds {ss['seeds']}, mid-layer mean per seed {ss['mid_layer_mean_per_seed']}, "
            f"across-seed std max {ss['max_std']} at {ss['max_std_at']} / mean {ss['mean_std']} vs mean HM CI width {ss['mean_hm_ci_width']}"
        )
    for stem, entry in numbers.get("robustness", {}).items():
        for probe in TRAINABLE:
            if probe in entry:
                lines.append(f"- Errors {stem} {probe}: {entry[probe]}")
        lines.append(f"- Errors {stem} agreement: {entry['agreement']}")
    _write(out / "robustness_summary.md", "\n".join(lines) + "\n")

    # ---------- comparisons already generated as md ----------
    for name in ("auroc_fit-comparison.md", "auroc_pooling-comparison.md"):
        if (metrics / name).is_file():
            shutil.copy(metrics / name, out / name)

    # ---------- figures ----------
    if figures.is_dir():
        for png in sorted(figures.glob("*.png")):
            shutil.copy(png, out / png.name)

    _write(out / "numbers.json", json.dumps(numbers, indent=2, sort_keys=True) + "\n")

    # ---------- LaTeX tables for report/paper ----------
    def _first_stem(dataset: str) -> str | None:
        return next((s for s in auroc_records if _dataset_of(s) == dataset and _split_pooling_fit(s) == ("last_token", "all")), None)

    primary = _first_stem("RQ")
    if primary is not None:
        _latex_auroc(auroc_records[primary], primary)
        _latex_robustness(numbers, primary)
    _latex_alignment(numbers)
    _latex_errors(numbers)
    if _first_stem("SRAQ") is not None:
        _latex_sraq(numbers, auroc_records)
        _latex_robustness(
            numbers,
            _first_stem("SRAQ"),
            filename="tab_sraq_robustness.tex",
            caption=r"Các phép kiểm định độ chắc chắn trên SRAQ (biểu diễn token cuối, tập test).",
            label="tab:sraq-robustness",
        )
    _latex_transfer(numbers)

    print(f"report assets written to {out} ({len(list(out.iterdir()))} files); LaTeX tables in {LATEX_TABLES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
