"""Tests for scripts/make_report_assets.py — synthetic metrics fixtures."""

import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from make_report_assets import main  # noqa: E402

N = 12
SPLITS = ["train"] * 8 + ["validation"] * 2 + ["test"] * 2


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    metrics = Path("outputs/metrics")
    metrics.mkdir(parents=True)

    with open("data_raw.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["context", "question", "label", "dataset", "id", "question_with_context", "binary_label"])
        for i in range(N):
            lab = i % 2
            w.writerow([f"c{i}", f"q{i}?", str(lab), SPLITS[i], str(i), f"text {i}", str(lab)])

    def auroc_line(layer, probe):
        return json.dumps({"layer": layer, "probe": probe, "auroc_test": 0.5 + 0.1 * layer,
                           "ci95_lo": 0.4, "ci95_hi": 0.6 + 0.1 * layer})

    with open(metrics / "auroc_synth_pca64_fit-all.jsonl", "w", encoding="utf-8") as f:
        for l in range(3):
            for p in ("logistic", "hinge", "diffmean"):
                f.write(auroc_line(l, p) + "\n")
    (metrics / "auroc_table_synth_pca64_fit-all.md").write_text("| layer | logistic |\n", encoding="utf-8")
    with open(metrics / "auroc_synth_pca64_fit-all_shuffled.jsonl", "w", encoding="utf-8") as f:
        for l in range(3):
            f.write(json.dumps({"layer": l, "probe": "logistic_shuffled", "auroc_test": 0.5 + 0.01 * l}) + "\n")
    with open(metrics / "alignment_synth_pca64_fit-all.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"layer": 0, "pair": "logistic+hinge", "cosine": 0.9,
                            "jaccard_top": 0.5, "jaccard_bottom": 0.7}) + "\n")
        f.write(json.dumps({"layer": 0, "probe": "logistic", "auroc_pca": 0.75, "auroc_original": 0.75}) + "\n")
    with open(metrics / "lengthproxy_synth_pca64_fit-all.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"probe": "word_count", "auroc_test": 0.55}) + "\n")
        f.write(json.dumps({"layer": 0, "probe": "logistic", "spearman_length": 0.2}) + "\n")
        f.write(json.dumps({"layer": 0, "probe": "logistic", "bucket": 0, "n": 2, "word_range": [3, 4], "auroc_test": 0.8}) + "\n")
    with open(metrics / "seedstability_synth_pca64_fit-all.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"layer": 0, "probe": "logistic", "seeds": [42, 1, 2],
                            "auroc_per_seed": [0.8, 0.7, 0.6], "std": 0.1, "hm_ci_width_canonical": 0.06}) + "\n")
    with open(metrics / "errors_synth_pca64_fit-all_L0.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "split", "label", "n_words", "n_chars", "logistic_score", "logistic_pred",
                    "logistic_correct", "hinge_score", "hinge_pred", "hinge_correct", "n_wrong", "probes_disagree", "text"])
        for i in range(2):
            lab = i % 2
            w.writerow([8 + i, "test", lab, 3, 10, 0.5 * (i + 1), str(lab), "1", -0.5, str(1 - lab), "0", 1 - lab, lab, f"text {8 + i}"])

    Path("outputs/figures").mkdir(parents=True)
    (Path("outputs/figures") / "fig1_auroc_synth_pca64_fit-all.png").write_bytes(b"png" * 100)
    return metrics


def test_main_generates_assets(workspace):
    rc = main(["--csv", "data_raw.csv"])
    assert rc == 0
    out = Path("report/assets")

    numbers = json.loads((out / "numbers.json").read_text(encoding="utf-8"))
    assert numbers["dataset"]["n_rows"] == N
    assert numbers["dataset"]["counts"]["train"]["total"] == 8
    a = numbers["auroc"]["synth_pca64_fit-all"]
    assert a["logistic"]["peak_layer"] == 2 and a["logistic"]["peak_auroc"] == pytest.approx(0.7, rel=1e-3)
    assert a["logistic"]["mid_layer_mean"] is None  # 3-layer fixture has no layer in the 13-25 band
    assert numbers["negative_control"]["synth_pca64_fit-all"]["mean"] == pytest.approx(0.51, rel=1e-3)
    assert numbers["alignment"]["synth_pca64_fit-all"]["logistic+hinge"]["cosine_mean"] == 0.9
    assert numbers["alignment"]["synth_pca64_fit-all"]["mapback_max_abs_auroc_delta"] == 0.0
    assert numbers["length_proxy"]["synth_pca64_fit-all"]["word_count_only_auroc"] == 0.55
    assert numbers["seed_stability"]["synth_pca64_fit-all"]["max_std"] == pytest.approx(0.1, rel=1e-3)
    errors = numbers["robustness"]["synth_pca64_fit-all_L0"]
    assert errors["logistic"] == {"tp": 1, "fp": 0, "fn": 0, "tn": 1}
    assert errors["agreement"]["logistic+hinge"] == 0.0  # fixture preds are always opposite

    for name in ("dataset_stats.md", "probe_comparison.md", "robustness_summary.md",
                 "auroc_table_synth_pca64_fit-all.md", "fig1_auroc_synth_pca64_fit-all.png"):
        assert (out / name).is_file(), name
    summary = (out / "robustness_summary.md").read_text(encoding="utf-8")
    assert "Negative control" in summary and "Seed stability" in summary and "word-count-only AUROC 0.55" in summary

    # LaTeX tables for report/paper (Vietnamese wording; the numbers are the ones checked above)
    tables = Path("report/paper/tables")
    ta = (tables / "tab_auroc.tex").read_text(encoding="utf-8")
    assert r"\label{tab:auroc}" in ta and "Tầng 0 & 0.500 [0.400, 0.600]" in ta
    assert "Tầng tốt nhất & 2 & 2 & 2" in ta and "AUROC tốt nhất & 0.700 [0.400, 0.800] & 0.700 [0.400, 0.800] & 0.700 [0.400, 0.800]" in ta
    assert "TB tầng 13--25 & -- & -- & --" in ta
    tal = (tables / "tab_alignment.tex").read_text(encoding="utf-8")
    assert r"\label{tab:alignment}" in tal and "logistic + hinge & 0.900 & 0.900 & -- & 0.500 & 0.700" in tal
    tr = (tables / "tab_robustness.tex").read_text(encoding="utf-8")
    assert r"\label{tab:robustness}" in tr and "Đối chứng xáo trộn nhãn" in tr and "0.500 / 0.510 / 0.520 trên 3 tầng" in tr
    te = (tables / "tab_errors.tex").read_text(encoding="utf-8")
    assert r"\label{tab:errors}" in te and "logistic & 1 & 0 & 0 & 1 & 1.000" in te
    for tex in (ta, tal, tr, te):
        assert tex.count(r"\begin{table}") == 1 and tex.count(r"\end{table}") == 1


@pytest.fixture
def bare_workspace(tmp_path, monkeypatch):
    """A metrics directory with no RQ records: only what a test adds itself."""
    monkeypatch.chdir(tmp_path)
    Path("outputs/metrics").mkdir(parents=True)
    with open("data_raw.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["context", "question", "label", "dataset", "id", "question_with_context", "binary_label"])
        for i in range(N):
            w.writerow([f"c{i}", f"q{i}?", str(i % 2), SPLITS[i], str(i), f"text {i}", str(i % 2)])
    return Path("outputs/metrics")


def _auroc_file(metrics: Path, stem: str, base: float, layers) -> None:
    """Three probes with identical, layer-increasing AUROC starting at `base`."""
    with open(metrics / f"auroc_{stem}.jsonl", "w", encoding="utf-8") as f:
        for layer in layers:
            for probe in ("logistic", "hinge", "diffmean"):
                f.write(json.dumps({"layer": layer, "probe": probe, "auroc_test": base + 0.02 * (layer - 12),
                                    "ci95_lo": base - 0.05, "ci95_hi": base + 0.05, "n_pos_test": 10, "n_neg_test": 10}) + "\n")


def test_sraq_and_transfer_blocks_keep_rq_numbers_separate(bare_workspace):
    metrics = bare_workspace
    layers = (12, 13, 14)  # layers 13 and 14 fall in the mid band
    _auroc_file(metrics, "RQ_x_last_token_pca64_fit-all", 0.72, layers)
    _auroc_file(metrics, "RQ_x_mean_token_pca64_fit-all", 0.62, layers)
    _auroc_file(metrics, "SRAQ_x_last_token_pca64_fit-all", 0.82, layers)
    _auroc_file(metrics, "SRAQ_x_mean_token_pca64_fit-all", 0.52, layers)
    with open(metrics / "auroc_SRAQ_x_last_token_pca64_fit-all_shuffled.jsonl", "w", encoding="utf-8") as f:
        for layer in layers:
            f.write(json.dumps({"layer": layer, "probe": "logistic_shuffled", "auroc_test": 0.5, "real_above_null_q975": True,
                                "random_direction_null": {"n": 10, "q025": 0.3, "q975": 0.7}}) + "\n")
    for stem, cosine in (("RQ_x_last_token_pca64_fit-all", 0.9), ("SRAQ_x_last_token_pca64_fit-all", 0.5)):
        with open(metrics / f"alignment_{stem}.jsonl", "w", encoding="utf-8") as f:
            for layer in layers:
                for pair in ("logistic+hinge", "logistic+diffmean", "hinge+diffmean"):
                    f.write(json.dumps({"layer": layer, "pair": pair, "cosine": cosine, "spearman": 0.6,
                                        "jaccard_top": 0.3, "jaccard_bottom": 0.5}) + "\n")
    with open(metrics / "lengthproxy_SRAQ_x_last_token_pca64_fit-all.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"probe": "word_count", "auroc_test": 0.676}) + "\n")
        for bucket, value in enumerate((0.7, 0.75, 0.8)):
            f.write(json.dumps({"layer": 13, "probe": "logistic", "bucket": bucket, "n": 4, "word_range": [1, 9],
                                "auroc_test": value}) + "\n")
    with open(metrics / "transfer_RQ_to_SRAQ_last_token.jsonl", "w", encoding="utf-8") as f:
        for layer in layers:
            for probe in ("logistic", "hinge", "diffmean"):
                f.write(json.dumps({"layer": layer, "probe": probe, "auroc_transfer": 0.7, "ci95_lo": 0.6, "ci95_hi": 0.8,
                                    "auroc_native": 0.8, "delta": -0.1, "spearman": 0.5, "spearman_ci_lo": 0.4,
                                    "spearman_ci_hi": 0.6, "jaccard_top": 0.2, "jaccard_bottom": 0.4,
                                    "cosine_original": 0.3, "spearman_length": 0.1, "auroc_length_tercile": [0.6, 0.7, 0.8],
                                    "meta": {"source_dataset": "RQ", "target_dataset": "SRAQ", "n_test": 20, "n_pos_test": 10,
                                             "length_baseline_auroc": 0.676}}) + "\n")

    assert main(["--csv", "data_raw.csv"]) == 0
    numbers = json.loads(Path("report/assets/numbers.json").read_text(encoding="utf-8"))

    # RQ-only derived numbers never read an SRAQ stem, and SRAQ has its own block
    assert numbers["mean_vs_last_mid_layer_delta"] == {"logistic": -0.10, "hinge": -0.10, "diffmean": -0.10}
    sraq = numbers["sraq"]
    assert sraq["stems"] == {"last_token": "SRAQ_x_last_token_pca64_fit-all", "mean_token": "SRAQ_x_mean_token_pca64_fit-all"}
    assert sraq["mean_vs_last_mid_layer_delta"] == {"logistic": -0.30, "hinge": -0.30, "diffmean": -0.30}
    assert sraq["last_token"]["logistic"]["layers_above_diffmean"] == 0  # the fixture's probes are identical
    tr = numbers["transfer"]["RQ_to_SRAQ_last_token"]["probes"]["logistic"]
    assert tr["mid_layer_mean_transfer"] == 0.7 and tr["mid_layer_mean_delta"] == -0.1 and tr["cosine_mean"] == 0.3
    assert tr["tercile_mid_mean"] == pytest.approx(0.7, abs=1e-4) and tr["abs_spearman_length_mid_mean"] == 0.1

    tables = Path("report/paper/tables")
    tal = (tables / "tab_alignment.tex").read_text(encoding="utf-8")
    assert tal.count(" & 0.900 & 0.900 & 0.600 & 0.300 & 0.500") == 3 and " & 0.500 & 0.500 & 0.600" not in tal  # RQ rows only
    ts = (tables / "tab_sraq.tex").read_text(encoding="utf-8")
    assert r"\label{tab:sraq}" in ts and "$n = 20$" in ts
    assert "token cuối & logistic & 0.850 & 14 (0.860 [0.770, 0.870]) & 0.500 & 0.600" in ts
    assert "trung bình token & diffMean & 0.550 & 14 (0.560 [0.470, 0.570]) & -- & --" in ts
    tsr = (tables / "tab_sraq_robustness.tex").read_text(encoding="utf-8")
    assert r"\label{tab:sraq-robustness}" in tsr and "0.500 / 0.500 / 0.500 trên 3 tầng" in tsr
    assert "ngắn / trung bình / dài: 0.700 / 0.750 / 0.800" in tsr and "PCA chỉ fit trên các dòng train" not in tsr
    tt = (tables / "tab_transfer.tex").read_text(encoding="utf-8")
    assert r"\label{tab:transfer}" in tt
    assert "RQ $\\rightarrow$ SRAQ & logistic & 0.700 & 0.800 & -0.100 & 0.300 & 0.500 & 0.200 & 0.400" in tt
    assert "Riêng số từ đạt AUROC SRAQ 0.676." in tt
