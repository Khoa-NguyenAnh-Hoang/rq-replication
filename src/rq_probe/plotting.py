"""Figures (Phase 6+): Fig-1-style layer-wise AUROC plot (paper §3.4 / Fig. 1)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe: figures are written to disk, never shown
import matplotlib.pyplot as plt

PROBE_STYLES = {
    "logistic": {"color": "tab:blue", "label": "logistic"},
    "hinge": {"color": "tab:orange", "label": "hinge"},
    "diffmean": {"color": "tab:green", "label": "diffMean"},
}

PAIR_STYLES = {
    "logistic+hinge": {"color": "tab:blue"},
    "logistic+diffmean": {"color": "tab:orange"},
    "hinge+diffmean": {"color": "tab:green"},
}


def read_auroc_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def figure_title(cfg, n_components: int, panel: str) -> str:
    """Title naming the dataset, model and PCA size behind an artifact.

    `panel` is "auroc" (fig1) or "alignment" (fig2).
    """
    model_short = cfg.model.checkpoint.split("/")[-1]
    scope = f"{cfg.dataset.name}, {model_short}, PCA-{n_components}"
    if panel == "auroc":
        return f"Layer-wise rhetorical-question decodability ({scope})"
    return f"Probe direction alignment across layers ({scope})"


def fig1_auroc(jsonl_path: str | Path, out_path: str | Path, title: str | None = None) -> Path:
    """Layer-wise test AUROC per probe with Hanley–McNeil 95% CI bands."""
    records = [r for r in read_auroc_jsonl(jsonl_path) if "auroc_test" in r]
    probes = list(dict.fromkeys(r["probe"] for r in records))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for probe in probes:
        rows = sorted((r for r in records if r["probe"] == probe), key=lambda r: r["layer"])
        style = PROBE_STYLES.get(probe, {"color": None, "label": probe})
        layers = [r["layer"] for r in rows]
        auc = [r["auroc_test"] for r in rows]
        lo = [r.get("ci95_lo", r["auroc_test"]) for r in rows]
        hi = [r.get("ci95_hi", r["auroc_test"]) for r in rows]
        ax.plot(layers, auc, marker=".", ms=4, color=style["color"], label=style["label"])
        ax.fill_between(layers, lo, hi, alpha=0.15, color=style["color"])
    ax.axhline(0.5, color="gray", lw=0.8, ls="--")
    ax.set_xlabel("layer (0 = embedding output, 36 = last)")
    ax.set_ylabel("test AUROC")
    ax.set_ylim(0.45, 1.0)
    ax.set_title(title or "Layer-wise rhetorical-question decodability (RQ, Qwen3-4B, PCA-64)")
    ax.legend(loc="lower right")
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def fig2_alignment(jsonl_path: str | Path, out_path: str | Path, title: str | None = None) -> Path:
    """Fig-2-style panel: per-layer direction cosine between probe pairs."""
    records = [r for r in read_auroc_jsonl(jsonl_path) if "cosine" in r]
    pairs = list(dict.fromkeys(r["pair"] for r in records))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for pair in pairs:
        rows = sorted((r for r in records if r["pair"] == pair), key=lambda r: r["layer"])
        style = PAIR_STYLES.get(pair, {"color": None})
        ax.plot([r["layer"] for r in rows], [r["cosine"] for r in rows],
                marker=".", ms=4, color=style["color"], label=pair.replace("+", " + ").replace("diffmean", "diffMean"))
    ax.axhline(0.0, color="gray", lw=0.8, ls="--")
    ax.set_xlabel("layer (0 = embedding output, 36 = last)")
    ax.set_ylabel("direction cosine")
    ax.set_ylim(-1.05, 1.05)
    ax.set_title(title or "Probe direction alignment across layers (RQ, Qwen3-4B, PCA-64)")
    ax.legend(loc="lower right")
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def fig3_transfer(jsonl_path: str | Path, out_path: str | Path, title: str | None = None) -> Path:
    """Fig-3-style panel for one transfer direction: AUROC of the transferred probe against
    the target's own probe (top), and the agreement between their rankings (Spearman,
    top/bottom-20% Jaccard)."""
    records = [r for r in read_auroc_jsonl(jsonl_path) if "auroc_transfer" in r]
    probes = list(dict.fromkeys(r["probe"] for r in records))
    last_layer = max(r["layer"] for r in records)

    fig, axes = plt.subplots(3, 1, figsize=(7, 9.5), sharex=True)
    for probe in probes:
        rows = sorted((r for r in records if r["probe"] == probe), key=lambda r: r["layer"])
        style = PROBE_STYLES.get(probe, {"color": None, "label": probe})
        layers = [r["layer"] for r in rows]
        axes[0].plot(layers, [r["auroc_native"] for r in rows], color=style["color"], marker=".", ms=4,
                     label=f"{style['label']}, learned on target")
        axes[0].plot(layers, [r["auroc_transfer"] for r in rows], color=style["color"], ls="--", marker=".", ms=4,
                     label=f"{style['label']}, transferred")
        axes[0].fill_between(layers, [r["ci95_lo"] for r in rows], [r["ci95_hi"] for r in rows], alpha=0.12, color=style["color"])
        axes[1].plot(layers, [r["spearman"] for r in rows], color=style["color"], marker=".", ms=4, label=style["label"])
        axes[1].fill_between(layers, [r["spearman_ci_lo"] for r in rows], [r["spearman_ci_hi"] for r in rows],
                             alpha=0.12, color=style["color"])
        axes[2].plot(layers, [r["jaccard_top"] for r in rows], color=style["color"], marker="^", ms=4,
                     label=f"{style['label']} top 20%")
        axes[2].plot(layers, [r["jaccard_bottom"] for r in rows], color=style["color"], ls=":", marker="v", ms=4,
                     label=f"{style['label']} bottom 20%")
    axes[0].axhline(0.5, color="gray", lw=0.8, ls="--")
    axes[0].set_ylabel("test AUROC on target")
    axes[0].set_ylim(0.3, 1.0)  # headroom below 0.5 keeps the legend off the curves
    axes[0].legend(loc="lower right", ncol=2, fontsize=8)
    axes[1].axhline(0.0, color="gray", lw=0.8, ls="--")
    axes[1].set_ylabel("Spearman vs target probe")
    axes[1].set_ylim(-1.05, 1.05)
    axes[2].set_ylabel("Jaccard vs target probe")
    axes[2].set_ylim(-0.05, 1.35)  # headroom above 1.0 keeps the legend off the curves
    axes[2].set_xlabel(f"layer (0 = embedding output, {last_layer} = last)")
    axes[2].legend(loc="upper right", ncol=2, fontsize=8)
    fig.suptitle(title or "Cross-dataset transfer")
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def fig4_transfer_cosine(jsonl_path: str | Path, out_path: str | Path, title: str | None = None) -> Path:
    """Fig-4-style: cosine between the source and the target probe direction per layer,
    both mapped back to the original space."""
    records = [r for r in read_auroc_jsonl(jsonl_path) if "cosine_original" in r]
    probes = list(dict.fromkeys(r["probe"] for r in records))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for probe in probes:
        rows = sorted((r for r in records if r["probe"] == probe), key=lambda r: r["layer"])
        style = PROBE_STYLES.get(probe, {"color": None, "label": probe})
        ax.plot([r["layer"] for r in rows], [r["cosine_original"] for r in rows],
                marker=".", ms=4, color=style["color"], label=style["label"])
    ax.axhline(0.0, color="gray", lw=0.8, ls="--")
    ax.set_xlabel(f"layer (0 = embedding output, {max(r['layer'] for r in records)} = last)")
    ax.set_ylabel("direction cosine (original space)")
    ax.set_ylim(-1.05, 1.05)
    ax.set_title(title or "Source and target probe directions")
    ax.legend(loc="lower right")
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
