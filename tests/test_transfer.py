"""Tests for rq_probe.transfer — two synthetic datasets whose class signal lies along a chosen
direction (shared, or orthogonal); CPU only."""

import csv
from pathlib import Path

import pytest
import torch
import yaml

from rq_probe.cli import main
from rq_probe.config import Config, PCAConfig
from rq_probe.evaluate import read_records
from rq_probe.extraction import artifact_path
from rq_probe.pca_step import run_pca
from rq_probe.probes.trainable import run_train
from rq_probe.transfer import TransferError, run_transfer

N, L, D, K = 160, 3, 10, 4
SPLITS = ["train"] * 90 + ["validation"] * 10 + ["test"] * 60  # 30 rhetorical / 30 informational in test
LOG_QUIET = lambda *_: None  # noqa: E731


def make_cfg(name: str) -> Config:
    cfg = Config()
    cfg.dataset.name = name
    cfg.dataset.file = f"data/raw/{name}.csv"
    cfg.dataset.text_column = "text"
    cfg.model.checkpoint = "fake/model"
    cfg.representation.pooling = "last_token"
    cfg.pca = PCAConfig(n_components=K, fit_split="all")
    cfg.probe_hparams.max_epochs = 100
    return cfg


def build_dataset(cfg: Config, direction: torch.Tensor, seed: int, noise: float = 1.0) -> None:
    """Embedding artifact -> PCA -> probes for a dataset whose class signal is +3 * direction
    for label 1 and -3 * direction for label 0, identical at every layer; `noise` is the sd of
    the isotropic noise in every dimension."""
    y = torch.tensor([i % 2 for i in range(N)])
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(N, L, len(direction), generator=g) * noise
    X += (2.0 * y - 1)[:, None, None] * direction[None, None, :] * 3.0
    emb = artifact_path(cfg)
    emb.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "embeddings": X,
            "ids": list(range(N)),
            "labels": y.tolist(),
            "splits": SPLITS,
            "meta": {"model_checkpoint": "fake/model", "model_revision": None,
                     "pooling": "last_token", "max_length": 512, "dataset_sha256": "deadbeef"},
        },
        emb,
    )
    csv_path = Path(cfg.dataset.file)  # the length check reads the target's word counts from here
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "text", "label", "binary_label", "dataset"])
        for i in range(N):
            split = {"validation": "dev"}.get(SPLITS[i], SPLITS[i])
            w.writerow([i, " ".join(["w"] * (i % 7 + 1)), int(y[i]), int(y[i]), split])
    run_train(cfg, pca_path=run_pca(cfg, embedding_path=emb, log=LOG_QUIET), log=LOG_QUIET)


def unit(dim: int, axis: int) -> torch.Tensor:
    v = torch.zeros(dim)
    v[axis] = 1.0
    return v


@pytest.fixture
def shared(tmp_path, monkeypatch):
    """Source and target carry the same signal direction, with independent noise."""
    monkeypatch.chdir(tmp_path)
    build_dataset(make_cfg("SRC"), unit(D, 0), seed=0)
    build_dataset(make_cfg("TGT"), unit(D, 0), seed=1)


def test_transfer_shared_direction(shared):
    out = run_transfer(make_cfg("SRC"), target_cfg=make_cfg("TGT"), log=LOG_QUIET)
    assert out.name == "transfer_SRC_to_TGT_last_token.jsonl"
    records = read_records(out)
    assert len(records) == 3 * L
    assert {r["meta"]["n_test"] for r in records} == {60}
    for r in records:
        assert r["auroc_native"] > 0.9
        assert r["auroc_transfer"] > 0.8
        assert r["ci95_lo"] <= r["auroc_transfer"] <= r["ci95_hi"]
        assert r["cosine_original"] > 0.8
        assert r["spearman"] > 0.8
        assert r["spearman_ci_lo"] <= r["spearman"] <= r["spearman_ci_hi"]
        assert 0.0 <= r["jaccard_top"] <= 1.0 and 0.0 <= r["jaccard_bottom"] <= 1.0
        # length check: score-vs-word-count correlation and transfer AUROC inside each tercile
        assert -1.0 <= r["spearman_length"] <= 1.0
        assert len(r["auroc_length_tercile"]) == 3
        assert 0.0 <= r["meta"]["length_baseline_auroc"] <= 1.0
    assert Path("outputs/metrics/transfer_table_SRC_to_TGT_last_token.md").is_file()


def test_transfer_orthogonal_signal(tmp_path, monkeypatch):
    # a source direction without a component along the target's signal transfers nothing: chance
    # AUROC on the target, while the target's own probe separates the classes. The source is built
    # nearly noise-free so its probe cannot pick up a spurious component along the target signal.
    monkeypatch.chdir(tmp_path)
    build_dataset(make_cfg("SRC"), unit(D, 0), seed=0, noise=0.01)
    build_dataset(make_cfg("TGT"), unit(D, 1), seed=1)
    records = read_records(run_transfer(make_cfg("SRC"), target_cfg=make_cfg("TGT"), log=LOG_QUIET))
    for r in records:
        assert abs(r["auroc_transfer"] - 0.5) < 0.2
        assert r["auroc_native"] > 0.9
        assert abs(r["cosine_original"]) < 0.3
        assert r["delta"] == pytest.approx(r["auroc_transfer"] - r["auroc_native"])


def test_transfer_reads_only_target_test_rows(shared):
    # nothing is fitted on target rows and only its test rows are scored: corrupting the target's
    # train and validation rows cannot change a transfer number
    cfg_s, cfg_t = make_cfg("SRC"), make_cfg("TGT")

    def numbers():
        return [(r["auroc_transfer"], r["auroc_native"], r["spearman"], r["cosine_original"])
                for r in read_records(run_transfer(cfg_s, target_cfg=cfg_t, log=LOG_QUIET))]

    before = numbers()
    emb = artifact_path(cfg_t)
    d = torch.load(emb, weights_only=False)
    g = torch.Generator().manual_seed(7)
    for i, split in enumerate(d["splits"]):
        if split != "test":
            d["embeddings"][i] = torch.randn(L, D, generator=g) * 50.0
    torch.save(d, emb)
    assert numbers() == before


def test_transfer_rejects_incompatible_shapes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    build_dataset(make_cfg("SRC"), unit(D, 0), seed=0)
    build_dataset(make_cfg("TGT"), unit(D + 2, 0), seed=1)
    with pytest.raises(TransferError, match="incompatible shapes"):
        run_transfer(make_cfg("SRC"), target_cfg=make_cfg("TGT"), log=LOG_QUIET)


def test_transfer_cli(shared, tmp_path):
    def write(name: str) -> Path:
        cfg = make_cfg(name)
        path = tmp_path / f"{name}.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "dataset": {"name": name, "file": cfg.dataset.file, "text_column": cfg.dataset.text_column},
                    "model": {"checkpoint": cfg.model.checkpoint},
                    "representation": {"pooling": cfg.representation.pooling},
                    "pca": {"n_components": K, "fit_split": "all"},
                    "probe_hparams": {"max_epochs": cfg.probe_hparams.max_epochs},
                }
            ),
            encoding="utf-8",
        )
        return path

    assert main(["transfer", "-c", str(write("SRC")), "--target-config", str(write("TGT"))]) == 0
    for rel in (
        "outputs/metrics/transfer_SRC_to_TGT_last_token.jsonl",
        "outputs/metrics/transfer_table_SRC_to_TGT_last_token.md",
        "outputs/figures/fig3_transfer_SRC_to_TGT_last_token.png",
        "outputs/figures/fig4_transfer_cosine_SRC_to_TGT_last_token.png",
    ):
        assert Path(rel).is_file(), rel
