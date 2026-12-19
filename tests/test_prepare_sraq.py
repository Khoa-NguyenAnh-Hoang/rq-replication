"""Tests for scripts/prepare_sraq.py — synthetic split files in the SRAQ format."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import prepare_sraq  # noqa: E402

from rq_probe.cli import main  # noqa: E402
from rq_probe.config import Config, DatasetConfig  # noqa: E402
from rq_probe.data import load_dataset  # noqa: E402
from rq_probe.extraction import artifact_path  # noqa: E402

# split -> labels in file order; ids follow train -> dev -> test
SPLITS = {"train": ["rhetorical", "informational"], "dev": ["rhetorical"], "test": ["informational", "rhetorical"]}
QUIET = lambda *_: None  # noqa: E731


def record(paragraph, label):
    """One SRAQ record with only the keys prepare_sraq reads."""
    return {
        "question": "Why?",
        "preceding_turns": "Person_A: some context",
        "paragraph": paragraph,
        "label": label,
    }


def write_source(src_dir, split, records):
    """Write a split file the way Abby-OGV/sraq ships it: pretty-printed JSON
    objects, a blank line between them, no commas."""
    src_dir.mkdir(parents=True, exist_ok=True)
    body = "".join("\n\n  " + json.dumps(r, indent=2).replace("\n", "\n  ") + "\n" for r in records)
    path = src_dir / f"{split}.jsonl"
    path.write_text("\n" + body, encoding="utf-8")
    return path


@pytest.fixture
def sources(tmp_path, monkeypatch):
    """Synthetic split files plus integrity pins that point at them."""
    src_dir = tmp_path / "source"
    files = {}
    for split, labels in SPLITS.items():
        records = [
            record(f'paragraph {split} {i}, with a comma and "quotes"', label) for i, label in enumerate(labels)
        ]
        path = write_source(src_dir, split, records)
        files[split] = (path.name, hashlib.sha256(path.read_bytes()).hexdigest(), len(records))
    monkeypatch.setattr(prepare_sraq, "FILES", files)
    monkeypatch.setattr(prepare_sraq, "EXPECTED_RHETORICAL", 3)
    return src_dir


def test_parse_reads_concatenated_objects(tmp_path):
    path = write_source(tmp_path, "train", [record("a", "rhetorical"), record("b\n\nsecond paragraph", "informational")])
    records = prepare_sraq.parse_sraq_file(path)
    assert [r["paragraph"] for r in records] == ["a", "b\n\nsecond paragraph"]


def test_prepare_writes_a_csv_the_loader_accepts(tmp_path, sources):
    out = prepare_sraq.prepare(sources, tmp_path / "raw", log=QUIET)
    assert out == tmp_path / "raw" / "SRAQ_paragraph.csv"

    ds = load_dataset(out, text_column="paragraph")
    assert ds.n_rows == 5
    assert ds.labels == [1, 0, 1, 0, 1]  # rhetorical = 1, RQ's convention
    assert ds.splits == ["train", "train", "validation", "test", "test"]  # dev file -> validation split
    assert ds.texts[0] == 'paragraph train 0, with a comma and "quotes"'


def test_prepare_is_deterministic(tmp_path, sources):
    first = prepare_sraq.prepare(sources, tmp_path / "a", log=QUIET).read_bytes()
    second = prepare_sraq.prepare(sources, tmp_path / "b", log=QUIET).read_bytes()
    assert first == second  # the CSV's sha256 is what the embedding artifact records


def test_checksum_mismatch_is_rejected(tmp_path, sources, monkeypatch):
    name, _, n = prepare_sraq.FILES["train"]
    files = dict(prepare_sraq.FILES)
    files["train"] = (name, "0" * 64, n)
    monkeypatch.setattr(prepare_sraq, "FILES", files)
    with pytest.raises(prepare_sraq.SRAQError, match="does not match"):
        prepare_sraq.prepare(sources, tmp_path / "raw", log=QUIET)


def test_row_count_mismatch_is_rejected(tmp_path, sources, monkeypatch):
    name, sha, n = prepare_sraq.FILES["dev"]
    files = dict(prepare_sraq.FILES)
    files["dev"] = (name, sha, n + 1)
    monkeypatch.setattr(prepare_sraq, "FILES", files)
    with pytest.raises(prepare_sraq.SRAQError, match="records, expected"):
        prepare_sraq.prepare(sources, tmp_path / "raw", log=QUIET)


def test_cli_validate_accepts_the_prepared_csv(tmp_path, sources, capsys):
    out = prepare_sraq.prepare(sources, tmp_path / "raw", log=QUIET)
    assert main(["validate", "--file", str(out), "--text-column", "paragraph"]) == 0
    assert "all integrity checks passed" in capsys.readouterr().out


def test_sraq_artifact_name_comes_from_the_config():
    cfg = Config(
        dataset=DatasetConfig(name="SRAQ", file="data/raw/sraq/SRAQ_paragraph.csv", text_column="paragraph")
    )
    assert artifact_path(cfg).name == "SRAQ_paragraph_Qwen3-4B_last_token.pt"
