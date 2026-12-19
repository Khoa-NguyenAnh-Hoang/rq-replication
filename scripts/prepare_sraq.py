"""Prepare the SRAQ dataset (Tier 3) in the schema the pipeline's loader expects.

Downloads the three split files of github.com/Abby-OGV/sraq (CC-BY-4.0) at a
pinned commit, verifies their sha256, and writes
data/raw/sraq/SRAQ_paragraph.csv with the columns src/rq_probe/data.py
requires:

- id            0..N-1 in file order train -> dev -> test (embedding row i <-> id i)
- paragraph     the paper's Paragraph formulation: the model input (text_column)
- question, context (preceding_turns)   for inspecting errors only; never fed to the model
- label, binary_label    1 = rhetorical, 0 = informational (RQ's convention)
- dataset       train / dev / test (the loader maps dev -> validation)

The source files are not JSON lines despite the extension: each one is a
sequence of pretty-printed JSON objects with no separating commas. Labels and
splits are taken as published and never modified (docs/EXPERIMENT_PROTOCOL.md
section 1).

Run it locally or in the Colab notebook (DATASET = "SRAQ"):

    uv run python scripts/prepare_sraq.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
from pathlib import Path

import pandas as pd

from rq_probe.data import load_dataset

SRAQ_COMMIT = "ee076c2306ee78207a92c0ef118932f38f7891a1"  # Abby-OGV/sraq HEAD, checked 2026-12-19
RAW_URL = f"https://raw.githubusercontent.com/Abby-OGV/sraq/{SRAQ_COMMIT}/data"
# split -> (file name, sha256 of the file at SRAQ_COMMIT, expected rows)
FILES = {
    "train": ("train.jsonl", "8b6924cd6b3d77312f101feb22b57720ca3bb469159b57eee5f022e1b05e81ac", 384),
    "dev": ("dev.jsonl", "228300f77b2de9a94dea050fc9cddbc1a899f3e046e1dcbd1f829f554c5942ba", 103),
    "test": ("test.jsonl", "e6341cd8d613cdf44ef92228bfb050d396a788a482847a928af815b273d8f092", 484),
}
EXPECTED_RHETORICAL = 609  # paper section 3.1: 609 of 971 are rhetorical
LABELS = {"rhetorical": 1, "informational": 0}
TEXT_COLUMN = "paragraph"
COLUMNS = ["context", "question", "label", "dataset", "id", TEXT_COLUMN, "binary_label"]  # RQ.csv column order
OUTPUT_NAME = f"SRAQ_{TEXT_COLUMN}.csv"


class SRAQError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def parse_sraq_file(path: Path) -> list[dict]:
    """Read one split file: pretty-printed JSON objects, concatenated without commas."""
    text = path.read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    records, i = [], 0
    while i < len(text):
        while i < len(text) and text[i] in " \r\n\t,":
            i += 1
        if i >= len(text):
            break
        record, i = decoder.raw_decode(text, i)
        records.append(record)
    return records


def fetch_split(split: str, src_dir: Path, log=print) -> Path:
    """Return the verified local copy of one split file, downloading it if absent."""
    name, expected_sha, _ = FILES[split]
    path = src_dir / name
    if not path.is_file():
        src_dir.mkdir(parents=True, exist_ok=True)
        url = f"{RAW_URL}/{name}"
        log(f"downloading {url}")
        tmp = path.with_name(path.name + ".tmp")
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)  # a failed download never leaves a file that looks complete
    got = _sha256(path)
    if got != expected_sha:
        raise SRAQError(
            f"{path}: sha256 {got} does not match the pinned {expected_sha}; delete the file to download it again"
        )
    return path


def build_rows(src_dir: Path, log=print) -> list[dict]:
    """Rows in RQ.csv schema: train, then dev, then test, ids assigned in that order."""
    rows: list[dict] = []
    for split in ("train", "dev", "test"):
        records = parse_sraq_file(fetch_split(split, src_dir, log))
        expected_rows = FILES[split][2]
        if len(records) != expected_rows:
            raise SRAQError(f"{split}: {len(records)} records, expected {expected_rows}")
        for record in records:
            if record["label"] not in LABELS:
                raise SRAQError(f"{split}: unexpected label {record['label']!r}")
            label = LABELS[record["label"]]
            rows.append(
                {
                    "context": record["preceding_turns"],
                    "question": record["question"],
                    "label": label,
                    "dataset": split,
                    "id": len(rows),
                    TEXT_COLUMN: record[TEXT_COLUMN],
                    "binary_label": label,
                }
            )
    rhetorical = sum(row["label"] for row in rows)
    if rhetorical != EXPECTED_RHETORICAL:
        raise SRAQError(f"{rhetorical} rhetorical labels, expected {EXPECTED_RHETORICAL}")
    return rows


def prepare(src_dir: Path, out_dir: Path, log=print) -> Path:
    out_path = out_dir / OUTPUT_NAME
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(build_rows(src_dir, log), columns=COLUMNS)
    with open(out_path, "w", newline="", encoding="utf-8") as f:  # LF on every platform: the CSV sha256 is reproducible
        frame.to_csv(f, index=False, lineterminator="\n")
    # the loader is the contract: fail here, not on the T4
    dataset = load_dataset(out_path, text_column=TEXT_COLUMN)
    log(f"saved {dataset.n_rows} rows to {out_path}")
    log(f"sha256  : {dataset.sha256}")
    for split, counts in dataset.counts().items():
        log(
            f"{split:<12}{counts['total']:>5} rows "
            f"{counts['rhetorical']:>4} rhetorical {counts['informational']:>4} informational"
        )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-dir", default="data/raw/sraq/_source", help="where the downloaded split files are kept")
    parser.add_argument("--out-dir", default="data/raw/sraq", help=f"where {OUTPUT_NAME} is written")
    args = parser.parse_args()
    prepare(Path(args.source_dir), Path(args.out_dir))


if __name__ == "__main__":
    main()
