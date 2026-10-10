"""Read raw source files into plain Python records, in file order.

Reading is separated from row construction so a build is a pure function of the
hash-verified bytes in `data/raw/`. The two HaluEval files carry a `.json`
extension but hold one JSON object per line, so both shapes are accepted.
"""

from __future__ import annotations

import json
from pathlib import Path

_ARRAY_START = "["


def read_jsonl(path: Path) -> list[dict]:
    """Records of a JSON-lines file, in line order. Blank lines are skipped."""
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped == "":
                continue
            records.append(json.loads(stripped))
    return records


def read_json_records(path: Path) -> list[dict]:
    """Records of a file that is either a JSON array or JSON lines."""
    with path.open("r", encoding="utf-8") as handle:
        first = handle.read(len(_ARRAY_START))
    if first == _ARRAY_START:
        with path.open("r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        if not isinstance(loaded, list):
            raise ValueError(f"{path}: JSON array expected")
        return list(loaded)
    return read_jsonl(path)


def read_parquet_records(path: Path) -> list[dict]:
    """Records of a parquet file, in row order, read through `datasets`.

    TruthfulQA's download method is the `datasets` library (Section 3.2); the
    file in `data/raw/` is the upstream parquet of the pinned Hub revision, and
    it is loaded from there so the SHA-256 check gates the build.
    """
    from datasets import load_dataset

    loaded = load_dataset("parquet", data_files=str(path), split="train")
    return [dict(record) for record in loaded]
