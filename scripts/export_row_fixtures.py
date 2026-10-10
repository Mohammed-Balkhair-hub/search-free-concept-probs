"""Export five rows per dataset from the manifests into tests/fixtures/.

Task T02 acceptance test (c): five rows per dataset must match the manifest
byte for byte. The rows are taken at evenly spaced positions, a pure function
of the manifest's row count, and written with the same Parquet settings as the
manifest, so `tests/test_data_manifests.py` can compare the files directly.

The exported rows are marked `PENDING HUMAN CHECK` in
`tests/fixtures/PENDING_HUMAN_CHECK.md`: they still have to be read against the
raw records by hand.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from probepipe.config.loader import load_config, repo_root
from probepipe.data.manifest import (
    read_rows,
    rows_path,
    sample_indices,
    take_rows,
    write_rows,
)

_FIXTURE_DIRNAME = "tests/fixtures"
_PENDING = "PENDING HUMAN CHECK"
_COLUMNS = ("row_id", "label", "source_file", "source_index")


def fixture_path(cfg, root: Path, dataset: str) -> Path:
    """`tests/fixtures/rows_sample_<dataset>.parquet`."""
    name = str(cfg.data.fixture_filename_template).format(dataset=dataset)
    return root / _FIXTURE_DIRNAME / name


def export(cfg, root: Path, dataset: str) -> tuple[Path, list[dict]]:
    """Write one dataset's fixture and return it with the rows it holds."""
    table = read_rows(rows_path(cfg, root, dataset))
    indices = sample_indices(table.num_rows, int(cfg.data.fixture_rows_per_dataset))
    subset = take_rows(table, indices)
    destination = fixture_path(cfg, root, dataset)
    write_rows(subset, destination, cfg)
    listed = subset.select(list(_COLUMNS)).to_pylist()
    return destination, listed


def render_pending(rows_by_dataset: dict[str, list[dict]]) -> str:
    """The hand-check list that goes next to the fixtures."""
    lines = [
        "# Fixture rows awaiting a hand check",
        "",
        f"Status: **{_PENDING}**.",
        "",
        "Each row below was taken from `data/manifests/<dataset>/rows.parquet` by",
        "`scripts/export_row_fixtures.py` and is compared against the manifest by",
        "`tests/test_data_manifests.py`. The remaining check is manual: open the raw",
        "file named in `source_file` at `source_index` and confirm that `prompt_text`,",
        "`answer_text` and `label` follow Section 3.3.",
        "",
    ]
    for dataset, rows in rows_by_dataset.items():
        lines.append(f"## {dataset}")
        lines.append("")
        lines.append("| row_id | label | source_file | source_index | checked by | date |")
        lines.append("|---|---|---|---|---|---|")
        for row in rows:
            lines.append(
                f"| `{row['row_id']}` | {row['label']} | `{row['source_file']}` | "
                f"{row['source_index']} | | |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    root = repo_root()
    cfg = load_config(root=root)
    rows_by_dataset: dict[str, list[dict]] = {}
    for dataset in cfg.data.build_datasets:
        destination, listed = export(cfg, root, str(dataset))
        rows_by_dataset[str(dataset)] = listed
        print(f"{dataset}: {len(listed)} rows -> {destination.name}")
    pending = root / _FIXTURE_DIRNAME / str(cfg.data.fixture_pending_check_filename)
    pending.write_text(render_pending(rows_by_dataset), encoding="utf-8")
    print(f"wrote {pending}")


if __name__ == "__main__":
    main()
