"""Task T04 entry point: write and validate every split manifest (Section 3.4).

    python scripts/make_splits.py

Writes `data/manifests/<dataset>/splits_s<seed>.parquet` for the experiment
seeds on every dataset and the E6 seeds on `splits.e6_datasets`. Each file is
validated against Section 2.4.2 and written a second time to check that the
bytes are stable. The per-file hashes and counts are printed as the Markdown
tables of `docs/DATA.md` and saved to `logs/<run_id>/splits_summary.md`.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from probepipe.config.loader import load_config, repo_root
from probepipe.config.process import configure_process
from probepipe.data.hashes import xxhash_file
from probepipe.data.manifest import rows_path
from probepipe.logging.run import start_run
from probepipe.schemas.splits import validate_splits
from probepipe.splits import make_splits, read_splits, split_seeds, splits_path, table_xxhash, write_splits

TASK_ID = "T04"
OWNER = "SA"
SUMMARY_NAME = "splits_summary.md"
RECHECK_SUFFIX = ".recheck"


def summarise(splits: pd.DataFrame, labels: pd.Series, cfg) -> dict:
    """Item and row counts per split, threshold negatives, and fit fold sizes."""
    names = cfg.splits.names
    items = splits.drop_duplicates("item_id")
    per_split = items["split"].value_counts()
    thr_rows = splits[splits["split"] == str(names.thr)]
    fit_items = items[items["split"] == str(names.fit)]
    return {
        "items": len(items),
        "rows": len(splits),
        "concepts": items["concept"].nunique(),
        "fit": int(per_split.get(str(names.fit), 0)),
        "thr": int(per_split.get(str(names.thr), 0)),
        "test": int(per_split.get(str(names.test), 0)),
        "thr_negatives": int((labels.loc[thr_rows["row_id"]] == int(cfg.labels.negative)).sum()),
        "fold_items": fit_items["cv_fold"].value_counts().sort_index().tolist(),
        "min_concept_items": int(items.groupby("concept").size().min()),
        "min_concept_fit": int(fit_items.groupby("concept").size().min()),
    }


def main() -> None:
    configure_process()
    root = repo_root()
    with start_run(task_id=TASK_ID, owner=OWNER, root=root) as run:
        cfg = load_config(root=root)
        log = logging.getLogger(f"probepipe.run.{run.run_id}")
        chunk = int(cfg.hash_chunk_bytes)
        hash_lines = ["| File | Table xxhash | File xxhash | Bytes stable on rewrite |", "|---|---|---|---|"]
        count_lines = [
            "| Dataset | Concepts | Items | Rows | Fit items | Thr items | Test items "
            "| Thr negatives | Fit items per CV fold | Same counts on every seed |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for dataset in [str(name) for name in cfg.data.build_datasets]:
            manifest = rows_path(cfg, root, dataset)
            rows = pd.read_parquet(manifest, columns=["row_id", "item_id", "concept", "label"])
            labels = rows.set_index("row_id")["label"]
            summaries = []
            for seed in split_seeds(cfg, dataset):
                splits = make_splits(rows, seed, cfg)
                path = splits_path(cfg, root, dataset, seed)
                file_hash = write_splits(splits, path, cfg)
                validate_splits(path)
                recheck = path.with_name(path.name + RECHECK_SUFFIX)
                stable = write_splits(make_splits(rows, seed, cfg), recheck, cfg) == file_hash
                recheck.unlink()
                content_hash = table_xxhash(read_splits(path))
                if content_hash != table_xxhash(splits):
                    raise SystemExit(f"{path}: table hash changed on read-back")
                run.record_output(path)
                summary = summarise(splits, labels, cfg)
                summaries.append(summary)
                log.info(
                    "%s seed %s items %s rows %s fit %s thr %s test %s thr_negatives %s folds %s "
                    "table_xxhash %s file_xxhash %s bytes_stable %s",
                    dataset, seed, summary["items"], summary["rows"], summary["fit"], summary["thr"],
                    summary["test"], summary["thr_negatives"], summary["fold_items"],
                    content_hash, file_hash, stable,
                )
                relative = path.relative_to(root).as_posix()
                hash_lines.append(f"| `{relative}` | `{content_hash}` | `{file_hash}` | {'yes' if stable else 'no'} |")
                if xxhash_file(path, chunk) != file_hash:
                    raise SystemExit(f"{path}: file hash changed after writing")
            first = summaries[0]
            keys = ("items", "rows", "fit", "thr", "test", "thr_negatives", "fold_items")
            same = all(all(s[key] == first[key] for key in keys) for s in summaries)
            log.info(
                "%s seeds %s counts_identical %s min_concept_items %s min_concept_fit_items %s",
                dataset, len(summaries), same, first["min_concept_items"], first["min_concept_fit"],
            )
            count_lines.append(
                f"| `{dataset}` | {first['concepts']} | {first['items']:,} | {first['rows']:,} | "
                f"{first['fit']:,} | {first['thr']:,} | {first['test']:,} | {first['thr_negatives']:,} | "
                f"{', '.join(f'{n:,}' for n in first['fold_items'])} | {'yes' if same else 'no'} |"
            )
        text = "\n".join(count_lines) + "\n\n" + "\n".join(hash_lines) + "\n"
        summary_path = run.log_dir / SUMMARY_NAME
        summary_path.write_text(text, encoding="utf-8")
        run.record_output(summary_path)
        print(text)
        print(f"run_id {run.run_id}")


if __name__ == "__main__":
    main()
