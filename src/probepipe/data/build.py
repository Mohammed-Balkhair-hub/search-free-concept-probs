"""Turn the four raw sources into row manifests (Task T02).

One pass per dataset: download and hash-check, read the raw records in file
order, build items by the Section 3.3 rules, apply the 256-token answer cap,
assign the Section 2.2 identifiers, validate against Section 2.4.1 and write
`rows.parquet` plus `build.log`. Every dropped row carries a reason.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from omegaconf import DictConfig

from probepipe.data.cap import TokenCounter, answer_cap, prompt_limit
from probepipe.data.download import VIA_FALLBACK, RawFile, download_dataset
from probepipe.data.manifest import (
    BuildReport,
    Drop,
    Row,
    build_log_path,
    manifest_dir,
    raw_files_section,
    row_id_parts,
    rows_path,
    to_table,
    write_build_log,
    write_rows,
)
from probepipe.data.rows import (
    ANSWER_OVER_TOKEN_CAP,
    HALUD,
    HALUQA,
    MWE,
    TQA,
    ItemText,
    Separators,
    SourceRecordError,
    build_item,
)
from probepipe.data.sources import read_json_records, read_jsonl, read_parquet_records
from probepipe.data.surface_features import with_surface_features
from probepipe.schemas.rows import validate_rows


@dataclass(frozen=True)
class SourceRecord:
    """One raw record with everything needed to identify its future rows."""

    concept: str
    source_file: str
    source_index: int
    record: dict


@dataclass(frozen=True)
class Item:
    """One accepted contrast pair before the cap is applied."""

    concept: str
    source_file: str
    source_index: int
    text: ItemText


def build_dataset(
    cfg: DictConfig,
    root: Path,
    dataset: str,
    counter: TokenCounter,
    log,
) -> BuildReport:
    """Build one dataset's manifest and return its report."""
    files = download_dataset(cfg, root, dataset, log)
    report = _new_report(cfg, dataset, files)
    records = _read_records(cfg, dataset, files, report, log)
    rows = build_rows(cfg, dataset, records, counter, report)
    destination = rows_path(cfg, root, dataset)
    report.manifest_xxhash = write_rows(with_surface_features(to_table(rows)), destination, cfg)
    validate_rows(destination)
    write_build_log(report, build_log_path(cfg, root, dataset))
    log.info(
        "%s items_read %s items_dropped %s rows_written %s xxhash %s",
        dataset,
        report.items_read,
        report.items_dropped,
        report.rows_written,
        report.manifest_xxhash,
    )
    return report


def build_rows(
    cfg: DictConfig,
    dataset: str,
    records: list[SourceRecord],
    counter: TokenCounter,
    report: BuildReport,
) -> list[Row]:
    """Records to rows: Section 3.3 construction, the answer cap, then the IDs.

    Separated from `build_dataset` so the construction and drop rules can be
    tested from literal records, without a download.
    """
    report.items_read = len(records)
    items = _to_items(cfg, dataset, records, report)
    kept = _apply_cap(cfg, dataset, items, counter, report)
    rows = _to_rows(cfg, dataset, kept)
    report.items_dropped = report.items_read - len(kept)
    report.rows_written = len(rows)
    _measure_answers(rows, report)
    return rows


def build_all(cfg: DictConfig, root: Path, datasets: list[str], counter: TokenCounter, log) -> dict:
    """Build every named dataset, in the given order."""
    reports: dict[str, BuildReport] = {}
    for dataset in datasets:
        manifest_dir(cfg, root, dataset)
        reports[dataset] = build_dataset(cfg, root, dataset, counter, log)
    return reports


def _new_report(cfg: DictConfig, dataset: str, files: list[RawFile]) -> BuildReport:
    spec = cfg.datasets[dataset]
    return BuildReport(
        dataset=dataset,
        download_method=str(spec.download),
        revision=_revision(spec),
        answer_token_cap=answer_cap(cfg),
        prompt_token_limit=prompt_limit(cfg),
        surface_columns_filled_by=str(cfg.data.surface_features_filled_by),
        files=raw_files_section(files),
        raw=list(files),
        fallback_files=[item.name for item in files if item.fallback_used],
    )


def _revision(spec: DictConfig) -> str:
    for key in ("hub_revision", "commit"):
        value = spec.get(key)
        if value is not None:
            return str(value)
    return ""


def _read_records(
    cfg: DictConfig,
    dataset: str,
    files: list[RawFile],
    report: BuildReport,
    log,
) -> list[SourceRecord]:
    if dataset == MWE:
        return _read_mwe(cfg, files, report, log)
    raw = files[0]
    if dataset == TQA:
        records = read_parquet_records(raw.path)
    elif dataset in (HALUD, HALUQA):
        records = read_json_records(raw.path)
    else:
        raise KeyError(f"no reader for dataset {dataset}")
    limit = _item_limit(cfg)
    if limit is not None:
        records = records[:limit]
    return [
        SourceRecord(concept=dataset, source_file=raw.name, source_index=index, record=record)
        for index, record in enumerate(records)
    ]


def _read_mwe(
    cfg: DictConfig,
    files: list[RawFile],
    report: BuildReport,
    log,
) -> list[SourceRecord]:
    """First `items_per_concept` records of each concept file, in file order."""
    wanted = int(cfg.datasets[MWE].items_per_concept)
    limit = _item_limit(cfg)
    if limit is not None:
        wanted = min(wanted, limit)
    by_concept = {item.config_key: item for item in files}
    out: list[SourceRecord] = []
    for entry in cfg.concepts.entries:
        concept = str(entry.name)
        raw = by_concept[concept]
        records = read_jsonl(raw.path)
        if len(records) < wanted:
            report.short_files.append((raw.name, len(records)))
            log.warning("%s has %s records, fewer than %s", raw.name, len(records), wanted)
        for index, record in enumerate(records[:wanted]):
            out.append(
                SourceRecord(
                    concept=concept,
                    source_file=raw.name,
                    source_index=index,
                    record=record,
                )
            )
    return out


def _item_limit(cfg: DictConfig) -> int | None:
    """Debug cap: `limit_rows` is a row budget, so it halves into items."""
    if cfg.limit_rows is None:
        return None
    return max(int(cfg.limit_rows) // 2, 1)


def _to_items(
    cfg: DictConfig,
    dataset: str,
    records: list[SourceRecord],
    report: BuildReport,
) -> list[Item]:
    separators = Separators.from_config(cfg)
    items: list[Item] = []
    for source in records:
        try:
            text = build_item(dataset, source.record, separators)
        except SourceRecordError as error:
            _record_drop(cfg, dataset, source, report, error.reason, error.detail)
            continue
        if text.positive_answer == text.negative_answer:
            report.identical_answer_items += 1
        items.append(
            Item(
                concept=source.concept,
                source_file=source.source_file,
                source_index=source.source_index,
                text=text,
            )
        )
    return items


def _apply_cap(
    cfg: DictConfig,
    dataset: str,
    items: list[Item],
    counter: TokenCounter,
    report: BuildReport,
) -> list[Item]:
    """Drop an item when either answer exceeds `max_answer_tokens`.

    Section 3.3 drops the row; Section 2.4.1 requires both rows of an item, so
    the item goes as a pair and both rows are logged with the reason.
    """
    cap = answer_cap(cfg)
    answers = [item.text.positive_answer for item in items]
    answers.extend(item.text.negative_answer for item in items)
    counts = counter.count(answers)
    half = len(items)
    kept: list[Item] = []
    longest_answer_tokens = 0
    for item, positive, negative in zip(items, counts[:half], counts[half:]):
        if positive > cap or negative > cap:
            detail = f"positive_tokens={positive} negative_tokens={negative} cap={cap}"
            _record_item_drop(cfg, dataset, item, report, ANSWER_OVER_TOKEN_CAP, detail)
            continue
        longest_answer_tokens = max(longest_answer_tokens, positive, negative)
        kept.append(item)
    report.longest_answer_tokens = longest_answer_tokens
    _measure_lengths(cfg, kept, counter, report)
    return kept


def _measure_lengths(
    cfg: DictConfig,
    items: list[Item],
    counter: TokenCounter,
    report: BuildReport,
) -> None:
    """Count the kept rows that need left truncation downstream (Section 9).

    A long prompt is never dropped: the extractor truncates from the left of the
    prompt only, so the answer survives. Only the counts are reported.
    """
    limit = prompt_limit(cfg)
    prompt_counts = counter.count([item.text.prompt_text for item in items])
    texts = [item.text.prompt_text + item.text.positive_answer for item in items]
    texts.extend(item.text.prompt_text + item.text.negative_answer for item in items)
    text_counts = counter.count(texts)
    report.prompts_over_limit = sum(1 for value in prompt_counts if value > limit)
    report.longest_prompt_tokens = max(prompt_counts, default=0)
    report.texts_over_limit = sum(1 for value in text_counts if value > limit)
    report.longest_text_tokens = max(text_counts, default=0)


def _to_rows(cfg: DictConfig, dataset: str, items: list[Item]) -> list[Row]:
    """Two rows per item, the positive row first, in source order."""
    positive_label = int(cfg.labels.positive)
    negative_label = int(cfg.labels.negative)
    rows: list[Row] = []
    for item in items:
        item_id, positive_id, negative_id = row_id_parts(
            cfg, dataset, item.concept, item.source_index
        )
        for row_id, label, answer in (
            (positive_id, positive_label, item.text.positive_answer),
            (negative_id, negative_label, item.text.negative_answer),
        ):
            rows.append(
                Row(
                    row_id=row_id,
                    item_id=item_id,
                    dataset=dataset,
                    concept=item.concept,
                    label=label,
                    prompt_text=item.text.prompt_text,
                    answer_text=answer,
                    source_file=item.source_file,
                    source_index=item.source_index,
                )
            )
    return rows


def _measure_answers(rows: list[Row], report: BuildReport) -> None:
    """Record the longest answer in characters and the row it belongs to."""
    longest = ""
    row_id = ""
    for row in rows:
        if len(row.answer_text) > len(longest):
            longest = row.answer_text
            row_id = row.row_id
    report.longest_answer_chars = len(longest)
    report.longest_answer_row_id = row_id


def _record_drop(
    cfg: DictConfig,
    dataset: str,
    source: SourceRecord,
    report: BuildReport,
    reason: str,
    detail: str,
) -> None:
    item_id, _, _ = row_id_parts(cfg, dataset, source.concept, source.source_index)
    for label in (int(cfg.labels.positive), int(cfg.labels.negative)):
        report.drops.append(
            Drop(
                item_id=item_id,
                source_file=source.source_file,
                source_index=source.source_index,
                label=label,
                reason=reason,
                detail=detail,
            )
        )


def _record_item_drop(
    cfg: DictConfig,
    dataset: str,
    item: Item,
    report: BuildReport,
    reason: str,
    detail: str,
) -> None:
    source = SourceRecord(
        concept=item.concept,
        source_file=item.source_file,
        source_index=item.source_index,
        record={},
    )
    _record_drop(cfg, dataset, source, report, reason, detail)


def fallback_note(report: BuildReport) -> str:
    """One line naming the files that came through the Section 3.2 fallback."""
    if not report.fallback_files:
        return ""
    return f"{VIA_FALLBACK}: " + ", ".join(report.fallback_files)
