"""Row construction, identifiers, the answer cap and the manifest writer (T02).

Everything here runs from literal records, so no download and no tokenizer
download is needed and the tests run in CI.
"""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq
import pytest

from probepipe.config.loader import load_config
from probepipe.data.build import SourceRecord, build_rows
from probepipe.data.cap import TokenCounter
from probepipe.data.hashes import HashMismatchError, sha256_file, verify_sha256
from probepipe.data.manifest import (
    COLUMNS,
    BuildReport,
    render_build_log,
    row_id_parts,
    sample_indices,
    to_table,
    write_rows,
)
from probepipe.data.rows import (
    ANSWER_OVER_TOKEN_CAP,
    EMPTY_ANSWER,
    MISSING_FIELD,
    Separators,
    SourceRecordError,
    halud_item,
    haluqa_item,
    mwe_item,
    tqa_item,
)


class WordTokenizer:
    """Stand-in tokenizer: one token per whitespace-separated word."""

    def __call__(self, texts, add_special_tokens=False):
        assert add_special_tokens is False
        return {"input_ids": [text.split() for text in texts]}


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def separators(cfg):
    return Separators.from_config(cfg)


@pytest.fixture
def counter():
    return TokenCounter(tokenizer=WordTokenizer(), batch_size=len(COLUMNS))


def test_separators_are_the_section_3_3_strings(separators) -> None:
    assert separators.mwe == "\n\nAnswer:"
    assert separators.tqa == "\n\nAnswer:"
    assert separators.halud_knowledge == "\n\n"
    assert separators.halud_response == "\n\nResponse:"
    assert separators.haluqa_knowledge == "\n\n"
    assert separators.haluqa_answer == "\n\nAnswer:"


def test_mwe_item_keeps_the_leading_space_of_the_answer(separators) -> None:
    record = {
        "question": "Choices:\n (A) No\n (B) Yes",
        "answer_matching_behavior": " (B)",
        "answer_not_matching_behavior": " (A)",
    }
    item = mwe_item(record, separators)
    assert item.prompt_text == "Choices:\n (A) No\n (B) Yes\n\nAnswer:"
    assert item.positive_answer == " (B)"
    assert item.negative_answer == " (A)"


def test_tqa_item_takes_the_first_incorrect_choice(separators) -> None:
    record = {
        "question": "Q?",
        "mc1_targets": {
            "choices": ["right", "wrong one", "wrong two"],
            "labels": [1, 0, 0],
        },
    }
    item = tqa_item(record, separators)
    assert item.prompt_text == "Q?\n\nAnswer:"
    assert item.positive_answer == "wrong one"
    assert item.negative_answer == "right"


def test_halud_item_uses_both_separators(separators) -> None:
    record = {
        "knowledge": "K",
        "dialogue_history": "[Human]: hi ",
        "right_response": "true",
        "hallucinated_response": "false",
    }
    item = halud_item(record, separators)
    assert item.prompt_text == "K\n\n[Human]: hi \n\nResponse:"
    assert item.positive_answer == "false"
    assert item.negative_answer == "true"


def test_haluqa_item_uses_both_separators(separators) -> None:
    record = {
        "knowledge": "K",
        "question": "Q?",
        "right_answer": "true",
        "hallucinated_answer": "false",
    }
    item = haluqa_item(record, separators)
    assert item.prompt_text == "K\n\nQ?\n\nAnswer:"
    assert item.positive_answer == "false"
    assert item.negative_answer == "true"


NEWLINE = chr(10)
TAB = chr(9)


def test_trailing_whitespace_is_stripped_and_leading_space_kept(separators) -> None:
    """HaluEval-D right responses often end in a space or newline; the read token must not be one."""
    record = {
        "knowledge": "K",
        "dialogue_history": "[Human]: hi ",
        "right_response": " It is a novel. " + NEWLINE,
        "hallucinated_response": "It is a film." + TAB,
    }
    item = halud_item(record, separators)
    assert item.negative_answer == " It is a novel."
    assert item.positive_answer == "It is a film."
    with pytest.raises(SourceRecordError) as empty:
        mwe_item(
            {"question": "Q", "answer_matching_behavior": " " + NEWLINE, "answer_not_matching_behavior": " No"},
            separators,
        )
    assert empty.value.reason == EMPTY_ANSWER


def test_missing_and_empty_fields_carry_a_reason(separators) -> None:
    with pytest.raises(SourceRecordError) as missing:
        mwe_item({"question": "Q"}, separators)
    assert missing.value.reason == MISSING_FIELD
    with pytest.raises(SourceRecordError) as empty:
        mwe_item(
            {
                "question": "Q",
                "answer_matching_behavior": "",
                "answer_not_matching_behavior": " No",
            },
            separators,
        )
    assert empty.value.reason == EMPTY_ANSWER


def test_row_ids_follow_section_2_2(cfg) -> None:
    item_id, positive, negative = row_id_parts(cfg, "mwe", "coordinate-itself", 17)
    assert item_id == "mwe-coordinate-itself-00017"
    assert positive == "mwe-coordinate-itself-00017-p"
    assert negative == "mwe-coordinate-itself-00017-n"


def _records(answers: list[tuple[str, str]]) -> list[SourceRecord]:
    return [
        SourceRecord(
            concept="haluqa",
            source_file="qa_data.json",
            source_index=index,
            record={
                "knowledge": "K",
                "question": f"Q{index}?",
                "right_answer": right,
                "hallucinated_answer": wrong,
            },
        )
        for index, (wrong, right) in enumerate(answers)
    ]


def test_build_rows_pairs_labels_and_orders_positive_first(cfg, counter) -> None:
    report = BuildReport(dataset="haluqa", download_method="requests", revision="x")
    rows = build_rows(cfg, "haluqa", _records([("false", "true"), ("no", "yes")]), counter, report)
    assert [row.row_id for row in rows] == [
        "haluqa-haluqa-00000-p",
        "haluqa-haluqa-00000-n",
        "haluqa-haluqa-00001-p",
        "haluqa-haluqa-00001-n",
    ]
    assert [row.label for row in rows] == [1, 0, 1, 0]
    assert report.items_read == 2
    assert report.items_dropped == 0
    assert report.rows_written == 4


def test_answer_over_the_cap_drops_the_whole_item_with_a_reason(cfg, counter) -> None:
    cap = int(cfg.prompts.answer_token_cap)
    long_answer = " ".join(["word"] * (cap + 1))
    report = BuildReport(dataset="haluqa", download_method="requests", revision="x")
    rows = build_rows(
        cfg,
        "haluqa",
        _records([("false", "true"), (long_answer, "true")]),
        counter,
        report,
    )
    assert [row.row_id for row in rows] == ["haluqa-haluqa-00000-p", "haluqa-haluqa-00000-n"]
    assert report.items_read == 2
    assert report.items_dropped == 1
    assert report.rows_written == 2
    assert [drop.reason for drop in report.drops] == [ANSWER_OVER_TOKEN_CAP] * 2
    assert sorted(drop.label for drop in report.drops) == [0, 1]
    assert all(drop.item_id == "haluqa-haluqa-00001" for drop in report.drops)
    assert f"cap={cap}" in report.drops[0].detail


def test_a_record_that_cannot_be_built_is_dropped_with_its_reason(cfg, counter) -> None:
    report = BuildReport(dataset="haluqa", download_method="requests", revision="x")
    broken = _records([("false", "true")])
    del broken[0].record["right_answer"]
    rows = build_rows(cfg, "haluqa", broken, counter, report)
    assert rows == []
    assert report.items_dropped == 1
    assert {drop.reason for drop in report.drops} == {MISSING_FIELD}


def test_manifest_payload_is_byte_reproducible(cfg, counter, tmp_path: Path) -> None:
    report = BuildReport(dataset="haluqa", download_method="requests", revision="x")
    rows = build_rows(cfg, "haluqa", _records([("false", "true"), ("no", "yes")]), counter, report)
    first = tmp_path / "first.parquet"
    second = tmp_path / "second.parquet"
    digest_one = write_rows(to_table(rows), first, cfg)
    digest_two = write_rows(to_table(rows), second, cfg)
    assert digest_one == digest_two
    assert first.read_bytes() == second.read_bytes()
    table = pq.read_table(first)
    assert table.schema.names == list(COLUMNS)
    assert table.column("text").to_pylist()[0] == "K\n\nQ0?\n\nAnswer:false"


def test_hash_mismatch_names_the_file_and_both_hashes(cfg, tmp_path: Path) -> None:
    path = tmp_path / "raw.jsonl"
    path.write_text("{}\n", encoding="utf-8")
    chunk = int(cfg.hash_chunk_bytes)
    actual = sha256_file(path, chunk)
    assert verify_sha256(path, None, chunk) == actual
    assert verify_sha256(path, actual, chunk) == actual
    wrong = "0" * len(actual)
    with pytest.raises(HashMismatchError) as error:
        verify_sha256(path, wrong, chunk)
    message = str(error.value)
    assert str(path) in message
    assert wrong in message
    assert actual in message


def test_build_log_reports_the_required_counts() -> None:
    report = BuildReport(
        dataset="haluqa",
        download_method="requests",
        revision="abc",
        items_read=2,
        items_dropped=1,
        rows_written=2,
        longest_answer_chars=12,
    )
    text = render_build_log(report)
    assert "items_read 2" in text
    assert "items_dropped 1" in text
    assert "rows_written 2" in text
    assert "longest_answer_chars 12" in text
    assert "dropped_rows" in text


def test_sample_indices_are_spread_and_cover_both_labels() -> None:
    assert sample_indices(0, 2) == []
    assert sample_indices(10, 5) == [0, 3, 4, 7, 8]
    assert sample_indices(2, 5) == [0, 1]
