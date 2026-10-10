"""Data loaders, row construction and row manifests (Task T02)."""

from probepipe.data.build import build_all, build_dataset
from probepipe.data.cap import TokenCounter, load_token_counter
from probepipe.data.config_record import mirror_into_base, record_raw_hashes
from probepipe.data.download import DownloadError, RawFile, download_dataset
from probepipe.data.hashes import HashMismatchError, sha256_file, verify_sha256, xxhash_file
from probepipe.data.manifest import (
    COLUMNS,
    BuildReport,
    Drop,
    Row,
    build_log_path,
    render_build_log,
    rows_path,
    to_table,
    write_rows,
)
from probepipe.data.rows import ItemText, Separators, SourceRecordError, build_item

__all__ = [
    "COLUMNS",
    "BuildReport",
    "DownloadError",
    "Drop",
    "HashMismatchError",
    "ItemText",
    "RawFile",
    "Row",
    "Separators",
    "SourceRecordError",
    "TokenCounter",
    "build_all",
    "build_dataset",
    "build_log_path",
    "download_dataset",
    "load_token_counter",
    "mirror_into_base",
    "record_raw_hashes",
    "render_build_log",
    "rows_path",
    "sha256_file",
    "to_table",
    "verify_sha256",
    "write_rows",
    "xxhash_file",
]
