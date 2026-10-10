"""Download the four sources of Section 3.2 into `data/raw/`, hash-checked.

One download method per source, exactly as the source is published:
`huggingface-hub` file download for the MWE mirror, `datasets` for TruthfulQA,
`requests` for the two HaluEval files. Every file's SHA-256 is recorded in
`configs/datasets.yaml` (`configs/concepts.yaml` for the 46 MWE files) and a
later build refuses to proceed when a hash differs.

Nothing in `data/raw/` is ever modified: a file whose hash already matches is
left untouched, and a download writes to `<name>.partial` and renames.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from omegaconf import DictConfig

from probepipe.data.hashes import verify_sha256
from probepipe.data.rows import HALUD, HALUQA, MWE, TQA

VIA_HUB = "huggingface-hub"
VIA_DATASETS = "datasets"
VIA_REQUESTS = "requests"
VIA_FALLBACK = "requests-github-raw"

_PARTIAL_SUFFIX = ".partial"


@dataclass(frozen=True)
class RawFile:
    """One file in `data/raw/`, with the hash that gates every later read."""

    dataset: str
    name: str
    path: Path
    sha256: str
    via: str
    config_key: str
    fallback_used: bool = False


class DownloadError(Exception):
    """Raised when a source cannot be fetched by its method or its fallback."""


def raw_dir(cfg: DictConfig, root: Path, dataset: str) -> Path:
    """`data/raw/<dataset>/`, created if missing."""
    path = root / str(cfg.data.raw_dirname) / dataset
    path.mkdir(parents=True, exist_ok=True)
    return path


def download_dataset(cfg: DictConfig, root: Path, dataset: str, log) -> list[RawFile]:
    """Fetch one dataset's raw files and return them with their hashes."""
    if dataset == MWE:
        return download_mwe(cfg, root, log)
    if dataset == TQA:
        return [download_tqa(cfg, root, log)]
    if dataset in (HALUD, HALUQA):
        return [download_haluheval(cfg, root, dataset, log)]
    raise DownloadError(f"no Section 3.2 download method for dataset {dataset}")


def download_mwe(cfg: DictConfig, root: Path, log) -> list[RawFile]:
    """One `.jsonl` per concept from the Hub mirror, GitHub raw as the fallback.

    The file is stored under the lower-case concept name of `concepts.yaml` so
    that every path obeys the `[a-z0-9._-]` rule of Section 0.7; the upstream
    path stays recorded in `concepts.yaml`.
    """
    spec = cfg.datasets[MWE]
    chunk = int(cfg.hash_chunk_bytes)
    target_dir = raw_dir(cfg, root, MWE)
    files: list[RawFile] = []
    for index, entry in enumerate(cfg.concepts.entries):
        concept = str(entry.name)
        source_path = str(entry.source_path)
        name = str(spec.raw_filename_template).format(concept=concept)
        target = target_dir / name
        expected = None if entry.sha256 is None else str(entry.sha256)
        if target.is_file():
            digest = verify_sha256(target, expected, chunk)
            recorded = entry.get("download_via")
            via = str(spec.download) if recorded is None else str(recorded)
            files.append(_raw(MWE, name, target, digest, via, concept, via == VIA_FALLBACK))
            continue
        via, fallback = _fetch_mwe_file(cfg, spec, source_path, target, log)
        digest = verify_sha256(target, expected, chunk)
        files.append(_raw(MWE, name, target, digest, via, concept, fallback))
        log.info("mwe downloaded %s %s %s %s", index, concept, via, digest)
    return files


def download_tqa(cfg: DictConfig, root: Path, log) -> RawFile:
    """TruthfulQA `multiple_choice` validation parquet at the pinned revision."""
    spec = cfg.datasets[TQA]
    name = str(spec.raw_filename)
    target = raw_dir(cfg, root, TQA) / name
    chunk = int(cfg.hash_chunk_bytes)
    expected = None if spec.sha256 is None else str(spec.sha256)
    if target.is_file():
        digest = verify_sha256(target, expected, chunk)
        return _raw(TQA, name, target, digest, str(spec.download), TQA)
    from huggingface_hub import hf_hub_download

    cached = hf_hub_download(
        repo_id=str(spec.hub_id),
        filename=str(spec.hub_file),
        repo_type="dataset",
        revision=str(spec.hub_revision),
    )
    _place(Path(cached), target)
    digest = verify_sha256(target, expected, chunk)
    log.info("tqa downloaded %s %s", name, digest)
    return _raw(TQA, name, target, digest, VIA_DATASETS, TQA)


def download_haluheval(cfg: DictConfig, root: Path, dataset: str, log) -> RawFile:
    """One HaluEval JSON file from the GitHub raw URL pinned in datasets.yaml."""
    spec = cfg.datasets[dataset]
    name = str(spec.raw_filename)
    target = raw_dir(cfg, root, dataset) / name
    chunk = int(cfg.hash_chunk_bytes)
    expected = None if spec.sha256 is None else str(spec.sha256)
    if target.is_file():
        digest = verify_sha256(target, expected, chunk)
        return _raw(dataset, name, target, digest, str(spec.download), dataset)
    _get(cfg, str(spec.url), target)
    digest = verify_sha256(target, expected, chunk)
    log.info("%s downloaded %s %s", dataset, name, digest)
    return _raw(dataset, name, target, digest, VIA_REQUESTS, dataset)


def _fetch_mwe_file(
    cfg: DictConfig,
    spec: DictConfig,
    source_path: str,
    target: Path,
    log,
) -> tuple[str, bool]:
    """Hub download, falling back to the pinned GitHub raw URL when absent."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    try:
        cached = hf_hub_download(
            repo_id=str(spec.hub_repo),
            filename=source_path,
            repo_type="dataset",
            revision=str(spec.hub_revision),
        )
    except EntryNotFoundError:
        url = str(spec.fallback_url_template).format(
            repo=str(spec.fallback_repo),
            commit=str(spec.fallback_commit),
            path=source_path,
        )
        log.warning("hub mirror is missing %s; using the fallback %s", source_path, url)
        _get(cfg, url, target)
        return VIA_FALLBACK, True
    _place(Path(cached), target)
    return VIA_HUB, False


def _get(cfg: DictConfig, url: str, target: Path) -> None:
    """Stream one URL to `target` through a `.partial` file."""
    import requests

    partial = target.with_name(target.name + _PARTIAL_SUFFIX)
    timeout = int(cfg.data.download_timeout_seconds)
    chunk = int(cfg.data.download_chunk_bytes)
    with requests.get(url, stream=True, timeout=timeout) as response:
        if response.status_code != requests.codes.ok:
            raise DownloadError(f"{url}: HTTP {response.status_code}")
        with partial.open("wb") as handle:
            for block in response.iter_content(chunk_size=chunk):
                if block:
                    handle.write(block)
    partial.replace(target)


def _place(cached: Path, target: Path) -> None:
    """Copy a Hub cache entry into `data/raw/` through a `.partial` file."""
    partial = target.with_name(target.name + _PARTIAL_SUFFIX)
    shutil.copyfile(cached, partial)
    partial.replace(target)


def _raw(
    dataset: str,
    name: str,
    path: Path,
    digest: str,
    via: str,
    config_key: str,
    fallback: bool = False,
) -> RawFile:
    return RawFile(
        dataset=dataset,
        name=name,
        path=path,
        sha256=digest,
        via=via,
        config_key=config_key,
        fallback_used=fallback,
    )
