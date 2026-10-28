"""Task T03 acceptance tests (a) to (f) on real models. Workstation only.

Marked `gpu`, so GitHub Actions skips them. They need CUDA, the built `mwe`
manifest, and Hub access or a filled `HF_HOME` cache. Tests (c) and (d) check
the development caches and are skipped until `scripts/extract.py` has written
them. Test (f) writes an 8 GB file to the pytest temporary folder.
"""

from __future__ import annotations

import functools
import time
from pathlib import Path

import h5py
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from probepipe.config.loader import load_config, repo_root  # noqa: E402
from probepipe.data.hashes import xxhash_file  # noqa: E402
from probepipe.data.manifest import read_rows, rows_path  # noqa: E402
from probepipe.data.registry import load_registry, manifest_versions  # noqa: E402
from probepipe.extract.cache import (  # noqa: E402
    acts_xxhash,
    cache_paths,
    read_layer,
    validate_cache,
)
from probepipe.extract.extractor import ExtractSettings, _pad, extract_to_cache  # noqa: E402
from probepipe.extract.hooks import LayerTaps  # noqa: E402
from probepipe.extract.model import load_model, load_tokenizer, resolve_revision  # noqa: E402
from probepipe.extract.selection import select_rows  # noqa: E402
from probepipe.extract.tokens import encode_rows  # noqa: E402

pytestmark = pytest.mark.gpu

_HOOK_ROWS = 64
_RESUME_ROWS = 448
_RESUME_WINDOW = 64
_KILL_AFTER_BATCHES = 10
_SLAB_ROWS = 92000
_SLAB_SECONDS = 30.0


class _Kill(Exception):
    pass


@pytest.fixture(scope="module")
def cfg():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    return load_config()


@pytest.fixture(scope="module")
def root() -> Path:
    return repo_root()


@pytest.fixture(scope="module")
def manifest(cfg, root):
    path = rows_path(cfg, root, "mwe")
    if not path.is_file():
        pytest.skip("mwe manifest missing; run scripts/build_manifests.py")
    return path


@pytest.fixture(scope="module")
def tinyllama(cfg):
    loaded = load_model(cfg, "tinyllama", resolve_revision(cfg, "tinyllama"))
    yield loaded
    del loaded
    torch.cuda.empty_cache()


def _identity(cfg, model: str, revision: str, settings: ExtractSettings, manifest_hash: str) -> dict:
    spec = cfg.models[model]
    return {
        "model_id": str(spec.hub_id),
        "model_revision": revision,
        "tokenizer_hash": "test",
        "dtype_compute": str(cfg.load.dtype),
        "storage_dtype": settings.storage_dtype,
        "position": str(cfg.extract.position),
        "max_len": settings.max_len,
        "batch_size": settings.batch_size,
        "n_blocks": int(spec.blocks),
        "hidden_size": int(spec.hidden),
        "manifest_xxhash": manifest_hash,
        "prompt_only": 0,
    }


def _extract(cfg, loaded, model, selection, folder: Path, manifest_hash, settings=None, on_batch=None) -> Path:
    settings = ExtractSettings.from_config(cfg, loaded.offloaded) if settings is None else settings
    identity = _identity(cfg, model, loaded.revision, settings, manifest_hash)
    attributes = dict(identity)
    attributes.update({"extraction_run_id": "test", "git_commit": "test", "created_utc": "test", "offloaded": 0})
    final = folder / f"{selection.name}.h5"
    extract_to_cache(
        loaded.model,
        loaded.tokenizer,
        selection,
        folder / f"{selection.name}.partial.h5",
        final,
        settings,
        identity,
        attributes,
        progress=False,
        on_batch=on_batch,
    )
    return final


def test_a_hooks_equal_output_hidden_states_on_tinyllama(cfg, manifest, tinyllama) -> None:
    selection = select_rows(cfg, read_rows(manifest), "mwe", "dev", limit_rows=_HOOK_ROWS)
    encoded = encode_rows(tinyllama.tokenizer, selection.texts, selection.answers, 512, 256, 1000, progress=False)
    batch_size = int(cfg.batch_size_ongpu)
    worst = 0.0
    with LayerTaps(tinyllama.model) as taps, torch.inference_mode():
        for first in range(0, len(encoded.input_ids), batch_size):
            rows = encoded.input_ids[first : first + batch_size]
            input_ids, mask, positions = _pad(rows, tinyllama.tokenizer.pad_token_id, torch)
            taps.aim(positions)
            result = tinyllama.model(
                input_ids=input_ids.cuda(), attention_mask=mask.cuda(), output_hidden_states=True, use_cache=False
            )
            vectors = taps.vectors()
            index = torch.arange(len(rows))
            for layer, hidden in enumerate(result.hidden_states):
                expected = hidden[index.cuda(), positions.cuda()].float().cpu()
                worst = max(worst, float((vectors[:, layer] - expected).abs().max()))
    assert len(result.hidden_states) == int(cfg.models.tinyllama.blocks) + 1
    assert worst <= float(cfg.smoke.hook_max_abs)


def test_b_offload_equivalence_on_qwen05b(cfg, manifest, tmp_path: Path) -> None:
    model = "qwen0.5b"
    selection = select_rows(cfg, read_rows(manifest), "mwe", "dev", limit_rows=_HOOK_ROWS)
    manifest_hash = xxhash_file(manifest, int(cfg.hash_chunk_bytes))
    revision = resolve_revision(cfg, model)
    paths = {}
    for label, max_memory in (
        ("gpu", None),
        ("offload", {0: str(cfg.smoke.equivalence_gpu_memory), "cpu": str(cfg.offload.max_memory_cpu)}),
    ):
        loaded = load_model(cfg, model, revision, max_memory=max_memory)
        if label == "offload":
            assert loaded.blocks_by_device.get("cpu", 0) > 0
        folder = tmp_path / label
        folder.mkdir()
        settings = ExtractSettings.from_config(cfg, offloaded=False)
        paths[label] = _extract(cfg, loaded, model, selection, folder, manifest_hash, settings)
        del loaded
        torch.cuda.empty_cache()
    for layer in range(int(cfg.models[model].blocks) + 1):
        on_gpu = read_layer(paths["gpu"], layer, selection.row_ids)
        offloaded = read_layer(paths["offload"], layer, selection.row_ids)
        cosine = np.sum(on_gpu * offloaded, axis=1) / (
            np.linalg.norm(on_gpu, axis=1) * np.linalg.norm(offloaded, axis=1)
        )
        assert cosine.min() >= float(cfg.reproducibility.cosine_min), layer
        assert np.abs(on_gpu - offloaded).max() <= float(cfg.reproducibility.max_abs_diff), layer


# Every cache that may exist on the workstation: (model, dataset, subset).
_CACHES = [
    ("tinyllama", "mwe", "dev"),
    ("qwen1.5b", "tqa", None),
    ("qwen1.5b", "halud", None),
    ("qwen1.5b", "haluqa", None),
    ("qwen1.5b", "mwe", None),
    ("qwen0.5b", "mwe", None),
]


@functools.lru_cache(maxsize=None)
def _tokenizer(model: str):
    cfg = load_config()
    return load_tokenizer(cfg, model, str(cfg.models[model].revision))


def _selection(cfg, root, model: str, dataset: str, subset, prompt_only: bool):
    manifest = rows_path(cfg, root, dataset)
    if not manifest.is_file():
        pytest.skip(f"{dataset} manifest missing; run scripts/build_manifests.py")
    table = read_rows(manifest)
    selection = select_rows(cfg, table, dataset, subset, prompt_only=prompt_only)
    final, _ = cache_paths(cfg, root, model, selection.name)
    if not final.is_file():
        pytest.skip(f"{model}/{final.name} not extracted yet")
    return manifest, table, selection, final


@pytest.mark.parametrize("prompt_only", [False, True])
@pytest.mark.parametrize(("model", "dataset", "subset"), _CACHES)
def test_c_row_order_equals_the_manifest(cfg, root, model, dataset, subset, prompt_only: bool) -> None:
    manifest, _, selection, final = _selection(cfg, root, model, dataset, subset, prompt_only)
    attributes = validate_cache(final, selection.row_ids)
    # The cache records the manifest it was built from: the current manifest or,
    # after a feature-only update such as T10's, a registered earlier version.
    current = xxhash_file(manifest, int(cfg.hash_chunk_bytes))
    entry = load_registry(root)[manifest.relative_to(root).as_posix()]
    assert entry["xxhash"] == current
    assert attributes["manifest_xxhash"] in manifest_versions(entry)
    assert attributes["prompt_only"] == int(prompt_only)
    assert attributes["model_revision"] == str(cfg.models[model].revision)


@pytest.mark.parametrize("prompt_only", [False, True])
@pytest.mark.parametrize(("model", "dataset", "subset"), _CACHES)
def test_d_last_token_is_the_final_answer_token(cfg, root, model, dataset, subset, prompt_only: bool) -> None:
    _, table, selection, final = _selection(cfg, root, model, dataset, subset, prompt_only)
    with h5py.File(final, "r") as handle:
        last_ids = handle["last_token_id"][...]
    tokenizer = _tokenizer(model)
    assert not np.any(last_ids == tokenizer.pad_token_id)
    assert not np.any(last_ids == tokenizer.eos_token_id)
    # The read token ends the tokenised text and holds its last character. It may
    # reach back across the prompt boundary (HaluEval-QA answers have no leading
    # space, so "Answer:" + "no" is one token ":no"); it is never whitespace.
    source = table.column("prompt_text" if prompt_only else "answer_text").to_pylist()
    texts = table.column("prompt_text" if prompt_only else "text").to_pylist()
    for row, token_id in zip(selection.manifest_positions, last_ids):
        piece = tokenizer.decode([int(token_id)]).strip()
        text, last = texts[int(row)], source[int(row)]
        assert piece and text.endswith(piece) and piece[-1] == last[-1], (row, piece)


def test_e_resume_after_a_kill_matches_an_uninterrupted_run(cfg, manifest, tinyllama, tmp_path: Path) -> None:
    selection = select_rows(cfg, read_rows(manifest), "mwe", "dev", limit_rows=_RESUME_ROWS)
    manifest_hash = xxhash_file(manifest, int(cfg.hash_chunk_bytes))
    base = ExtractSettings.from_config(cfg, offloaded=False)
    settings = ExtractSettings(**{**base.__dict__, "window_rows": _RESUME_WINDOW})
    whole = _extract(cfg, tinyllama, "tinyllama", selection, _folder(tmp_path, "whole"), manifest_hash, settings)

    def kill(batches: int) -> None:
        if batches == _KILL_AFTER_BATCHES:
            raise _Kill

    folder = _folder(tmp_path, "resumed")
    with pytest.raises(_Kill):
        _extract(cfg, tinyllama, "tinyllama", selection, folder, manifest_hash, settings, on_batch=kill)
    assert (folder / f"{selection.name}.partial.h5").is_file()
    resumed = _extract(cfg, tinyllama, "tinyllama", selection, folder, manifest_hash, settings)
    assert acts_xxhash(resumed) == acts_xxhash(whole)


def test_f_one_layer_slab_of_92000_rows_reads_in_under_30_s(cfg, root, tmp_path: Path) -> None:
    spec = cfg.models["qwen1.5b"]
    n_layers = int(spec.blocks) + 1
    hidden = int(spec.hidden)
    real, _ = cache_paths(cfg, root, "qwen1.5b", "mwe")
    path = real if real.is_file() else _synthetic_cache(tmp_path / "slab.h5", n_layers, hidden, cfg)
    started = time.perf_counter()
    slab = read_layer(path, n_layers // 2)
    elapsed = time.perf_counter() - started
    if path != real:
        path.unlink()
    assert slab.dtype == np.float32 and slab.shape[1] == hidden
    assert elapsed < _SLAB_SECONDS, elapsed


def _folder(tmp_path: Path, name: str) -> Path:
    folder = tmp_path / name
    folder.mkdir()
    return folder


def _synthetic_cache(path: Path, n_layers: int, hidden: int, cfg) -> Path:
    chunk = int(cfg.cache.chunk_rows)
    window = int(cfg.extract.window_rows)
    with h5py.File(path, "w") as handle:
        acts = handle.create_dataset(
            "acts", shape=(_SLAB_ROWS, n_layers, hidden), dtype=np.float16, chunks=(chunk, 1, hidden)
        )
        for start in range(0, _SLAB_ROWS, window):
            stop = min(start + window, _SLAB_ROWS)
            acts[start:stop] = np.full((stop - start, n_layers, hidden), start % 7, dtype=np.float16)
    return path
