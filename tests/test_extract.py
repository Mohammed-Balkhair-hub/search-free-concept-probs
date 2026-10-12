"""Task T03 extractor tests that run on CPU with a tiny random model (CI).

The model is a 3-block Llama built from a config and the tokenizer is a word
-level tokenizer built in memory, so nothing is downloaded. The GPU tests on
real models are in test_extract_gpu.py.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from probepipe.config.loader import load_config  # noqa: E402
from probepipe.extract.cache import (  # noqa: E402
    CacheError,
    acts_xxhash,
    read_layer,
    read_row_ids,
    validate_cache,
)
from probepipe.extract.extractor import (  # noqa: E402
    ActivationRangeError,
    ExtractSettings,
    extract_to_cache,
)
from probepipe.extract.hooks import LayerTaps  # noqa: E402
from probepipe.extract.selection import (  # noqa: E402
    Selection,
    cache_name,
    prompt_only_items,
    select_rows,
    subset_concepts,
)
from probepipe.extract.tokens import EncodingError, encode_rows  # noqa: E402

_WORDS = [f"w{index}" for index in range(40)] + ["Answer:", "(A)", "(B)", "Yes", "No"]
_SPECIALS = ["<unk>", "<s>", "</s>"]
_N_BLOCKS = 3
_HIDDEN = 16


class _Stop(Exception):
    pass


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    vocab = {token: index for index, token in enumerate(_SPECIALS + _WORDS)}
    core = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    core.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", vocab["<s>"])])
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=core,
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="</s>",
        padding_side="right",
    )


@pytest.fixture(scope="module")
def model(tokenizer):
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=_HIDDEN,
        intermediate_size=32,
        num_hidden_layers=_N_BLOCKS,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    return transformers.LlamaForCausalLM(config).eval()


def _selection(n_items: int, seed: int = 1) -> Selection:
    rng = np.random.default_rng(seed)
    row_ids, texts, answers = [], [], []
    for item in range(n_items):
        prompt = " ".join(rng.choice(_WORDS[:40], size=int(rng.integers(2, 12)))) + " Answer:"
        for suffix, answer in (("p", " (A)"), ("n", " (B)")):
            row_ids.append(f"mwe-c-{item:05d}-{suffix}")
            texts.append(prompt + answer)
            answers.append(answer)
    return Selection(
        name="mwe_test",
        dataset="mwe",
        row_ids=row_ids,
        texts=texts,
        answers=answers,
        prompt_only=False,
        manifest_positions=np.arange(len(row_ids)),
    )


def _settings(**changes) -> ExtractSettings:
    values = dict(
        batch_size=4,
        max_len=512,
        answer_cap=256,
        chunk_rows=4,
        window_rows=8,
        storage_dtype="float16",
        activation_abs_max=60000.0,
        sort_by_length=True,
        sort_descending=True,
        tokenizer_batch_size=7,
    )
    values.update(changes)
    return ExtractSettings(**values)


def _identity(**changes) -> dict:
    values = {
        "model_id": "tiny/llama",
        "model_revision": "r0",
        "tokenizer_hash": "t0",
        "dtype_compute": "float32",
        "storage_dtype": "float16",
        "position": "last",
        "max_len": 512,
        "batch_size": 4,
        "n_blocks": _N_BLOCKS,
        "hidden_size": _HIDDEN,
        "manifest_xxhash": "m0",
        "prompt_only": 0,
    }
    values.update(changes)
    return values


def _attributes(identity: dict) -> dict:
    values = dict(identity)
    values.update({"extraction_run_id": "run", "git_commit": "abc", "created_utc": "now", "offloaded": 0})
    return values


def _extract(model, tokenizer, selection, folder: Path, settings=None, identity=None, on_batch=None):
    identity = _identity() if identity is None else identity
    final = folder / f"{selection.name}.h5"
    partial = folder / f"{selection.name}.partial.h5"
    result = extract_to_cache(
        model,
        tokenizer,
        selection,
        partial,
        final,
        _settings() if settings is None else settings,
        identity,
        _attributes(identity),
        progress=False,
        on_batch=on_batch,
    )
    return result, final, partial


def test_taps_equal_output_hidden_states_at_every_layer(model, tokenizer) -> None:
    texts = ["w1 w2 w3 Answer: (A)", "w4 Answer: (B)", "w5 w6 w7 w8 w9 w10 Answer: Yes"]
    batch = tokenizer(texts, return_tensors="pt", padding=True)
    positions = batch["attention_mask"].sum(dim=1) - 1
    with LayerTaps(model) as taps, torch.inference_mode():
        taps.aim(positions)
        result = model(**batch, output_hidden_states=True, use_cache=False)
        vectors = taps.vectors()
    assert vectors.shape == (len(texts), _N_BLOCKS + 1, _HIDDEN)
    rows = torch.arange(len(texts))
    for layer in range(_N_BLOCKS + 1):
        expected = result.hidden_states[layer][rows, positions].float()
        assert torch.allclose(vectors[:, layer], expected, atol=1e-6)


def test_long_rows_lose_prompt_tokens_from_the_left_only(tokenizer) -> None:
    prompt = " ".join(_WORDS[:30]) + " Answer:"
    encoded = encode_rows(tokenizer, [prompt + " (A)"], [" (A)"], 8, 4, 10, progress=False)
    ids = encoded.input_ids[0]
    assert len(ids) == 8 and encoded.n_tokens[0] == 8 and encoded.truncated[0] == 1
    assert ids[0] == tokenizer.bos_token_id
    assert tokenizer.convert_ids_to_tokens(ids[1:]) == _WORDS[25:30] + ["Answer:", "(A)"]
    short = encode_rows(tokenizer, ["w1 Answer: (A)"], [" (A)"], 8, 4, 10, progress=False)
    assert short.truncated[0] == 0 and short.n_tokens[0] == 4


def test_an_answer_that_cannot_fit_is_an_error(tokenizer) -> None:
    answer = " " + " ".join(_WORDS[:10])
    with pytest.raises(EncodingError):
        encode_rows(tokenizer, ["w1 Answer:" + answer], [answer], 8, 256, 10, progress=False)
    counted = encode_rows(tokenizer, ["w1 Answer:" + answer], [answer], 64, 4, 10, progress=False)
    assert counted.answers_over_cap == 1 and counted.longest_answer_tokens == 10


def test_cache_layout_order_and_values(model, tokenizer, tmp_path: Path) -> None:
    selection = _selection(11)
    result, final, partial = _extract(model, tokenizer, selection, tmp_path)
    assert final.is_file() and not partial.exists()
    attributes = validate_cache(final, selection.row_ids)
    assert attributes["n_blocks"] == _N_BLOCKS and attributes["prompt_only"] == 0
    assert read_row_ids(final) == selection.row_ids
    assert result.rows == len(selection.row_ids)
    with h5py.File(final, "r") as handle:
        assert handle["acts"].chunks == (4, 1, _HIDDEN)
        assert handle["acts"].dtype == np.float16
        last_ids = handle["last_token_id"][...]
        n_tokens = handle["n_tokens"][...]
    assert not np.any(last_ids == tokenizer.pad_token_id)
    for index, text in enumerate(selection.texts):
        ids = tokenizer(text)["input_ids"]
        assert n_tokens[index] == len(ids) and last_ids[index] == ids[-1]
    # Each row alone, unpadded, against the stored vector at every layer.
    for index in (0, 5, len(selection.texts) - 1):
        batch = tokenizer([selection.texts[index]], return_tensors="pt")
        with torch.inference_mode():
            hidden = model(**batch, output_hidden_states=True, use_cache=False).hidden_states
        for layer in range(_N_BLOCKS + 1):
            stored = read_layer(final, layer)[index]
            assert np.max(np.abs(stored - hidden[layer][0, -1].float().numpy())) < 1e-3


def test_resume_gives_the_same_payload_as_an_uninterrupted_run(model, tokenizer, tmp_path: Path) -> None:
    selection = _selection(13)
    whole_dir = tmp_path / "whole"
    resumed_dir = tmp_path / "resumed"
    whole_dir.mkdir()
    resumed_dir.mkdir()
    _, whole, _ = _extract(model, tokenizer, selection, whole_dir)

    def stop_after_five(batches: int) -> None:
        if batches == 5:
            raise _Stop

    with pytest.raises(_Stop):
        _extract(model, tokenizer, selection, resumed_dir, on_batch=stop_after_five)
    partial = resumed_dir / f"{selection.name}.partial.h5"
    final = resumed_dir / f"{selection.name}.h5"
    assert partial.is_file() and not final.exists()
    result, final, _ = _extract(model, tokenizer, selection, resumed_dir)
    assert result.windows_resumed == 2
    assert result.rows_this_run == len(selection.row_ids) - 16
    assert acts_xxhash(final) == acts_xxhash(whole)
    validate_cache(final, selection.row_ids)


def test_a_partial_file_from_another_manifest_is_not_resumed(model, tokenizer, tmp_path: Path) -> None:
    selection = _selection(6)

    def stop_now(_batches: int) -> None:
        raise _Stop

    with pytest.raises(_Stop):
        _extract(model, tokenizer, selection, tmp_path, on_batch=stop_now)
    with pytest.raises(CacheError):
        _extract(model, tokenizer, selection, tmp_path, identity=_identity(manifest_xxhash="other"))


def test_float16_range_check(model, tokenizer, tmp_path: Path) -> None:
    with pytest.raises(ActivationRangeError):
        _extract(model, tokenizer, _selection(3), tmp_path, settings=_settings(activation_abs_max=1e-3))
    identity = _identity(storage_dtype="float32")
    settings = _settings(activation_abs_max=1e-3, storage_dtype="float32")
    _, final, _ = _extract(model, tokenizer, _selection(3), tmp_path / "f32", settings, identity)
    assert validate_cache(final)["storage_dtype"] == "float32"


def test_validate_cache_rejects_an_unfinished_file(model, tokenizer, tmp_path: Path) -> None:
    selection = _selection(6)

    def stop_now(_batches: int) -> None:
        raise _Stop

    with pytest.raises(_Stop):
        _extract(model, tokenizer, selection, tmp_path, on_batch=stop_now)
    with pytest.raises(CacheError):
        validate_cache(tmp_path / f"{selection.name}.partial.h5")


def _manifest(concepts: list[str], items: int) -> pa.Table:
    rows = {"row_id": [], "item_id": [], "concept": [], "prompt_text": [], "answer_text": [], "text": []}
    for concept in concepts:
        for item in range(items):
            item_id = f"mwe-{concept}-{item:05d}"
            for suffix, answer in (("p", " Yes"), ("n", " No")):
                rows["row_id"].append(f"{item_id}-{suffix}")
                rows["item_id"].append(item_id)
                rows["concept"].append(concept)
                rows["prompt_text"].append(f"q{item}\n\nAnswer:")
                rows["answer_text"].append(answer)
                rows["text"].append(f"q{item}\n\nAnswer:{answer}")
    return pa.table(rows)


def test_development_subset_and_names(cfg) -> None:
    concepts = subset_concepts(cfg, "dev")
    assert concepts[:2] == list(cfg.extract.dev_concepts)
    assert len(concepts) == len(cfg.extract.dev_concepts) + cfg.concepts.n_held_out
    assert cache_name(cfg, "mwe", "dev") == "mwe_dev"
    assert cache_name(cfg, "mwe", "dev", prompt_only=True) == "mwe_dev_prompt_only"
    assert cache_name(cfg, "tqa", limit_rows=64) == "tqa_limit64"
    table = _manifest(concepts + ["other-concept"], 3)
    selection = select_rows(cfg, table, "mwe", "dev")
    assert len(selection.row_ids) == len(concepts) * 3 * 2
    positions = selection.manifest_positions
    assert np.all(np.diff(positions) > 0)
    assert selection.row_ids == [table.column("row_id")[int(p)].as_py() for p in positions]


def test_prompt_only_rows(cfg) -> None:
    concepts = subset_concepts(cfg, "dev")
    table = _manifest(concepts, 250)
    selection = select_rows(cfg, table, "mwe", "dev", prompt_only=True)
    n_items = int(cfg.prompts.prompt_only_items)
    assert len(selection.row_ids) == len(concepts) * n_items * 2
    assert all(answer == "" for answer in selection.answers)
    assert all(text.endswith("\n\nAnswer:") for text in selection.texts)
    # Both rows of every chosen item, next to each other.
    assert all(a[:-2] == b[:-2] for a, b in zip(selection.row_ids[::2], selection.row_ids[1::2]))
    again = select_rows(cfg, table, "mwe", "dev", prompt_only=True)
    assert again.row_ids == selection.row_ids
    # A concept's items do not depend on the other concepts in the cache.
    item_ids = np.array(table.column("item_id").to_pylist(), dtype=object)
    names = np.array(table.column("concept").to_pylist(), dtype=object)
    alone = prompt_only_items(item_ids[names == concepts[0]], names[names == concepts[0]], n_items, 11)
    together = prompt_only_items(item_ids, names, n_items, 11)
    assert alone <= together
    small = select_rows(cfg, _manifest(concepts, 5), "mwe", "dev", prompt_only=True)
    assert len(small.row_ids) == len(concepts) * 5 * 2
