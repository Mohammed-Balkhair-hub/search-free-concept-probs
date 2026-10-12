"""Model and tokenizer loading with the Section 3.1 settings.

Every load passes a pinned Hub revision. When `models.yaml` has none yet, the
current commit of the model's main branch is resolved and, for an extraction
run, written back to `models.yaml` (and mirrored into `base.yaml`), so later
loads cannot pick up a silent upstream change.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import xxhash
import yaml
from omegaconf import DictConfig

from probepipe.data.config_record import mirror_into_base

_MODELS_FILE = "models.yaml"
_CONFIGS = "configs"
_OFFLOAD = "gpu_cpu_offload"
_EOS_IF_MISSING = "eos_if_missing"
_CUDA = "cuda"
_CPU = "cpu"
_BLOCK_PREFIX = "model.layers."


class ModelLoadError(Exception):
    """Raised when a model cannot be loaded under the Section 3.1 settings."""


@dataclass
class LoadedModel:
    """A model ready for extraction, and where its blocks sit."""

    model: object
    tokenizer: object
    revision: str
    offloaded: bool
    blocks_by_device: dict[str, int]


def resolve_revision(cfg: DictConfig, model: str, root: Path | None = None, record: bool = False) -> str:
    """The pinned revision of a model; resolve and optionally record it when unset."""
    spec = cfg.models[model]
    if spec.revision not in (None, ""):
        return str(spec.revision)
    from huggingface_hub import HfApi

    revision = str(HfApi().model_info(str(spec.hub_id), revision=str(cfg.extract.revision_ref)).sha)
    if record:
        if root is None:
            raise ModelLoadError("recording a revision needs the repository root")
        record_model_revision(Path(root), model, revision)
    return revision


def record_model_revision(root: Path, model: str, revision: str) -> None:
    """Write `models.<model>.revision` into models.yaml and mirror it into base.yaml."""
    path = root / _CONFIGS / _MODELS_FILE
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    entry = document["models"].get(model)
    if entry is None:
        raise ModelLoadError(f"{_MODELS_FILE} has no model {model}")
    if entry.get("revision") == revision:
        return
    entry["revision"] = revision
    text = yaml.safe_dump(
        document,
        sort_keys=False,
        default_flow_style=False,
        allow_unicode=True,
        width=sys.maxsize,
    )
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    mirror_into_base(root)


def load_tokenizer(cfg: DictConfig, model: str, revision: str):
    """The model's tokenizer with right padding and a pad token (Section 3.1)."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(cfg.models[model].hub_id), revision=revision)
    tokenizer.padding_side = str(cfg.prompts.padding_side)
    if tokenizer.pad_token is None:
        if str(cfg.load.pad_token) != _EOS_IF_MISSING:
            raise ModelLoadError(f"unknown pad_token rule {cfg.load.pad_token}")
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def tokenizer_hash(cfg: DictConfig, model: str, revision: str) -> str:
    """xxhash over the tokenizer files of the pinned revision, by file name."""
    from huggingface_hub import snapshot_download

    folder = Path(
        snapshot_download(
            str(cfg.models[model].hub_id),
            revision=revision,
            allow_patterns=[str(name) for name in cfg.extract.tokenizer_files],
        )
    )
    hasher = xxhash.xxh64()
    found = 0
    for name in sorted(str(item) for item in cfg.extract.tokenizer_files):
        path = folder / name
        if path.is_file():
            hasher.update(name.encode("utf-8"))
            hasher.update(path.read_bytes())
            found += 1
    if found == 0:
        raise ModelLoadError(f"no tokenizer files found for {model} at {revision}")
    return hasher.hexdigest()


def load_model(
    cfg: DictConfig,
    model: str,
    revision: str,
    max_memory: dict | None = None,
) -> LoadedModel:
    """Load in bf16, evaluation mode, no gradient, KV cache off (Section 3.1).

    Models whose placement is `gpu_cpu_offload` (or any load given `max_memory`)
    use `device_map` with the GPU and CPU budgets of `offload`; the others go
    whole onto the GPU.
    """
    import torch
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available():
        raise ModelLoadError("CUDA is not available")
    spec = cfg.models[model]
    kwargs = {
        "revision": revision,
        "torch_dtype": getattr(torch, str(cfg.load.dtype)),
        "low_cpu_mem_usage": bool(cfg.load.low_cpu_mem_usage),
        "attn_implementation": str(cfg.load.attn_implementation),
    }
    offloaded = max_memory is not None or str(spec.placement) == _OFFLOAD
    if offloaded:
        if max_memory is None:
            max_memory = {0: str(cfg.offload.max_memory_gpu), _CPU: str(cfg.offload.max_memory_cpu)}
        loaded = AutoModelForCausalLM.from_pretrained(
            str(spec.hub_id),
            device_map=str(cfg.offload.device_map),
            max_memory=max_memory,
            **kwargs,
        )
    else:
        loaded = AutoModelForCausalLM.from_pretrained(str(spec.hub_id), **kwargs).to(_CUDA)
    loaded.eval()
    loaded.requires_grad_(bool(cfg.load.gradient))
    loaded.config.use_cache = bool(cfg.load.use_cache)
    n_blocks = int(loaded.config.num_hidden_layers)
    if n_blocks != int(spec.blocks) or int(loaded.config.hidden_size) != int(spec.hidden):
        raise ModelLoadError(f"{model} config does not match models.yaml")
    return LoadedModel(
        model=loaded,
        tokenizer=load_tokenizer(cfg, model, revision),
        revision=revision,
        offloaded=offloaded,
        blocks_by_device=blocks_by_device(loaded, n_blocks),
    )


def blocks_by_device(model, n_blocks: int) -> dict[str, int]:
    """How many decoder blocks sit on each device, from the accelerate device map."""
    device_map = getattr(model, "hf_device_map", None)
    counts: dict[str, int] = {}
    for block in range(n_blocks):
        name = f"{_BLOCK_PREFIX}{block}"
        device = _device_of(device_map, name) if device_map else str(next(model.parameters()).device)
        label = _CPU if device in (_CPU, "disk") else _CUDA
        counts[label] = counts.get(label, 0) + 1
    return counts


def _device_of(device_map: dict, name: str) -> str:
    best = None
    for key, device in device_map.items():
        if key == "" or name == key or name.startswith(key + "."):
            if best is None or len(key) > len(best[0]):
                best = (key, device)
    if best is None:
        raise ModelLoadError(f"{name} is not in the device map")
    return str(best[1])
