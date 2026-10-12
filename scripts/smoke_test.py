"""Workstation smoke test. Each of the nine Section 0.11 checks writes PASS or FAIL."""

from __future__ import annotations

import importlib
import importlib.metadata
import inspect
import platform
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from probepipe.config.loader import load_config, repo_root
from probepipe.config.process import configure_process


def main() -> None:
    configure_process()
    root = repo_root()
    cfg = load_config()
    day = datetime.now().strftime("%Y%m%d")
    out_dir = root / "logs" / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    destination = out_dir / f"smoke_{day}.txt"
    lines = [
        _check("1 import libraries", lambda: _imports(cfg)),
        _check("2 gpu visible", lambda: _gpu(cfg)),
        _check("3 bf16 matmul", lambda: _bf16(cfg)),
        _check("4 tinyllama forward", lambda: _tinyllama(cfg)),
        _check("5 qwen7b offload", lambda: _offload_large(cfg)),
        _check("6 offload equivalence", lambda: _offload_equivalence(cfg)),
        _check("7 hdf5 locking", lambda: _hdf5(cfg)),
        _check("8 lockfile", lambda: _lockfile(root, cfg)),
        _check("9 version combinations", lambda: _versions(root)),
    ]
    header = [
        f"date {day}",
        f"python {platform.python_version()}",
        f"platform {platform.platform()}",
        "",
    ]
    destination.write_text("\n".join(header + lines) + "\n", encoding="utf-8")
    print(destination)
    for line in lines:
        print(line)


def _check(name: str, fn) -> str:
    try:
        detail = fn()
    except Exception as exc:
        return f"FAIL {name}: {exc.__class__.__name__}: {exc}"
    return f"PASS {name}: {detail}"


def _imports(cfg) -> str:
    versions = []
    for name in cfg.smoke.import_modules:
        module = importlib.import_module(str(name))
        versions.append(f"{name}={getattr(module, '__version__', 'imported')}")
    return ", ".join(versions)


def _require_cuda(cfg):
    torch = importlib.import_module("torch")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    name = torch.cuda.get_device_name(0)
    if str(cfg.smoke.gpu_name_substring) not in name:
        raise RuntimeError(f"device name {name}")
    gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if gib < float(cfg.smoke.gpu_memory_gib_min):
        raise RuntimeError(f"gpu memory {gib:.2f} GiB")
    return torch


def _gpu(cfg) -> str:
    torch = _require_cuda(cfg)
    name = torch.cuda.get_device_name(0)
    gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    return f"{name} {gib:.2f} GiB cuda {torch.version.cuda}"


def _bf16(cfg) -> str:
    torch = _require_cuda(cfg)
    n = int(cfg.smoke.bf16_matrix_n)
    left = torch.randn(n, n, device="cuda", dtype=torch.float32)
    right = torch.randn(n, n, device="cuda", dtype=torch.float32)
    bf16 = left.to(torch.bfloat16) @ right.to(torch.bfloat16)
    fp32 = left @ right
    # Relative error of the whole matrix (Frobenius norm). An element-wise ratio is
    # unbounded wherever an fp32 entry is near zero, so it fails on any GPU.
    rel = torch.linalg.norm(bf16.float() - fp32) / torch.linalg.norm(fp32)
    value = float(rel.item())
    if value > float(cfg.smoke.bf16_rel_error):
        raise RuntimeError(f"relative error {value}")
    return f"relative error {value:.4e}"


def _load_tokenizer(hub_id: str):
    transformers = importlib.import_module("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained(hub_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _tinyllama(cfg) -> str:
    torch = _require_cuda(cfg)
    transformers = importlib.import_module("transformers")
    spec = cfg.models.tinyllama
    tokenizer = _load_tokenizer(str(spec.hub_id))
    model = transformers.AutoModelForCausalLM.from_pretrained(
        str(spec.hub_id),
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to("cuda")
    model.eval()
    blocks = int(spec.blocks)
    hidden = int(spec.hidden)
    if model.config.num_hidden_layers != blocks or model.config.hidden_size != hidden:
        raise RuntimeError("tinyllama config does not match models.yaml")
    captured = {}

    def make_hook(layer):
        def hook(_module, _inputs, output):
            captured[layer] = output[0] if isinstance(output, tuple) else output

        return hook

    # Layer convention of Section 2.3: layer k equals hidden_states[k]. Layer 0 is the
    # embedding output and layers 1..L-1 are decoder block outputs. transformers applies
    # the final norm before storing hidden_states[L], so layer L is read at the final norm
    # (docs/DECISIONS.md, 2026-10-12).
    modules = [model.model.embed_tokens, *model.model.layers[: blocks - 1], model.model.norm]
    handles = [module.register_forward_hook(make_hook(k)) for k, module in enumerate(modules)]
    length = int(cfg.smoke.tinyllama_tokens)
    tokens = tokenizer(
        " ".join(["smoke"] * length), return_tensors="pt", truncation=True, max_length=length
    )
    tokens = {key: value.to("cuda") for key, value in tokens.items()}
    with torch.no_grad():
        result = model(**tokens, output_hidden_states=True, use_cache=False)
    for handle in handles:
        handle.remove()
    if tokens["input_ids"].shape[-1] != length:
        raise RuntimeError(f"input has {tokens['input_ids'].shape[-1]} tokens, expected {length}")
    if len(result.hidden_states) != blocks + 1:
        raise RuntimeError(f"hidden_states has {len(result.hidden_states)} entries")
    value = 0.0
    for layer in range(blocks + 1):
        error = torch.max(torch.abs(captured[layer].float() - result.hidden_states[layer].float()))
        value = max(value, float(error.item()))
    if value > float(cfg.smoke.hook_max_abs):
        raise RuntimeError(f"hook error {value}")
    return f"blocks {blocks} hidden {hidden} layers 0..{blocks} hook_abs {value:.4e}"


def _forward_with_hooks(model, input_ids, block_numbers):
    torch = importlib.import_module("torch")
    captured = {}

    def make_hook(number):
        def hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            captured[number] = tensor.detach().float().cpu()

        return hook

    handles = []
    for number in block_numbers:
        handles.append(model.model.layers[int(number) - 1].register_forward_hook(make_hook(int(number))))
    with torch.no_grad():
        model(input_ids=input_ids, use_cache=False)
    for handle in handles:
        handle.remove()
    return captured


def _offload_large(cfg) -> str:
    torch = _require_cuda(cfg)
    transformers = importlib.import_module("transformers")
    spec = cfg.models.qwen7b
    tokenizer = _load_tokenizer(str(spec.hub_id))
    del tokenizer
    max_memory = {0: str(cfg.offload.max_memory_gpu), "cpu": str(cfg.offload.max_memory_cpu)}
    model = transformers.AutoModelForCausalLM.from_pretrained(
        str(spec.hub_id),
        torch_dtype=torch.bfloat16,
        device_map="auto",
        max_memory=max_memory,
        low_cpu_mem_usage=True,
    )
    model.eval()
    devices = {str(value) for value in model.hf_device_map.values()}
    if "cpu" not in devices:
        raise RuntimeError(f"device map has no cpu block: {sorted(devices)}")
    batch = int(cfg.smoke.offload_batch)
    length = int(cfg.smoke.offload_tokens)
    input_ids = torch.ones(batch, length, dtype=torch.long)
    captured = _forward_with_hooks(model, input_ids, cfg.smoke.offload_blocks)
    for number, tensor in captured.items():
        if not torch.isfinite(tensor).all() or torch.count_nonzero(tensor) == 0:
            raise RuntimeError(f"block {number} hidden state is not finite and non-zero")
    peak = torch.cuda.max_memory_allocated() / (1024**3)
    if peak >= float(cfg.smoke.offload_peak_gpu_gib):
        raise RuntimeError(f"peak gpu {peak:.2f} GiB")
    return f"peak_gib {peak:.2f}"


def _last_token_by_block(model, input_ids):
    blocks = range(1, int(model.config.num_hidden_layers) + 1)
    captured = _forward_with_hooks(model, input_ids, blocks)
    last = {}
    for number, tensor in captured.items():
        last[number] = tensor[:, -1, :]
    return last


def _offload_equivalence(cfg) -> str:
    torch = _require_cuda(cfg)
    transformers = importlib.import_module("transformers")
    spec = cfg.models["qwen0.5b"]
    tokenizer = _load_tokenizer(str(spec.hub_id))
    text = "The answer is short."
    rows = int(cfg.smoke.equivalence_rows)
    encoded = tokenizer([text] * rows, return_tensors="pt", padding=True)
    input_ids = encoded["input_ids"]

    def load(max_memory):
        kwargs = {"torch_dtype": torch.bfloat16, "low_cpu_mem_usage": True}
        if max_memory is None:
            model = transformers.AutoModelForCausalLM.from_pretrained(str(spec.hub_id), **kwargs)
            return model.to("cuda").eval()
        model = transformers.AutoModelForCausalLM.from_pretrained(
            str(spec.hub_id),
            device_map="auto",
            max_memory=max_memory,
            **kwargs,
        )
        return model.eval()

    gpu_model = load(None)
    gpu_states = _last_token_by_block(gpu_model, input_ids.to("cuda"))
    del gpu_model
    torch.cuda.empty_cache()
    off_memory = {0: str(cfg.smoke.equivalence_gpu_memory), "cpu": str(cfg.offload.max_memory_cpu)}
    off_model = load(off_memory)
    off_states = _last_token_by_block(off_model, input_ids)
    worst_cos = 1.0
    worst_abs = 0.0
    for number, gpu_tensor in gpu_states.items():
        other = off_states[number]
        cosine = torch.nn.functional.cosine_similarity(gpu_tensor, other, dim=-1).min().item()
        gap = torch.max(torch.abs(gpu_tensor - other)).item()
        worst_cos = min(worst_cos, float(cosine))
        worst_abs = max(worst_abs, float(gap))
        if cosine < float(cfg.reproducibility.cosine_min) or gap > float(cfg.reproducibility.max_abs_diff):
            raise RuntimeError(f"block {number} cosine {cosine} abs {gap}")
    return f"min cosine {worst_cos:.6f} max abs {worst_abs:.4e}"


def _hdf5(cfg) -> str:
    h5py = importlib.import_module("h5py")
    numpy = importlib.import_module("numpy")
    width = int(cfg.smoke.long_path_chars)
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        name = "a" * max(width - len(str(folder)) - 1, 1)
        (folder / name).write_text("ok", encoding="utf-8")
        path = folder / "cache.h5"
        payload = numpy.zeros((4, 2, 3), dtype=numpy.float16)
        with h5py.File(path, "w") as handle:
            handle.create_dataset("acts", data=payload, chunks=(2, 1, 3))
        with h5py.File(path, "r") as handle:
            slab = handle["acts"][:2, 0, :]
            if tuple(slab.shape) != (2, 3):
                raise RuntimeError("chunk shape")
        writer = h5py.File(path, "a")
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import h5py, sys; h5py.File(sys.argv[1], 'a').close()",
                    str(path),
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0:
                raise RuntimeError("second writer was allowed to open the file")
        finally:
            writer.close()
    return f"long path chars {width}; second writer rejected"


def _pins(path: Path) -> dict[str, str]:
    pins = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#") or "==" not in text:
            continue
        name, version = text.split("==", 1)
        pins[name.strip()] = version.strip()
    return pins


def _lockfile(root: Path, cfg) -> str:
    pinned = _pins(root / str(cfg.env.lockfile))
    installed = {}
    for dist in importlib.metadata.distributions():
        key = dist.metadata["Name"].lower().replace("_", "-")
        installed[key] = dist.version
    missing = []
    mismatch = []
    for name, version in pinned.items():
        key = name.lower().replace("_", "-")
        if key not in installed:
            missing.append(name)
        elif installed[key] != version:
            mismatch.append(name)
    if missing or mismatch:
        raise RuntimeError(f"missing {len(missing)}; mismatch {len(mismatch)}")
    return f"{len(pinned)} packages match"


def _versions(root: Path) -> str:
    from omegaconf import OmegaConf

    pins = _pins(root / "env" / "requirements.lock.txt")
    for package, module_name in (
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("scipy", "scipy"),
        ("pyarrow", "pyarrow"),
    ):
        importlib.import_module(module_name)
        version = importlib.metadata.version(package)
        if package in pins and pins[package] != version:
            raise RuntimeError(f"{package} {version} != {pins[package]}")
    for module_name in ("tokenizers", "fsspec", "huggingface_hub"):
        importlib.import_module(module_name)
    OmegaConf.load(root / "configs" / "base.yaml")
    sklearn_linear = importlib.import_module("sklearn.linear_model")
    if "C" not in sklearn_linear.LogisticRegression().get_params():
        raise RuntimeError("LogisticRegression has no C")
    wilcoxon = importlib.import_module("scipy").stats.wilcoxon
    if "method" not in inspect.signature(wilcoxon).parameters:
        raise RuntimeError("wilcoxon has no method argument")
    return "imports and one-line checks passed"


if __name__ == "__main__":
    main()
