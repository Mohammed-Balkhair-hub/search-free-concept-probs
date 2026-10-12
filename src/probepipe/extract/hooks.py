"""Forward hooks that read one hidden state per row at every layer (Section 2.3).

Layer 0 is the embedding output and layers 1 to L-1 are decoder block outputs.
transformers applies the final norm before it stores `hidden_states[L]`, so
layer L is read at the final norm module; every layer k then equals
`hidden_states[k]` (docs/DECISIONS.md, 2026-10-12). Hooks are used instead of
`output_hidden_states` because they work the same way under CPU offloading
(Section 0.6).
"""

from __future__ import annotations


class HookError(Exception):
    """Raised when a model does not have the expected modules or a hook did not fire."""


def decoder_of(model):
    """The decoder stack (`model.model` for a causal LM) with embedding, blocks and norm."""
    base = getattr(model, "model", model)
    for name in ("embed_tokens", "layers", "norm"):
        if not hasattr(base, name):
            raise HookError(f"{type(base).__name__} has no {name}")
    return base


class LayerTaps:
    """Hooks on the embedding, decoder blocks 1..L-1 and the final norm.

    Use as a context manager. Before each forward pass, `aim` sets the read
    position of every row in the batch; after it, `vectors` returns the
    gathered hidden states as a float32 CPU tensor of shape (batch, L+1, D).
    """

    def __init__(self, model) -> None:
        base = decoder_of(model)
        blocks = list(base.layers)
        self.n_blocks = len(blocks)
        self._modules = [base.embed_tokens, *blocks[: self.n_blocks - 1], base.norm]
        self._captured: dict = {}
        self._positions = None
        self._handles: list = []

    def __enter__(self) -> "LayerTaps":
        for layer, module in enumerate(self._modules):
            self._handles.append(module.register_forward_hook(self._make_hook(layer)))
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def aim(self, positions) -> None:
        """Set the read position of each row for the next forward pass."""
        self._positions = positions
        self._captured = {}

    def vectors(self):
        """The hidden states gathered by the last forward pass, (batch, L+1, D)."""
        import torch

        missing = [layer for layer in range(len(self._modules)) if layer not in self._captured]
        if missing:
            raise HookError(f"hooks did not fire for layers {missing}")
        return torch.stack([self._captured[layer] for layer in range(len(self._modules))], dim=1)

    def _make_hook(self, layer: int):
        import torch

        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if self._positions is None:
                raise HookError("aim() was not called before the forward pass")
            index = self._positions.to(hidden.device)
            rows = torch.arange(hidden.shape[0], device=hidden.device)
            self._captured[layer] = hidden[rows, index].detach().float().cpu()

        return hook
