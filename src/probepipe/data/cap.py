"""The 256-token answer cap of Section 3.3, measured with one fixed tokenizer.

The cap uses the main model's tokenizer (`data.answer_cap_model`) at a pinned
revision so the manifest stays model-independent; the extractor re-checks the
cap per model (Task T03). Prompt lengths are counted too, but a long prompt is
never dropped: left truncation handles it downstream (Section 9), so only the
count goes in `build.log`.
"""

from __future__ import annotations

from dataclasses import dataclass

from omegaconf import DictConfig


@dataclass(frozen=True)
class TokenCounter:
    """Token counts of answer and prompt strings, batched for speed."""

    tokenizer: object
    batch_size: int

    def count(self, texts: list[str]) -> list[int]:
        """Token count of each string, without the tokenizer's special tokens."""
        counts: list[int] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            if not batch:
                continue
            encoded = self.tokenizer(batch, add_special_tokens=False)
            counts.extend(len(ids) for ids in encoded["input_ids"])
        return counts


def load_token_counter(cfg: DictConfig) -> TokenCounter:
    """Load the pinned tokenizer named by `data.answer_cap_model`."""
    from transformers import AutoTokenizer

    short = str(cfg.data.answer_cap_model)
    hub_id = str(cfg.models[short].hub_id)
    revision = str(cfg.data.answer_cap_tokenizer_revision)
    tokenizer = AutoTokenizer.from_pretrained(hub_id, revision=revision)
    return TokenCounter(tokenizer=tokenizer, batch_size=int(cfg.data.tokenizer_batch_size))


def answer_cap(cfg: DictConfig) -> int:
    """`max_answer_tokens` = 256 (Section 3.3, `prompts.answer_token_cap`)."""
    return int(cfg.prompts.answer_token_cap)


def prompt_limit(cfg: DictConfig) -> int:
    """`max_len` = 512 tokens (Section 3.3, `prompts.max_len`)."""
    return int(cfg.prompts.max_len)
