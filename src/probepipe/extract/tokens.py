"""Tokenisation of cache rows (Section 3.3).

Each row's `text` goes through the model's own tokenizer with its default
special tokens. A row longer than `max_len` loses tokens from the left of the
prompt only: the leading special tokens stay, and the answer, which the manifest
caps at 256 tokens, is never cut. The read position is the last token.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from tqdm import tqdm


class EncodingError(Exception):
    """Raised when a row cannot be tokenised under the Section 3.3 rules."""


@dataclass(frozen=True)
class Encoded:
    """Token IDs per row, plus the per-row values stored in the cache."""

    input_ids: list[list[int]]
    n_tokens: np.ndarray
    truncated: np.ndarray
    answers_over_cap: int
    longest_answer_tokens: int


def encode_rows(
    tokenizer,
    texts: list[str],
    answers: list[str],
    max_len: int,
    answer_cap: int,
    batch_size: int,
    progress: bool = True,
) -> Encoded:
    """Tokenise rows and left-truncate prompts that do not fit in `max_len`."""
    input_ids: list[list[int]] = []
    truncated: list[int] = []
    leads: list[int] = []
    bar = tqdm(total=len(texts), desc="tokenise", unit="row", disable=not progress, dynamic_ncols=True)
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        encoded = tokenizer(batch, add_special_tokens=True, return_special_tokens_mask=True)
        for ids, mask in zip(encoded["input_ids"], encoded["special_tokens_mask"]):
            if not ids or mask[-1]:
                raise EncodingError("the tokenizer ends a row with a special token, not a text token")
            lead = _leading_specials(mask)
            leads.append(lead)
            if len(ids) > max_len:
                keep = max_len - lead
                ids = list(ids[:lead]) + list(ids[len(ids) - keep :])
                truncated.append(1)
            else:
                ids = list(ids)
                truncated.append(0)
            input_ids.append(ids)
        bar.update(len(batch))
    bar.close()
    over_cap, longest = _check_answers(tokenizer, answers, leads, max_len, answer_cap, batch_size)
    return Encoded(
        input_ids=input_ids,
        n_tokens=np.array([len(ids) for ids in input_ids], dtype=np.int32),
        truncated=np.array(truncated, dtype=np.uint8),
        answers_over_cap=over_cap,
        longest_answer_tokens=longest,
    )


def _leading_specials(mask: list[int]) -> int:
    count = 0
    for flag in mask:
        if not flag:
            break
        count += 1
    return count


def _check_answers(
    tokenizer,
    answers: list[str],
    leads: list[int],
    max_len: int,
    answer_cap: int,
    batch_size: int,
) -> tuple[int, int]:
    """Re-check the answer cap with this model's tokenizer (T02 used the main model's).

    An answer over the cap is only counted, for the run log. An answer that
    cannot fit in `max_len` next to the leading special tokens is an error,
    because truncation would have to cut it.
    """
    over_cap = 0
    longest = 0
    for start in range(0, len(answers), batch_size):
        batch = answers[start : start + batch_size]
        if not any(batch):
            continue
        counts = [len(ids) for ids in tokenizer(batch, add_special_tokens=False)["input_ids"]]
        for offset, count in enumerate(counts):
            longest = max(longest, count)
            if count > answer_cap:
                over_cap += 1
            if count > max_len - leads[start + offset]:
                raise EncodingError(f"row {start + offset}: answer of {count} tokens does not fit in {max_len}")
    return over_cap, longest
