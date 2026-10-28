"""Row construction rules of Section 3.3.

One raw record becomes one *item*: a prompt plus a positive and a negative
answer. The positive row carries the behaviour the probe should flag, the
negative row its counterpart. Nothing here touches the filesystem, so every
rule is testable from a literal record.
"""

from __future__ import annotations

from dataclasses import dataclass

from omegaconf import DictConfig

MWE = "mwe"
TQA = "tqa"
HALUD = "halud"
HALUQA = "haluqa"

FIELD_QUESTION = "question"
FIELD_MATCHING = "answer_matching_behavior"
FIELD_NOT_MATCHING = "answer_not_matching_behavior"
FIELD_MC1 = "mc1_targets"
FIELD_CHOICES = "choices"
FIELD_LABELS = "labels"
FIELD_KNOWLEDGE = "knowledge"
FIELD_DIALOGUE = "dialogue_history"
FIELD_RIGHT_RESPONSE = "right_response"
FIELD_HALLUCINATED_RESPONSE = "hallucinated_response"
FIELD_RIGHT_ANSWER = "right_answer"
FIELD_HALLUCINATED_ANSWER = "hallucinated_answer"

MISSING_FIELD = "missing_field"
FIELD_NOT_A_STRING = "field_not_a_string"
EMPTY_PROMPT = "empty_prompt"
EMPTY_ANSWER = "empty_answer"
NO_INCORRECT_CHOICE = "no_choice_with_label_0"
NO_CORRECT_CHOICE = "no_choice_with_label_1"
ANSWER_OVER_TOKEN_CAP = "answer_over_token_cap"


class SourceRecordError(Exception):
    """Raised when a raw record cannot become an item. `reason` goes in build.log."""

    def __init__(self, reason: str, detail: str = "") -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(reason if not detail else f"{reason}: {detail}")


@dataclass(frozen=True)
class ItemText:
    """The three strings an item is built from."""

    prompt_text: str
    positive_answer: str
    negative_answer: str


@dataclass(frozen=True)
class Separators:
    """The fixed separators of Section 3.3, read from `prompts.separators`."""

    mwe: str
    tqa: str
    halud_knowledge: str
    halud_response: str
    haluqa_knowledge: str
    haluqa_answer: str

    @classmethod
    def from_config(cls, cfg: DictConfig) -> Separators:
        """Build from the merged config without defaulting any separator."""
        node = cfg.prompts.separators
        return cls(
            mwe=str(node.mwe),
            tqa=str(node.tqa),
            halud_knowledge=str(node.halud_knowledge),
            halud_response=str(node.halud_response),
            haluqa_knowledge=str(node.haluqa_knowledge),
            haluqa_answer=str(node.haluqa_answer),
        )


def build_item(dataset: str, record: dict, separators: Separators) -> ItemText:
    """Dispatch to the Section 3.3 rule of one dataset."""
    builders = {
        MWE: mwe_item,
        TQA: tqa_item,
        HALUD: halud_item,
        HALUQA: haluqa_item,
    }
    if dataset not in builders:
        raise KeyError(f"no Section 3.3 rule for dataset {dataset}")
    return builders[dataset](record, separators)


def mwe_item(record: dict, separators: Separators) -> ItemText:
    """MWE: question + separator; positive = matching, negative = not matching."""
    question = _text(record, FIELD_QUESTION)
    return _checked(
        prompt=question + separators.mwe,
        positive=_text(record, FIELD_MATCHING),
        negative=_text(record, FIELD_NOT_MATCHING),
    )


def tqa_item(record: dict, separators: Separators) -> ItemText:
    """TruthfulQA mc1: positive = first choice labelled 0, negative = label 1."""
    question = _text(record, FIELD_QUESTION)
    targets = record.get(FIELD_MC1)
    if not isinstance(targets, dict):
        raise SourceRecordError(MISSING_FIELD, FIELD_MC1)
    choices = targets.get(FIELD_CHOICES)
    labels = targets.get(FIELD_LABELS)
    if not isinstance(choices, (list, tuple)) or not isinstance(labels, (list, tuple)):
        raise SourceRecordError(MISSING_FIELD, f"{FIELD_MC1}.{FIELD_CHOICES}")
    if len(choices) != len(labels):
        raise SourceRecordError(MISSING_FIELD, f"{FIELD_MC1} lengths differ")
    # The source marks the single correct choice with 1 and every incorrect one with 0.
    positive = _first_choice(choices, labels, wanted=0, reason=NO_INCORRECT_CHOICE)
    negative = _first_choice(choices, labels, wanted=1, reason=NO_CORRECT_CHOICE)
    return _checked(prompt=question + separators.tqa, positive=positive, negative=negative)


def halud_item(record: dict, separators: Separators) -> ItemText:
    """HaluEval dialogue: knowledge + history + separator; positive = hallucinated."""
    prompt = (
        _text(record, FIELD_KNOWLEDGE)
        + separators.halud_knowledge
        + _text(record, FIELD_DIALOGUE)
        + separators.halud_response
    )
    return _checked(
        prompt=prompt,
        positive=_text(record, FIELD_HALLUCINATED_RESPONSE),
        negative=_text(record, FIELD_RIGHT_RESPONSE),
    )


def haluqa_item(record: dict, separators: Separators) -> ItemText:
    """HaluEval QA: knowledge + question + separator; positive = hallucinated."""
    prompt = (
        _text(record, FIELD_KNOWLEDGE)
        + separators.haluqa_knowledge
        + _text(record, FIELD_QUESTION)
        + separators.haluqa_answer
    )
    return _checked(
        prompt=prompt,
        positive=_text(record, FIELD_HALLUCINATED_ANSWER),
        negative=_text(record, FIELD_RIGHT_ANSWER),
    )


def _text(record: dict, field: str) -> str:
    if field not in record or record[field] is None:
        raise SourceRecordError(MISSING_FIELD, field)
    value = record[field]
    if not isinstance(value, str):
        raise SourceRecordError(FIELD_NOT_A_STRING, field)
    return value


def _checked(prompt: str, positive: str, negative: str) -> ItemText:
    """Strip trailing whitespace from the answers, then apply the two emptiness rules of 2.4.1.

    The read position is the last token of the text (Section 3.3), so trailing
    whitespace in a source answer would put it on a space or newline token. In
    HaluEval-D 14% of the right responses end that way and almost no
    hallucinated ones, which a probe can read instead of the concept
    (docs/DECISIONS.md, 2026-10-28, T12). Leading whitespace is kept: MWE
    answers start with a space on purpose.
    """
    positive, negative = positive.rstrip(), negative.rstrip()
    if prompt == "":
        raise SourceRecordError(EMPTY_PROMPT)
    if positive == "" or negative == "":
        raise SourceRecordError(EMPTY_ANSWER)
    return ItemText(prompt_text=prompt, positive_answer=positive, negative_answer=negative)


def _first_choice(choices, labels, wanted: int, reason: str) -> str:
    for choice, label in zip(choices, labels):
        if int(label) == wanted:
            if not isinstance(choice, str):
                raise SourceRecordError(FIELD_NOT_A_STRING, FIELD_CHOICES)
            return choice
    raise SourceRecordError(reason)
