"""Numeric literals under src/ stay inside the T01 allow-list."""

from __future__ import annotations

import tokenize
from pathlib import Path

from probepipe.config.loader import repo_root

_ALLOWED = {"0", "1", "2", "0.5"}
_ALLOWED_SIGNED = {"-1"}
_SKIP = {
    tokenize.NL,
    tokenize.NEWLINE,
    tokenize.INDENT,
    tokenize.DEDENT,
    tokenize.COMMENT,
    tokenize.ENCODING,
    tokenize.ENDMARKER,
    tokenize.NL,
}


def _offending(path: Path) -> list[str]:
    found: list[str] = []
    with path.open("rb") as handle:
        tokens = list(tokenize.tokenize(handle.readline))
    previous = None
    for token in tokens:
        if token.type in _SKIP:
            if token.type in (tokenize.NL, tokenize.NEWLINE):
                previous = None
            continue
        if token.type == tokenize.NUMBER:
            if previous is not None and previous.type == tokenize.OP and previous.string == "-":
                literal = "-" + token.string
                allowed = literal in _ALLOWED_SIGNED
            else:
                literal = token.string
                allowed = literal in _ALLOWED
            if not allowed:
                line, column = token.start
                found.append(f"{path}:{line}:{column} {literal}")
        previous = token
    return found


def test_numeric_literals_are_allow_listed() -> None:
    root = repo_root() / "src"
    found: list[str] = []
    for path in sorted(root.rglob("*.py")):
        found.extend(_offending(path))
    assert found == []
