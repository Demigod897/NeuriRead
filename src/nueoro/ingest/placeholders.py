"""Mask and unmask content the LLM must not change (design §4.2 step 1, R2.2).

inline math → [EQn], citations → [CITn], numbered references → [REFn]. One `Masker` is used per
section so placeholder numbers are unique within the section; its mapping is stored with it.
"""

from __future__ import annotations

import re

PLACEHOLDER = re.compile(r"\[(?:EQ|CIT|REF)\d+\]")

_MATH = re.compile(r"\$\$.+?\$\$|\$[^$\s][^$]*?\$|\\\(.+?\\\)|\\\[.+?\\\]", re.S)
_AUTHOR = r"[A-Z][A-Za-z'\-]+(?:\s+(?:et al\.|and|&)\s*(?:[A-Z][A-Za-z'\-]+)?)?"
_CIT_AUTHOR_YEAR = re.compile(
    rf"\((?:see\s+)?{_AUTHOR},?\s+\d{{4}}[a-z]?(?:;\s*{_AUTHOR},?\s+\d{{4}}[a-z]?)*\)"
)
_CIT_NUMERIC = re.compile(r"\[\d+(?:\s*[,–\-]\s*\d+)*\]")
_REF = re.compile(
    r"\b(?:Figure|Fig\.|Table|Equation|Eq\.|Eqn\.|Section|Sec\.|Box|Appendix)\s*"
    r"\(?[A-Z]?\d+(?:[.\-]\d+)*[a-z]?\)?"
)

# Order matters: math first (it may contain brackets), then citations, then references.
_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("EQ", _MATH),
    ("CIT", _CIT_AUTHOR_YEAR),
    ("CIT", _CIT_NUMERIC),
    ("REF", _REF),
]


class Masker:
    def __init__(self) -> None:
        self.mapping: dict[str, str] = {}
        self._counts: dict[str, int] = {"EQ": 0, "CIT": 0, "REF": 0}

    def mask(self, text: str) -> str:
        for kind, pattern in _RULES:
            text = pattern.sub(lambda m, k=kind: self._token(k, m.group(0)), text)
        return text

    def _token(self, kind: str, original: str) -> str:
        if PLACEHOLDER.fullmatch(original):
            return original  # already a placeholder
        self._counts[kind] += 1
        token = f"[{kind}{self._counts[kind]}]"
        self.mapping[token] = original
        return token


def unmask(text: str, mapping: dict[str, str]) -> str:
    return PLACEHOLDER.sub(lambda m: mapping.get(m.group(0), m.group(0)), text)


def placeholders_in(text: str) -> list[str]:
    return PLACEHOLDER.findall(text)
