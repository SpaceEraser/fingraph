# pyright: reportMissingTypeStubs=false, reportMissingImports=false
from __future__ import annotations

import re
from typing import Optional

from rapidfuzz import process, fuzz  # pyright: ignore[reportMissingTypeStubs]


_STORE_ID_PATTERNS = [
    re.compile(r"\b#?\d{3,6}\b"),  # numeric store/location ids
    re.compile(r"\b(ON|QC|BC|AB|MB|SK|NS|NB|NL|PE|YT|NT|NU)\b", re.I),  # provinces
]

_PUNCT = re.compile(r"[^a-z0-9\s&]+")
_WS = re.compile(r"\s+")


def canonicalize_merchant(text: Optional[str]) -> str:
    t = (text or "").lower()
    t = t.replace("\u2019", "'")
    # Strip common prefixes/suffixes and IDs
    t = re.sub(
        r"\b(auth|purchase|pos|e-?transfer|interac|visa|mastercard|debit)\b", " ", t
    )
    for pat in _STORE_ID_PATTERNS:
        t = pat.sub(" ", t)
    t = _PUNCT.sub(" ", t)
    t = _WS.sub(" ", t).strip()
    return t


def resolve_synonym(canonical: str, known: list[str], min_score: int = 92) -> str:
    if not known:
        return canonical
    match = process.extractOne(canonical, known, scorer=fuzz.token_sort_ratio)
    if match and match[1] >= min_score:
        return match[0]
    return canonical
