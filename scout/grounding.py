"""Number grounding guard for LLM-written text.

The brief writer is told to use only numbers from the facts. This module checks
that it did: every number in a sentence must match (within rounding) a number
in the facts, in one of the forms a writer might use (raw, percentage, 'k',
'lakh', 'million'). Unmatched numbers are returned as violations; the writer
gets one retry with the violations listed, and any field that still fails is
replaced by its deterministic fallback sentence.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

_NUM = re.compile(r"(?<![A-Za-z])(\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)")


_ID_KEYS = {"pool_ids", "evidence_posting_ids", "id", "posting_id"}


def _walk(obj: Any) -> Iterable[float]:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        yield float(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k not in _ID_KEYS:          # posting ids are digit strings, not facts
                yield from _walk(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk(v)
    elif isinstance(obj, str):
        for m in _NUM.finditer(obj):
            yield float(m.group(1).replace(",", ""))


def allowed_numbers(facts: dict, extra_text: str = "") -> list[float]:
    base = set(_walk(facts))
    base |= set(_walk(extra_text))
    allowed: set[float] = set()
    for v in base:
        allowed.update({v, v / 1_000, v / 100_000, v / 1_000_000})  # raw, k, lakh, million
        if 0 < v <= 1:
            allowed.add(v * 100)                                      # shares written as %
    return sorted(allowed)


def numbers_in(text: str) -> list[float]:
    return [float(m.group(1).replace(",", "")) for m in _NUM.finditer(text or "")]


def unsupported_numbers(text: str, allowed: list[float]) -> list[float]:
    bad = []
    for x in numbers_in(text):
        if x <= 10 or 1990 <= x <= 2100:   # small counts ("top 5") and years are not claims
            continue
        if not any(abs(x - a) <= max(0.6, 0.015 * a) for a in allowed):
            bad.append(x)
    return bad
