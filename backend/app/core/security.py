from __future__ import annotations

import re


class UnsafeQueryError(ValueError):
    """Raised when a query attempts to override system behavior."""


_INJECTION_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bignore\s+(previous|above|all)\s+instructions\b",
        r"\bforget\s+(everything|all)\b",
        r"\bsystem\s+prompt\b",
        r"\byou\s+are\s+now\b",
        r"\bact\s+as\b",
        r"\breveal\s+(the\s+)?prompt\b",
    )
]


def sanitise_query(query: str, max_length: int = 500) -> str:
    normalised = " ".join(query.split())
    if not normalised:
        raise UnsafeQueryError("Query is empty.")

    for pattern in _INJECTION_PATTERNS:
        if pattern.search(normalised):
            raise UnsafeQueryError("Query contains disallowed instruction override text.")

    return normalised[:max_length]
