"""Schema and header normalization helpers."""

from __future__ import annotations

import re
from collections.abc import Iterable


class SchemaValidationError(ValueError):
    """Raised when the canonical schema contract is violated."""


def normalize_header_text(header: object) -> str:
    """Normalize a raw Excel header for reliable matching.

    Rules:
    - Remove line breaks.
    - Collapse repeated internal spaces.
    - Trim surrounding whitespace.
    - Preserve visible characters for human-readable column names.
    """

    text = "" if header is None else str(header)
    text = text.replace("\r", " ").replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def header_match_key(header: object) -> str:
    """Build a case-insensitive matching key for header lookup."""

    return normalize_header_text(header).casefold()


def map_headers_to_canonical(
    columns: Iterable[object],
    rename_map: dict[str, str],
) -> tuple[dict[object, str], list[str]]:
    """Map input columns to canonical names using normalized lookup.

    Returns a tuple:
    - rename dictionary suitable for ``DataFrame.rename``.
    - list of unmatched normalized headers for diagnostics.
    """

    normalized_lookup = {header_match_key(k): v for k, v in rename_map.items()}

    rename_dict: dict[object, str] = {}
    unmatched: list[str] = []

    for raw_col in columns:
        key = header_match_key(raw_col)
        canonical = normalized_lookup.get(key)
        if canonical is not None:
            rename_dict[raw_col] = canonical
        else:
            unmatched.append(normalize_header_text(raw_col))

    return rename_dict, unmatched


def find_missing_columns(columns: Iterable[str], required_columns: Iterable[str]) -> list[str]:
    """Return a sorted list of required columns missing from ``columns``."""

    col_set = set(columns)
    return sorted(col for col in required_columns if col not in col_set)
