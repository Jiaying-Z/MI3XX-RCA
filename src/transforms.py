"""Data standardization and canonical table builders."""

from __future__ import annotations

from collections import OrderedDict
from typing import Iterable

import pandas as pd

from .config import (
    COLUMN_RENAME_MAP,
    DATE_COLUMNS,
    DETAIL_BASE_COLUMNS,
    INTEGER_CODE_COLUMNS,
    NUMERIC_MEASURE_COLUMNS,
    PLACEHOLDER_NULL_REGEX,
    RCA_RETAIN_COLUMNS,
    REQUIRED_PHASE1_COLUMNS,
)
from .schema import (
    SchemaValidationError,
    find_missing_columns,
    map_headers_to_canonical,
    normalize_header_text,
)


def normalize_headers(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with cleaned raw headers.

    This step is intentionally separate from canonical renaming so raw-header
    cleanup and schema mapping remain independently testable.
    """

    out = df.copy()
    out.columns = [normalize_header_text(col) for col in out.columns]
    return out


def _coalesce_duplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Coalesce duplicate column names by taking first non-null value per row."""

    result_data: OrderedDict[str, pd.Series] = OrderedDict()

    for col in df.columns:
        if col in result_data:
            continue
        same_name = df.loc[:, df.columns == col]
        if same_name.shape[1] == 1:
            result_data[col] = same_name.iloc[:, 0]
        else:
            result_data[col] = same_name.bfill(axis=1).iloc[:, 0]

    return pd.DataFrame(result_data)


def rename_columns(df: pd.DataFrame, rename_map: dict[str, str]) -> pd.DataFrame:
    """Rename input columns into canonical names using normalized header matching."""

    rename_dict, _ = map_headers_to_canonical(df.columns, rename_map)
    renamed = df.rename(columns=rename_dict)
    return _coalesce_duplicate_columns(renamed)


def validate_required_columns(df: pd.DataFrame, required_columns: Iterable[str]) -> None:
    """Fail early when required canonical columns are missing."""

    missing = find_missing_columns(df.columns, required_columns)
    if missing:
        available = ", ".join(sorted(df.columns.astype(str)))
        missing_str = ", ".join(missing)
        raise SchemaValidationError(
            f"Missing required canonical columns: [{missing_str}]. "
            f"Available columns: [{available}]"
        )


def _clean_placeholder_cells(df: pd.DataFrame) -> pd.DataFrame:
    """Convert dash/blank placeholders into null values before type coercion."""

    out = df.copy()
    object_cols = out.select_dtypes(include=["object", "string"]).columns
    if len(object_cols) > 0:
        out.loc[:, object_cols] = out.loc[:, object_cols].replace(
            PLACEHOLDER_NULL_REGEX,
            regex=True,
        )
    return out


def _coerce_numeric_types(df: pd.DataFrame) -> pd.DataFrame:
    """Safely coerce integer code and numeric measure columns."""

    out = df.copy()

    for col in INTEGER_CODE_COLUMNS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int64")

    for col in NUMERIC_MEASURE_COLUMNS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    return out


def _coerce_date_types(df: pd.DataFrame) -> pd.DataFrame:
    """Safely parse configured date columns."""

    out = df.copy()
    for col in DATE_COLUMNS:
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], errors="coerce")
    return out


def _strip_text_columns(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Trim whitespace for selected text columns while preserving nulls."""

    out = df.copy()
    for col in columns:
        if col in out.columns:
            out[col] = out[col].astype("string").str.strip()
    return out


def _month_code_from_datetime(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce")
    month = parsed.dt.year * 100 + parsed.dt.month
    return month.astype("Int64")


def _derive_ivr_out_month_from_week(df: pd.DataFrame) -> pd.DataFrame:
    """Derive ivr_out_month from ivr_out_week when week is present.

    Business note:
    - ivr_out_week from report is already Sunday-normalized; do not re-normalize.
    - ivr_out_month is derived as YYYYMM from ivr_out_week.
    """

    out = df.copy()
    if "ivr_out_week" not in out.columns:
        return out

    week_dt = pd.to_datetime(out["ivr_out_week"], errors="coerce")
    derived_month = _month_code_from_datetime(week_dt)

    if "ivr_out_month" in out.columns:
        existing_month = pd.to_numeric(out["ivr_out_month"], errors="coerce").astype("Int64")
        out["ivr_out_month"] = existing_month.where(existing_month.notna(), derived_month)
    else:
        out["ivr_out_month"] = derived_month

    return out


def standardize_report(
    df: pd.DataFrame,
    report_name: str,
    source_file: str,
    load_timestamp: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Standardize one raw report into the canonical Phase 1 detail schema.

    The function does not recompute business formulas. It only normalizes
    headers, applies canonical naming, validates required columns, performs safe
    type coercion, and appends ingestion metadata.
    """

    standardized = normalize_headers(df)
    standardized = rename_columns(standardized, COLUMN_RENAME_MAP)
    standardized = _clean_placeholder_cells(standardized)

    validate_required_columns(standardized, REQUIRED_PHASE1_COLUMNS)

    standardized = _coerce_numeric_types(standardized)
    standardized = _coerce_date_types(standardized)
    standardized = _derive_ivr_out_month_from_week(standardized)
    standardized = _strip_text_columns(
        standardized,
        columns=["scenario", "psf", "product_name"],
    )

    ts = (
        pd.Timestamp.now(tz="UTC").tz_localize(None)
        if load_timestamp is None
        else load_timestamp
    )
    standardized["report_name"] = report_name
    standardized["source_file"] = source_file
    standardized["load_timestamp"] = ts

    output_columns = DETAIL_BASE_COLUMNS + RCA_RETAIN_COLUMNS
    for col in output_columns:
        if col not in standardized.columns:
            standardized[col] = pd.NA

    standardized = standardized.loc[:, output_columns]
    return standardized


def build_canonical_detail(dfs: list[pd.DataFrame]) -> pd.DataFrame:
    """Combine standardized report frames into one canonical detail table."""

    if not dfs:
        return pd.DataFrame(columns=DETAIL_BASE_COLUMNS + RCA_RETAIN_COLUMNS)

    return pd.concat(dfs, axis=0, ignore_index=True, sort=False)
