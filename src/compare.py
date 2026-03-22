"""Quarterly demand comparison logic."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import COMPARISON_OUTPUT_COLUMNS
from .schema import SchemaValidationError, find_missing_columns


_QUARTERLY_MIN_COLUMNS = ["psf", "quarter_code", "product_demand"]


def _to_whole_number_no_decimal(series: pd.Series) -> pd.Series:
    """Round to nearest whole number and keep no-decimal outputs."""

    numeric = pd.to_numeric(series, errors="coerce").astype("float64")
    values = numeric.to_numpy(dtype="float64", copy=False)

    rounded = np.where(
        np.isnan(values),
        np.nan,
        np.where(values >= 0, np.floor(values + 0.5), np.ceil(values - 0.5)),
    )
    return pd.Series(rounded, index=series.index).astype("Int64")


def _prepare_quarterly_input(df: pd.DataFrame, demand_col_name: str) -> pd.DataFrame:
    """Validate and normalize a quarterly summary input for comparison."""

    missing = find_missing_columns(df.columns, _QUARTERLY_MIN_COLUMNS)
    if missing:
        raise SchemaValidationError(
            f"Quarterly comparison input is missing columns: {missing}. "
            f"Required columns: {_QUARTERLY_MIN_COLUMNS}"
        )

    out = df.loc[:, _QUARTERLY_MIN_COLUMNS].copy()
    out["quarter_code"] = pd.to_numeric(out["quarter_code"], errors="coerce").astype("Int64")
    out["product_demand"] = pd.to_numeric(out["product_demand"], errors="coerce")

    out = (
        out.groupby(["psf", "quarter_code"], dropna=False, as_index=False)
        .agg(product_demand=("product_demand", "sum"))
        .rename(columns={"product_demand": demand_col_name})
    )

    out[demand_col_name] = _to_whole_number_no_decimal(out[demand_col_name]).fillna(0).astype("Int64")
    return out


def compare_quarterly_demand(
    old_quarterly_df: pd.DataFrame,
    new_quarterly_df: pd.DataFrame,
    threshold: float = 0.05,
) -> pd.DataFrame:
    """Compare old vs new quarterly demand with safe zero-baseline handling.

    Flag policy:
    - For comparable rows (old_demand != 0): flag when abs(delta_pct) > threshold.
    - For structural changes (change_type in {"new", "dropped"}): force flag True.
      This ensures rows without a meaningful percentage baseline are still
      highlighted for RCA follow-up in Phase 2.
    """

    old_prepared = _prepare_quarterly_input(old_quarterly_df, "old_demand")
    new_prepared = _prepare_quarterly_input(new_quarterly_df, "new_demand")

    merged = old_prepared.merge(
        new_prepared,
        on=["psf", "quarter_code"],
        how="outer",
    )

    merged["old_demand"] = _to_whole_number_no_decimal(merged["old_demand"]).fillna(0).astype("Int64")
    merged["new_demand"] = _to_whole_number_no_decimal(merged["new_demand"]).fillna(0).astype("Int64")

    merged["delta_abs"] = merged["new_demand"] - merged["old_demand"]

    comparable_mask = merged["old_demand"] != 0
    merged["delta_pct"] = np.nan
    merged.loc[comparable_mask, "delta_pct"] = (
        merged.loc[comparable_mask, "delta_abs"]
        / merged.loc[comparable_mask, "old_demand"]
    )

    old_zero = merged["old_demand"] == 0
    new_zero = merged["new_demand"] == 0

    merged["change_type"] = np.select(
        condlist=[
            old_zero & (~new_zero),
            (~old_zero) & new_zero,
            old_zero & new_zero,
            merged["delta_abs"] > 0,
            merged["delta_abs"] < 0,
        ],
        choicelist=["new", "dropped", "no_change", "increase", "decrease"],
        default="no_change",
    )

    merged["flag_gt_5pct"] = False
    merged.loc[comparable_mask, "flag_gt_5pct"] = (
        merged.loc[comparable_mask, "delta_pct"].abs() > threshold
    )

    structural_mask = merged["change_type"].isin(["new", "dropped"])
    merged.loc[structural_mask, "flag_gt_5pct"] = True

    merged = merged.sort_values(["psf", "quarter_code"], kind="stable").reset_index(drop=True)
    return merged.loc[:, COMPARISON_OUTPUT_COLUMNS]
