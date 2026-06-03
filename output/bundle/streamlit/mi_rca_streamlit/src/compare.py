"""Quarterly comparison logic for demand and SOIC wafer quantities."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import COMPARISON_OUTPUT_COLUMNS
from .schema import SchemaValidationError, find_missing_columns


_QUARTERLY_MIN_COLUMNS = ["psf", "quarter_code", "product_demand"]
_SOIC_QUARTERLY_MIN_COLUMNS = ["psf", "soic_out_month", "soic_wafer_qty"]
_INTERPOSER_QUARTERLY_MIN_COLUMNS = ["psf", "cowos_out_month", "interposer_qty"]
_IVR_QUARTERLY_MIN_COLUMNS = ["psf", "ivr_out_month", "ivr_wafer"]

_SOIC_COMPARISON_OUTPUT_COLUMNS = [
    "psf",
    "quarter_code",
    "old_soic_wafer_qty",
    "new_soic_wafer_qty",
    "delta_abs",
    "delta_pct",
    "change_type",
    "flag_gt_5pct",
]

_INTERPOSER_COMPARISON_OUTPUT_COLUMNS = [
    "psf",
    "quarter_code",
    "old_interposer_qty",
    "new_interposer_qty",
    "delta_abs",
    "delta_pct",
    "change_type",
    "flag_gt_5pct",
]

_IVR_COMPARISON_OUTPUT_COLUMNS = [
    "psf",
    "quarter_code",
    "old_ivr_wafer",
    "new_ivr_wafer",
    "delta_abs",
    "delta_pct",
    "change_type",
    "flag_gt_5pct",
]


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


def _month_code_to_quarter_code(series: pd.Series) -> pd.Series:
    """Convert YYYYMM month codes into YYYYQQ quarter codes."""

    numeric = pd.to_numeric(series, errors="coerce")
    year = (numeric // 100).astype("Int64")
    month = (numeric % 100).astype("Int64")
    quarter = ((month - 1) // 3 + 1).astype("Int64")

    out = (year * 100 + quarter).astype("Int64")
    invalid_month = month.isna() | (month < 1) | (month > 12)
    out = out.where(~invalid_month, pd.NA)
    return out


def _prepare_soic_quarterly_input(df: pd.DataFrame, qty_col_name: str) -> pd.DataFrame:
    """Validate and normalize SOIC output-month inputs into quarterly comparison shape."""

    missing = find_missing_columns(df.columns, _SOIC_QUARTERLY_MIN_COLUMNS)
    if missing:
        raise SchemaValidationError(
            f"SOIC quarterly comparison input is missing columns: {missing}. "
            f"Required columns: {_SOIC_QUARTERLY_MIN_COLUMNS}"
        )

    out = df.loc[:, _SOIC_QUARTERLY_MIN_COLUMNS].copy()
    out["soic_out_month"] = pd.to_numeric(out["soic_out_month"], errors="coerce").astype("Int64")
    out["quarter_code"] = _month_code_to_quarter_code(out["soic_out_month"])
    out["soic_wafer_qty"] = pd.to_numeric(out["soic_wafer_qty"], errors="coerce")

    out = (
        out.dropna(subset=["quarter_code"])
        .groupby(["psf", "quarter_code"], dropna=False, as_index=False)
        .agg(soic_wafer_qty=("soic_wafer_qty", "sum"))
        .rename(columns={"soic_wafer_qty": qty_col_name})
    )

    out[qty_col_name] = _to_whole_number_no_decimal(out[qty_col_name]).fillna(0).astype("Int64")
    return out


def _prepare_interposer_quarterly_input(df: pd.DataFrame, qty_col_name: str) -> pd.DataFrame:
    """Validate and normalize interposer output-month inputs into quarterly shape."""

    missing = find_missing_columns(df.columns, _INTERPOSER_QUARTERLY_MIN_COLUMNS)
    if missing:
        raise SchemaValidationError(
            f"Interposer quarterly comparison input is missing columns: {missing}. "
            f"Required columns: {_INTERPOSER_QUARTERLY_MIN_COLUMNS}"
        )

    out = df.loc[:, _INTERPOSER_QUARTERLY_MIN_COLUMNS].copy()
    out["cowos_out_month"] = pd.to_numeric(out["cowos_out_month"], errors="coerce").astype("Int64")
    out["quarter_code"] = _month_code_to_quarter_code(out["cowos_out_month"])
    out["interposer_qty"] = pd.to_numeric(out["interposer_qty"], errors="coerce")

    out = (
        out.dropna(subset=["quarter_code"])
        .groupby(["psf", "quarter_code"], dropna=False, as_index=False)
        .agg(interposer_qty=("interposer_qty", "sum"))
        .rename(columns={"interposer_qty": qty_col_name})
    )

    out[qty_col_name] = _to_whole_number_no_decimal(out[qty_col_name]).fillna(0).astype("Int64")
    return out


def _prepare_ivr_quarterly_input(df: pd.DataFrame, qty_col_name: str) -> pd.DataFrame:
    """Validate and normalize IVR output-month inputs into quarterly shape."""

    missing = find_missing_columns(df.columns, _IVR_QUARTERLY_MIN_COLUMNS)
    if missing:
        raise SchemaValidationError(
            f"IVR quarterly comparison input is missing columns: {missing}. "
            f"Required columns: {_IVR_QUARTERLY_MIN_COLUMNS}"
        )

    out = df.loc[:, _IVR_QUARTERLY_MIN_COLUMNS].copy()
    out["ivr_out_month"] = pd.to_numeric(out["ivr_out_month"], errors="coerce").astype("Int64")
    out["quarter_code"] = _month_code_to_quarter_code(out["ivr_out_month"])
    out["ivr_wafer"] = pd.to_numeric(out["ivr_wafer"], errors="coerce")

    out = (
        out.dropna(subset=["quarter_code"])
        .groupby(["psf", "quarter_code"], dropna=False, as_index=False)
        .agg(ivr_wafer=("ivr_wafer", "sum"))
        .rename(columns={"ivr_wafer": qty_col_name})
    )

    out[qty_col_name] = _to_whole_number_no_decimal(out[qty_col_name]).fillna(0).astype("Int64")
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


def compare_quarterly_soic_wafer(
    old_soic_df: pd.DataFrame,
    new_soic_df: pd.DataFrame,
    threshold: float = 0.05,
) -> pd.DataFrame:
    """Compare old vs new SOIC wafer quantities by output quarter.

    Input rows are expected at SOIC output-month level (`soic_out_month`) and
    converted to quarterly buckets (`YYYYQQ`) before comparison.

    Flag policy:
    - For comparable rows (old_soic_wafer_qty != 0): flag when abs(delta_pct) > threshold.
    - For structural changes (change_type in {"new", "dropped"}): force flag True.
    """

    old_prepared = _prepare_soic_quarterly_input(old_soic_df, "old_soic_wafer_qty")
    new_prepared = _prepare_soic_quarterly_input(new_soic_df, "new_soic_wafer_qty")

    merged = old_prepared.merge(
        new_prepared,
        on=["psf", "quarter_code"],
        how="outer",
    )

    merged["old_soic_wafer_qty"] = (
        _to_whole_number_no_decimal(merged["old_soic_wafer_qty"]).fillna(0).astype("Int64")
    )
    merged["new_soic_wafer_qty"] = (
        _to_whole_number_no_decimal(merged["new_soic_wafer_qty"]).fillna(0).astype("Int64")
    )

    merged["delta_abs"] = merged["new_soic_wafer_qty"] - merged["old_soic_wafer_qty"]

    comparable_mask = merged["old_soic_wafer_qty"] != 0
    merged["delta_pct"] = np.nan
    merged.loc[comparable_mask, "delta_pct"] = (
        merged.loc[comparable_mask, "delta_abs"]
        / merged.loc[comparable_mask, "old_soic_wafer_qty"]
    )

    old_zero = merged["old_soic_wafer_qty"] == 0
    new_zero = merged["new_soic_wafer_qty"] == 0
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
    return merged.loc[:, _SOIC_COMPARISON_OUTPUT_COLUMNS]


def compare_quarterly_interposer_qty(
    old_interposer_df: pd.DataFrame,
    new_interposer_df: pd.DataFrame,
    threshold: float = 0.05,
) -> pd.DataFrame:
    """Compare old vs new interposer quantities by COWOS output quarter.

    Input rows are expected at COWOS output-month level (`cowos_out_month`) and
    converted to quarterly buckets (`YYYYQQ`) before comparison.
    """

    old_prepared = _prepare_interposer_quarterly_input(old_interposer_df, "old_interposer_qty")
    new_prepared = _prepare_interposer_quarterly_input(new_interposer_df, "new_interposer_qty")

    merged = old_prepared.merge(
        new_prepared,
        on=["psf", "quarter_code"],
        how="outer",
    )

    merged["old_interposer_qty"] = (
        _to_whole_number_no_decimal(merged["old_interposer_qty"]).fillna(0).astype("Int64")
    )
    merged["new_interposer_qty"] = (
        _to_whole_number_no_decimal(merged["new_interposer_qty"]).fillna(0).astype("Int64")
    )

    merged["delta_abs"] = merged["new_interposer_qty"] - merged["old_interposer_qty"]

    comparable_mask = merged["old_interposer_qty"] != 0
    merged["delta_pct"] = np.nan
    merged.loc[comparable_mask, "delta_pct"] = (
        merged.loc[comparable_mask, "delta_abs"]
        / merged.loc[comparable_mask, "old_interposer_qty"]
    )

    old_zero = merged["old_interposer_qty"] == 0
    new_zero = merged["new_interposer_qty"] == 0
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
    return merged.loc[:, _INTERPOSER_COMPARISON_OUTPUT_COLUMNS]


def compare_quarterly_ivr_wafer(
    old_ivr_df: pd.DataFrame,
    new_ivr_df: pd.DataFrame,
    threshold: float = 0.05,
) -> pd.DataFrame:
    """Compare old vs new IVR wafer quantities by IVR output quarter."""

    old_prepared = _prepare_ivr_quarterly_input(old_ivr_df, "old_ivr_wafer")
    new_prepared = _prepare_ivr_quarterly_input(new_ivr_df, "new_ivr_wafer")

    merged = old_prepared.merge(
        new_prepared,
        on=["psf", "quarter_code"],
        how="outer",
    )

    merged["old_ivr_wafer"] = _to_whole_number_no_decimal(merged["old_ivr_wafer"]).fillna(0).astype("Int64")
    merged["new_ivr_wafer"] = _to_whole_number_no_decimal(merged["new_ivr_wafer"]).fillna(0).astype("Int64")
    merged["delta_abs"] = merged["new_ivr_wafer"] - merged["old_ivr_wafer"]

    comparable_mask = merged["old_ivr_wafer"] != 0
    merged["delta_pct"] = np.nan
    merged.loc[comparable_mask, "delta_pct"] = (
        merged.loc[comparable_mask, "delta_abs"] / merged.loc[comparable_mask, "old_ivr_wafer"]
    )

    old_zero = merged["old_ivr_wafer"] == 0
    new_zero = merged["new_ivr_wafer"] == 0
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
    return merged.loc[:, _IVR_COMPARISON_OUTPUT_COLUMNS]
