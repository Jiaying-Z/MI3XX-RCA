"""Summary builders for SOIC, COWOS, IVR, and demand summary tables."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


def _sorted_numeric_labels(labels: Iterable[object]) -> list[object]:
    """Sort labels numerically when possible, then lexicographically."""

    numeric_labels: list[tuple[int, object]] = []
    non_numeric_labels: list[object] = []

    for label in labels:
        try:
            numeric_labels.append((int(label), label))
        except (TypeError, ValueError):
            non_numeric_labels.append(label)

    numeric_labels.sort(key=lambda item: item[0])
    non_numeric_labels.sort(key=lambda item: str(item))

    return [label for _, label in numeric_labels] + non_numeric_labels


def _build_pivot(
    grouped_df: pd.DataFrame,
    index_cols: list[str],
    col_col: str,
    value_col: str,
) -> pd.DataFrame:
    """Build a display pivot with 0-filled cells and sorted code columns."""

    pivot = grouped_df.pivot_table(
        index=index_cols,
        columns=col_col,
        values=value_col,
        aggfunc="sum",
        fill_value=0,
    )
    pivot = pivot.reindex(columns=_sorted_numeric_labels(pivot.columns), fill_value=0)
    pivot = pivot.reset_index()
    pivot.columns.name = None
    return pivot


def _to_whole_number_no_decimal(series: pd.Series) -> pd.Series:
    """Round to nearest whole number and keep no-decimal outputs."""

    numeric = pd.to_numeric(series, errors="coerce").astype("float64")
    values = numeric.to_numpy(dtype="float64", copy=False)

    # Use half-away-from-zero behavior for predictable report-style rounding.
    rounded = np.where(
        np.isnan(values),
        np.nan,
        np.where(values >= 0, np.floor(values + 0.5), np.ceil(values - 0.5)),
    )
    return pd.Series(rounded, index=series.index).astype("Int64")


def _whole_number_value_columns(df: pd.DataFrame, index_cols: list[str]) -> pd.DataFrame:
    """Convert all non-index numeric columns to whole numbers (no decimals)."""

    out = df.copy()
    value_cols = [col for col in out.columns if col not in index_cols]
    for col in value_cols:
        out[col] = _to_whole_number_no_decimal(out[col]).fillna(0).astype("Int64")
    return out


def build_soic_monthly_summary(detail_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build grouped and pivoted SOIC monthly summaries."""

    grouped = (
        detail_df.groupby(["report_name", "psf", "soic_out_month"], dropna=False, as_index=False)
        .agg(soic_wafer_qty=("soic_wafer_qty", "sum"))
        .sort_values(["report_name", "psf", "soic_out_month"], kind="stable")
        .reset_index(drop=True)
    )
    grouped["soic_wafer_qty"] = _to_whole_number_no_decimal(grouped["soic_wafer_qty"])

    pivot = _build_pivot(
        grouped_df=grouped,
        index_cols=["report_name", "psf"],
        col_col="soic_out_month",
        value_col="soic_wafer_qty",
    )
    pivot = _whole_number_value_columns(pivot, index_cols=["report_name", "psf"])

    return grouped, pivot


def build_cowos_monthly_summary(detail_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build grouped and pivoted COWOS monthly summaries."""

    grouped = (
        detail_df.groupby(["report_name", "psf", "cowos_out_month"], dropna=False, as_index=False)
        .agg(interposer_qty=("interposer_qty", "sum"))
        .sort_values(["report_name", "psf", "cowos_out_month"], kind="stable")
        .reset_index(drop=True)
    )
    grouped["interposer_qty"] = _to_whole_number_no_decimal(grouped["interposer_qty"])

    pivot = _build_pivot(
        grouped_df=grouped,
        index_cols=["report_name", "psf"],
        col_col="cowos_out_month",
        value_col="interposer_qty",
    )
    pivot = _whole_number_value_columns(pivot, index_cols=["report_name", "psf"])

    return grouped, pivot


def build_ivr_monthly_summary(detail_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build grouped and pivoted IVR monthly summaries.

    IVR is optional by product/report. Rows without ivr_out_month/ivr_wafer are
    ignored in grouped output.
    """

    required_cols = {"report_name", "psf", "ivr_out_month", "ivr_wafer"}
    if not required_cols.issubset(set(detail_df.columns)):
        grouped = pd.DataFrame(
            columns=["report_name", "psf", "ivr_out_month", "ivr_wafer", "ivr_qty"]
        )
        pivot = pd.DataFrame(columns=["report_name", "psf"])
        return grouped, pivot

    work = detail_df.loc[:, ["report_name", "psf", "ivr_out_month", "ivr_wafer"]].copy()
    if "ivr_qty" in detail_df.columns:
        work["ivr_qty"] = detail_df["ivr_qty"]
    else:
        work["ivr_qty"] = pd.NA

    work["ivr_out_month"] = pd.to_numeric(work["ivr_out_month"], errors="coerce").astype("Int64")
    work["ivr_wafer"] = pd.to_numeric(work["ivr_wafer"], errors="coerce")
    work["ivr_qty"] = pd.to_numeric(work["ivr_qty"], errors="coerce")
    work = work.dropna(subset=["ivr_out_month"])

    if work.empty:
        grouped = pd.DataFrame(
            columns=["report_name", "psf", "ivr_out_month", "ivr_wafer", "ivr_qty"]
        )
        pivot = pd.DataFrame(columns=["report_name", "psf"])
        return grouped, pivot

    grouped = (
        work.groupby(["report_name", "psf", "ivr_out_month"], dropna=False, as_index=False)
        .agg(
            ivr_wafer=("ivr_wafer", "sum"),
            ivr_qty=("ivr_qty", "sum"),
        )
        .sort_values(["report_name", "psf", "ivr_out_month"], kind="stable")
        .reset_index(drop=True)
    )
    grouped["ivr_wafer"] = _to_whole_number_no_decimal(grouped["ivr_wafer"])
    grouped["ivr_qty"] = _to_whole_number_no_decimal(grouped["ivr_qty"])

    pivot = _build_pivot(
        grouped_df=grouped,
        index_cols=["report_name", "psf"],
        col_col="ivr_out_month",
        value_col="ivr_wafer",
    )
    pivot = _whole_number_value_columns(pivot, index_cols=["report_name", "psf"])

    return grouped, pivot


def build_quarterly_demand_summary(detail_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build grouped and pivoted quarterly demand summaries."""

    grouped = (
        detail_df.groupby(["report_name", "psf", "quarter_code"], dropna=False, as_index=False)
        .agg(product_demand=("product_demand", "sum"))
        .sort_values(["report_name", "psf", "quarter_code"], kind="stable")
        .reset_index(drop=True)
    )
    grouped["product_demand"] = _to_whole_number_no_decimal(grouped["product_demand"])

    pivot = _build_pivot(
        grouped_df=grouped,
        index_cols=["report_name", "psf"],
        col_col="quarter_code",
        value_col="product_demand",
    )
    pivot = _whole_number_value_columns(pivot, index_cols=["report_name", "psf"])

    return grouped, pivot


def build_demand_monthly_summary(detail_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build grouped and pivoted monthly demand summaries."""

    grouped = (
        detail_df.groupby(["report_name", "psf", "month_code"], dropna=False, as_index=False)
        .agg(product_demand=("product_demand", "sum"))
        .sort_values(["report_name", "psf", "month_code"], kind="stable")
        .reset_index(drop=True)
    )
    grouped["product_demand"] = _to_whole_number_no_decimal(grouped["product_demand"])

    pivot = _build_pivot(
        grouped_df=grouped,
        index_cols=["report_name", "psf"],
        col_col="month_code",
        value_col="product_demand",
    )
    pivot = _whole_number_value_columns(pivot, index_cols=["report_name", "psf"])

    return grouped, pivot


def build_quarterly_pivot_display(quarterly_df: pd.DataFrame) -> pd.DataFrame:
    """Build quarterly pivot and append display-only derived columns.

    Derived columns are presentation-only and intentionally not stored in the
    canonical detail table or grouped summary tables.
    """

    pivot = _build_pivot(
        grouped_df=quarterly_df,
        index_cols=["report_name", "psf"],
        col_col="quarter_code",
        value_col="product_demand",
    )

    def _col_or_zero(code: int) -> pd.Series:
        if code in pivot.columns:
            return pivot[code]
        return pd.Series(0, index=pivot.index, dtype="Int64")

    pivot["2H'25"] = _col_or_zero(202503) + _col_or_zero(202504)
    pivot["CY26"] = (
        _col_or_zero(202601)
        + _col_or_zero(202602)
        + _col_or_zero(202603)
        + _col_or_zero(202604)
    )

    pivot = _whole_number_value_columns(pivot, index_cols=["report_name", "psf"])
    return pivot
