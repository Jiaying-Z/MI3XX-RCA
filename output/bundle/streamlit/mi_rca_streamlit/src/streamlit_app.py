"""Streamlit UI for Phase 1 report comparison pipeline.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from io import BytesIO
from typing import Any

import pandas as pd
import streamlit as st

from .compare import (
    compare_quarterly_interposer_qty,
    compare_quarterly_ivr_wafer,
    compare_quarterly_soic_wafer,
)
from .config import DEFAULT_DELTA_THRESHOLD, REQUIRED_PHASE1_COLUMNS
from .pipeline import Phase1PipelineResult, run_phase1_pipeline
from .rca_config import RCAConfig
from .rca_engine import run_rca_for_all_flagged_cases
from .schema import SchemaValidationError


st.set_page_config(
    page_title="MI Report - Phase 1 Summary",
    page_icon=":bar_chart:",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def _list_excel_sheets(file_bytes: bytes) -> list[str]:
    """Return sheet names from an uploaded Excel file."""

    with pd.ExcelFile(BytesIO(file_bytes)) as excel_file:
        return list(excel_file.sheet_names)


@st.cache_data(show_spinner=False)
def _read_excel_sheet(file_bytes: bytes, sheet_name: str) -> pd.DataFrame:
    """Load one sheet from uploaded Excel file bytes."""

    return pd.read_excel(BytesIO(file_bytes), sheet_name=sheet_name)


def _df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Convert a DataFrame to CSV bytes for download."""

    return df.to_csv(index=False).encode("utf-8")


def _normalize_display_float(value: Any, epsilon: float = 1e-10) -> float:
    """Clamp tiny floating-point artifacts and round for UI display."""

    num = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(num):
        return float("nan")
    out = float(num)
    if abs(out) < float(epsilon):
        out = 0.0
    return round(out, 4)


def _format_yield_display_df(
    df: pd.DataFrame,
    numeric_cols: list[str],
    epsilon: float = 1e-10,
) -> pd.DataFrame:
    """Format yield display dataframe with consistent precision and noise cleanup."""

    out = df.copy()
    for col in numeric_cols:
        if col not in out.columns:
            continue
        out[col] = out[col].map(lambda x: _normalize_display_float(x, epsilon=epsilon))
    return out


def _sorted_numeric_columns(columns: list[object]) -> list[object]:
    numeric_cols: list[tuple[int, object]] = []
    other_cols: list[object] = []
    for col in columns:
        try:
            numeric_cols.append((int(col), col))
        except (TypeError, ValueError):
            other_cols.append(col)
    numeric_cols.sort(key=lambda x: x[0])
    other_cols.sort(key=lambda x: str(x))
    return [x[1] for x in numeric_cols] + other_cols


_CODE_LIKE_COLUMNS: set[str] = {
    "quarter_code",
    "quarter_min",
    "quarter_max",
    "month_code",
    "month_min",
    "month_max",
    "week_code",
    "week_seq",
    "soic_out_month",
    "cowos_out_month",
    "ivr_out_month",
    "soic_out_quarter",
    "cowos_out_quarter",
    "ivr_out_quarter",
    "output_month",
    "output_quarter",
}


def _is_code_like_column_name(col: object) -> bool:
    text = str(col)
    if text in _CODE_LIKE_COLUMNS:
        return True
    try:
        value = int(text)
    except (TypeError, ValueError):
        return False
    # Dynamic pivot headers (YYYYMM / YYYYQQ) should render as plain codes.
    return 10000 <= value <= 999999


def _format_code_value(value: Any) -> str:
    num = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(num):
        return ""
    return f"{int(num)}"


def _build_code_column_config(df: pd.DataFrame) -> dict[object, Any]:
    out: dict[object, Any] = {}
    for col in df.columns:
        if _is_code_like_column_name(col):
            out[col] = st.column_config.NumberColumn(str(col), format="%d")
    return out


def _build_code_style_formatters(df: pd.DataFrame) -> dict[object, Any]:
    return {col: _format_code_value for col in df.columns if _is_code_like_column_name(col)}


def _show_dataframe(data: Any, *, use_container_width: bool = True, **kwargs: Any) -> None:
    """Render dataframe with code-column display config to avoid thousand separators."""

    if isinstance(data, pd.DataFrame):
        auto_config = _build_code_column_config(data)
        user_config = kwargs.pop("column_config", None)
        if isinstance(user_config, dict):
            auto_config = {**auto_config, **user_config}
        elif user_config is not None:
            auto_config = user_config
        if auto_config:
            kwargs["column_config"] = auto_config
        st.dataframe(data, use_container_width=use_container_width, **kwargs)
        return
    st.dataframe(data, use_container_width=use_container_width, **kwargs)


_DEV_MODE_ENABLED_SESSION_KEY = "dev_mode_enabled"
_DEV_MODE_PASSWORD_INPUT_SESSION_KEY = "dev_mode_password_input"


def _get_dev_mode_password() -> str:
    """Read developer mode password from Streamlit secrets."""

    try:
        value = st.secrets.get("dev_mode_password", "")
    except Exception:
        return ""
    return str(value).strip()


def _is_dev_mode_enabled() -> bool:
    return bool(st.session_state.get(_DEV_MODE_ENABLED_SESSION_KEY, False))


def _render_dev_access_control() -> None:
    """Render secret-gated developer access controls in sidebar."""

    dev_password = _get_dev_mode_password()
    if not dev_password:
        st.session_state[_DEV_MODE_ENABLED_SESSION_KEY] = False
        return

    with st.expander("Developer Access", expanded=False):
        if _is_dev_mode_enabled():
            st.success("Developer mode enabled for this session.")
            if st.button("Disable Developer Mode", key="disable_dev_mode_button"):
                st.session_state[_DEV_MODE_ENABLED_SESSION_KEY] = False
                st.rerun()
            return

        st.caption("Internal diagnostic sections are hidden by default.")
        entered_password = st.text_input(
            "Developer password",
            type="password",
            key=_DEV_MODE_PASSWORD_INPUT_SESSION_KEY,
        )
        if st.button("Enable Developer Mode", key="enable_dev_mode_button"):
            if entered_password == dev_password:
                st.session_state[_DEV_MODE_ENABLED_SESSION_KEY] = True
                st.rerun()
            else:
                st.error("Invalid developer password.")


def _extract_file_stem(file_name: str | None, fallback: str) -> str:
    if not file_name:
        return fallback
    return Path(str(file_name)).stem or fallback


def _resolve_report_names(
    soic_grouped: pd.DataFrame,
    old_report_name_hint: str,
    new_report_name_hint: str,
) -> tuple[str, str]:
    """Resolve old/new report names from hints with grouped-data fallback."""

    if soic_grouped.empty or "report_name" not in soic_grouped.columns:
        return old_report_name_hint, new_report_name_hint

    available = [str(x) for x in soic_grouped["report_name"].dropna().tolist()]
    seen: set[str] = set()
    ordered: list[str] = []
    for name in available:
        if name not in seen:
            seen.add(name)
            ordered.append(name)

    if not ordered:
        return old_report_name_hint, new_report_name_hint

    old_name = old_report_name_hint if old_report_name_hint in seen else ordered[0]
    if new_report_name_hint in seen and new_report_name_hint != old_name:
        new_name = new_report_name_hint
    else:
        candidates = [x for x in ordered if x != old_name]
        new_name = candidates[0] if candidates else old_name
    return old_name, new_name


def _build_soic_report_pivot(soic_grouped: pd.DataFrame, report_name: str) -> pd.DataFrame:
    """Build one SOIC pivot for a specific report name."""

    if soic_grouped.empty:
        return pd.DataFrame(columns=["psf"])

    subset = soic_grouped.loc[soic_grouped["report_name"] == report_name].copy()
    if subset.empty:
        return pd.DataFrame(columns=["psf"])

    pivot = subset.pivot_table(
        index="psf",
        columns="soic_out_month",
        values="soic_wafer_qty",
        aggfunc="sum",
        fill_value=0,
    )
    pivot = pivot.reindex(columns=_sorted_numeric_columns(list(pivot.columns)), fill_value=0)
    pivot = pivot.reset_index()
    pivot.columns.name = None

    for col in [c for c in pivot.columns if c != "psf"]:
        pivot[col] = pd.to_numeric(pivot[col], errors="coerce").fillna(0).astype("Int64")
    return pivot


def _build_soic_delta_pivot(old_pivot: pd.DataFrame, new_pivot: pd.DataFrame) -> pd.DataFrame:
    """Build SOIC delta pivot = new - old with full outer alignment."""

    old_work = old_pivot.copy()
    new_work = new_pivot.copy()
    if "psf" not in old_work.columns:
        old_work["psf"] = pd.Series(dtype="string")
    if "psf" not in new_work.columns:
        new_work["psf"] = pd.Series(dtype="string")

    old_work = old_work.set_index("psf")
    new_work = new_work.set_index("psf")

    old_cols = [c for c in old_work.columns]
    new_cols = [c for c in new_work.columns]
    month_cols = _sorted_numeric_columns(list(set(old_cols) | set(new_cols)))

    all_psf = old_work.index.union(new_work.index)
    old_aligned = old_work.reindex(index=all_psf, columns=month_cols, fill_value=0)
    new_aligned = new_work.reindex(index=all_psf, columns=month_cols, fill_value=0)

    delta = new_aligned.subtract(old_aligned, fill_value=0)
    for col in delta.columns:
        delta[col] = pd.to_numeric(delta[col], errors="coerce").fillna(0).astype("Int64")

    return delta.reset_index()


def _build_cowos_report_pivot(cowos_grouped: pd.DataFrame, report_name: str) -> pd.DataFrame:
    """Build one COWOS pivot for a specific report name."""

    if cowos_grouped.empty:
        return pd.DataFrame(columns=["psf"])

    subset = cowos_grouped.loc[cowos_grouped["report_name"] == report_name].copy()
    if subset.empty:
        return pd.DataFrame(columns=["psf"])

    pivot = subset.pivot_table(
        index="psf",
        columns="cowos_out_month",
        values="interposer_qty",
        aggfunc="sum",
        fill_value=0,
    )
    pivot = pivot.reindex(columns=_sorted_numeric_columns(list(pivot.columns)), fill_value=0)
    pivot = pivot.reset_index()
    pivot.columns.name = None

    for col in [c for c in pivot.columns if c != "psf"]:
        pivot[col] = pd.to_numeric(pivot[col], errors="coerce").fillna(0).astype("Int64")
    return pivot


def _build_cowos_delta_pivot(old_pivot: pd.DataFrame, new_pivot: pd.DataFrame) -> pd.DataFrame:
    """Build COWOS delta pivot = new - old with full outer alignment."""

    old_work = old_pivot.copy()
    new_work = new_pivot.copy()
    if "psf" not in old_work.columns:
        old_work["psf"] = pd.Series(dtype="string")
    if "psf" not in new_work.columns:
        new_work["psf"] = pd.Series(dtype="string")

    old_work = old_work.set_index("psf")
    new_work = new_work.set_index("psf")

    old_cols = [c for c in old_work.columns]
    new_cols = [c for c in new_work.columns]
    month_cols = _sorted_numeric_columns(list(set(old_cols) | set(new_cols)))

    all_psf = old_work.index.union(new_work.index)
    old_aligned = old_work.reindex(index=all_psf, columns=month_cols, fill_value=0)
    new_aligned = new_work.reindex(index=all_psf, columns=month_cols, fill_value=0)

    delta = new_aligned.subtract(old_aligned, fill_value=0)
    for col in delta.columns:
        delta[col] = pd.to_numeric(delta[col], errors="coerce").fillna(0).astype("Int64")

    return delta.reset_index()


def _build_ivr_report_pivot(ivr_grouped: pd.DataFrame, report_name: str) -> pd.DataFrame:
    """Build one IVR pivot for a specific report name."""

    if ivr_grouped.empty:
        return pd.DataFrame(columns=["psf"])

    subset = ivr_grouped.loc[ivr_grouped["report_name"] == report_name].copy()
    if subset.empty:
        return pd.DataFrame(columns=["psf"])

    pivot = subset.pivot_table(
        index="psf",
        columns="ivr_out_month",
        values="ivr_wafer",
        aggfunc="sum",
        fill_value=0,
    )
    pivot = pivot.reindex(columns=_sorted_numeric_columns(list(pivot.columns)), fill_value=0)
    pivot = pivot.reset_index()
    pivot.columns.name = None

    for col in [c for c in pivot.columns if c != "psf"]:
        pivot[col] = pd.to_numeric(pivot[col], errors="coerce").fillna(0).astype("Int64")
    return pivot


def _build_ivr_delta_pivot(old_pivot: pd.DataFrame, new_pivot: pd.DataFrame) -> pd.DataFrame:
    """Build IVR delta pivot = new - old with full outer alignment."""

    old_work = old_pivot.copy()
    new_work = new_pivot.copy()
    if "psf" not in old_work.columns:
        old_work["psf"] = pd.Series(dtype="string")
    if "psf" not in new_work.columns:
        new_work["psf"] = pd.Series(dtype="string")

    old_work = old_work.set_index("psf")
    new_work = new_work.set_index("psf")

    old_cols = [c for c in old_work.columns]
    new_cols = [c for c in new_work.columns]
    month_cols = _sorted_numeric_columns(list(set(old_cols) | set(new_cols)))

    all_psf = old_work.index.union(new_work.index)
    old_aligned = old_work.reindex(index=all_psf, columns=month_cols, fill_value=0)
    new_aligned = new_work.reindex(index=all_psf, columns=month_cols, fill_value=0)

    delta = new_aligned.subtract(old_aligned, fill_value=0)
    for col in delta.columns:
        delta[col] = pd.to_numeric(delta[col], errors="coerce").fillna(0).astype("Int64")

    return delta.reset_index()


def _month_code_to_quarter_code(month_series: pd.Series) -> pd.Series:
    """Convert YYYYMM month codes into YYYYQQ quarter codes."""

    numeric = pd.to_numeric(month_series, errors="coerce")
    year = (numeric // 100).astype("Int64")
    month = (numeric % 100).astype("Int64")
    quarter = ((month - 1) // 3 + 1).astype("Int64")

    out = (year * 100 + quarter).astype("Int64")
    invalid_month = month.isna() | (month < 1) | (month > 12)
    out = out.where(~invalid_month, pd.NA)
    return out


def _build_demand_month_report_pivot(
    demand_monthly_grouped: pd.DataFrame, report_name: str
) -> pd.DataFrame:
    """Build demand month pivot (`month_code`) for one report."""

    if demand_monthly_grouped.empty:
        return pd.DataFrame(columns=["psf"])

    subset = demand_monthly_grouped.loc[
        demand_monthly_grouped["report_name"] == report_name
    ].copy()
    if subset.empty:
        return pd.DataFrame(columns=["psf"])

    grouped = (
        subset.groupby(["psf", "month_code"], dropna=False, as_index=False)
        .agg(product_demand=("product_demand", "sum"))
        .sort_values(["psf", "month_code"], kind="stable")
        .reset_index(drop=True)
    )
    if grouped.empty:
        return pd.DataFrame(columns=["psf"])

    pivot = grouped.pivot_table(
        index="psf",
        columns="month_code",
        values="product_demand",
        aggfunc="sum",
        fill_value=0,
    )
    pivot = pivot.reindex(columns=_sorted_numeric_columns(list(pivot.columns)), fill_value=0)
    pivot = pivot.reset_index()
    pivot.columns.name = None
    for col in [c for c in pivot.columns if c != "psf"]:
        vals = pd.to_numeric(pivot[col], errors="coerce")
        vals = vals.where(vals.isna(), vals.round(0))
        pivot[col] = vals.fillna(0).astype("Int64")
    return pivot


def _build_demand_month_delta_pivot(old_pivot: pd.DataFrame, new_pivot: pd.DataFrame) -> pd.DataFrame:
    """Build demand month delta pivot = new - old with full outer alignment."""

    old_work = old_pivot.copy()
    new_work = new_pivot.copy()
    if "psf" not in old_work.columns:
        old_work["psf"] = pd.Series(dtype="string")
    if "psf" not in new_work.columns:
        new_work["psf"] = pd.Series(dtype="string")

    old_work = old_work.set_index("psf")
    new_work = new_work.set_index("psf")

    old_cols = [c for c in old_work.columns]
    new_cols = [c for c in new_work.columns]
    month_cols = _sorted_numeric_columns(list(set(old_cols) | set(new_cols)))

    all_psf = old_work.index.union(new_work.index)
    old_aligned = old_work.reindex(index=all_psf, columns=month_cols, fill_value=0)
    new_aligned = new_work.reindex(index=all_psf, columns=month_cols, fill_value=0)

    delta = new_aligned.subtract(old_aligned, fill_value=0)
    for col in delta.columns:
        vals = pd.to_numeric(delta[col], errors="coerce")
        vals = vals.where(vals.isna(), vals.round(0))
        delta[col] = vals.fillna(0).astype("Int64")
    return delta.reset_index()


def _build_demand_quarter_report_pivot(quarterly_grouped: pd.DataFrame, report_name: str) -> pd.DataFrame:
    """Build demand quarter pivot (`quarter_code`) for one report."""

    if quarterly_grouped.empty:
        return pd.DataFrame(columns=["psf"])

    subset = quarterly_grouped.loc[quarterly_grouped["report_name"] == report_name].copy()
    if subset.empty:
        return pd.DataFrame(columns=["psf"])

    grouped = (
        subset.groupby(["psf", "quarter_code"], dropna=False, as_index=False)
        .agg(product_demand=("product_demand", "sum"))
        .sort_values(["psf", "quarter_code"], kind="stable")
        .reset_index(drop=True)
    )
    if grouped.empty:
        return pd.DataFrame(columns=["psf"])

    pivot = grouped.pivot_table(
        index="psf",
        columns="quarter_code",
        values="product_demand",
        aggfunc="sum",
        fill_value=0,
    )
    pivot = pivot.reindex(columns=_sorted_numeric_columns(list(pivot.columns)), fill_value=0)
    pivot = pivot.reset_index()
    pivot.columns.name = None
    for col in [c for c in pivot.columns if c != "psf"]:
        vals = pd.to_numeric(pivot[col], errors="coerce")
        vals = vals.where(vals.isna(), vals.round(0))
        pivot[col] = vals.fillna(0).astype("Int64")
    return pivot


def _build_demand_quarter_delta_pivot(old_pivot: pd.DataFrame, new_pivot: pd.DataFrame) -> pd.DataFrame:
    """Build demand quarter delta pivot = new - old with full outer alignment."""

    old_work = old_pivot.copy()
    new_work = new_pivot.copy()
    if "psf" not in old_work.columns:
        old_work["psf"] = pd.Series(dtype="string")
    if "psf" not in new_work.columns:
        new_work["psf"] = pd.Series(dtype="string")

    old_work = old_work.set_index("psf")
    new_work = new_work.set_index("psf")

    old_cols = [c for c in old_work.columns]
    new_cols = [c for c in new_work.columns]
    quarter_cols = _sorted_numeric_columns(list(set(old_cols) | set(new_cols)))

    all_psf = old_work.index.union(new_work.index)
    old_aligned = old_work.reindex(index=all_psf, columns=quarter_cols, fill_value=0)
    new_aligned = new_work.reindex(index=all_psf, columns=quarter_cols, fill_value=0)

    delta = new_aligned.subtract(old_aligned, fill_value=0)
    for col in delta.columns:
        vals = pd.to_numeric(delta[col], errors="coerce")
        vals = vals.where(vals.isna(), vals.round(0))
        delta[col] = vals.fillna(0).astype("Int64")
    return delta.reset_index()


def _build_soic_quarter_report_pivot(soic_grouped: pd.DataFrame, report_name: str) -> pd.DataFrame:
    """Build SOIC output-quarter pivot for one report.

    Quarter is derived from `soic_out_month` (output landing timeline).
    """

    if soic_grouped.empty:
        return pd.DataFrame(columns=["psf"])

    subset = soic_grouped.loc[soic_grouped["report_name"] == report_name].copy()
    if subset.empty:
        return pd.DataFrame(columns=["psf"])

    subset["soic_out_quarter"] = _month_code_to_quarter_code(subset["soic_out_month"])
    subset = subset.dropna(subset=["soic_out_quarter"]).copy()
    if subset.empty:
        return pd.DataFrame(columns=["psf"])

    grouped = (
        subset.groupby(["psf", "soic_out_quarter"], dropna=False, as_index=False)
        .agg(soic_wafer_qty=("soic_wafer_qty", "sum"))
        .sort_values(["psf", "soic_out_quarter"], kind="stable")
        .reset_index(drop=True)
    )

    pivot = grouped.pivot_table(
        index="psf",
        columns="soic_out_quarter",
        values="soic_wafer_qty",
        aggfunc="sum",
        fill_value=0,
    )
    pivot = pivot.reindex(columns=_sorted_numeric_columns(list(pivot.columns)), fill_value=0)
    pivot = pivot.reset_index()
    pivot.columns.name = None

    for col in [c for c in pivot.columns if c != "psf"]:
        pivot[col] = pd.to_numeric(pivot[col], errors="coerce").fillna(0).astype("Int64")
    return pivot


def _build_soic_quarter_delta_pivot(old_pivot: pd.DataFrame, new_pivot: pd.DataFrame) -> pd.DataFrame:
    """Build SOIC output-quarter delta pivot = new - old with full outer alignment."""

    old_work = old_pivot.copy()
    new_work = new_pivot.copy()
    if "psf" not in old_work.columns:
        old_work["psf"] = pd.Series(dtype="string")
    if "psf" not in new_work.columns:
        new_work["psf"] = pd.Series(dtype="string")

    old_work = old_work.set_index("psf")
    new_work = new_work.set_index("psf")

    old_cols = [c for c in old_work.columns]
    new_cols = [c for c in new_work.columns]
    quarter_cols = _sorted_numeric_columns(list(set(old_cols) | set(new_cols)))

    all_psf = old_work.index.union(new_work.index)
    old_aligned = old_work.reindex(index=all_psf, columns=quarter_cols, fill_value=0)
    new_aligned = new_work.reindex(index=all_psf, columns=quarter_cols, fill_value=0)

    delta = new_aligned.subtract(old_aligned, fill_value=0)
    for col in delta.columns:
        delta[col] = pd.to_numeric(delta[col], errors="coerce").fillna(0).astype("Int64")

    return delta.reset_index()


def _build_interposer_quarter_report_pivot(cowos_grouped: pd.DataFrame, report_name: str) -> pd.DataFrame:
    """Build Interposer output-quarter pivot for one report.

    Quarter is derived from `cowos_out_month` (output landing timeline).
    """

    if cowos_grouped.empty:
        return pd.DataFrame(columns=["psf"])

    subset = cowos_grouped.loc[cowos_grouped["report_name"] == report_name].copy()
    if subset.empty:
        return pd.DataFrame(columns=["psf"])

    subset["cowos_out_quarter"] = _month_code_to_quarter_code(subset["cowos_out_month"])
    subset = subset.dropna(subset=["cowos_out_quarter"]).copy()
    if subset.empty:
        return pd.DataFrame(columns=["psf"])

    grouped = (
        subset.groupby(["psf", "cowos_out_quarter"], dropna=False, as_index=False)
        .agg(interposer_qty=("interposer_qty", "sum"))
        .sort_values(["psf", "cowos_out_quarter"], kind="stable")
        .reset_index(drop=True)
    )

    pivot = grouped.pivot_table(
        index="psf",
        columns="cowos_out_quarter",
        values="interposer_qty",
        aggfunc="sum",
        fill_value=0,
    )
    pivot = pivot.reindex(columns=_sorted_numeric_columns(list(pivot.columns)), fill_value=0)
    pivot = pivot.reset_index()
    pivot.columns.name = None

    for col in [c for c in pivot.columns if c != "psf"]:
        pivot[col] = pd.to_numeric(pivot[col], errors="coerce").fillna(0).astype("Int64")
    return pivot


def _build_ivr_quarter_report_pivot(ivr_grouped: pd.DataFrame, report_name: str) -> pd.DataFrame:
    """Build IVR output-quarter pivot for one report."""

    if ivr_grouped.empty:
        return pd.DataFrame(columns=["psf"])

    subset = ivr_grouped.loc[ivr_grouped["report_name"] == report_name].copy()
    if subset.empty:
        return pd.DataFrame(columns=["psf"])

    subset["ivr_out_quarter"] = _month_code_to_quarter_code(subset["ivr_out_month"])
    subset = subset.dropna(subset=["ivr_out_quarter"]).copy()
    if subset.empty:
        return pd.DataFrame(columns=["psf"])

    grouped = (
        subset.groupby(["psf", "ivr_out_quarter"], dropna=False, as_index=False)
        .agg(ivr_wafer=("ivr_wafer", "sum"))
        .sort_values(["psf", "ivr_out_quarter"], kind="stable")
        .reset_index(drop=True)
    )

    pivot = grouped.pivot_table(
        index="psf",
        columns="ivr_out_quarter",
        values="ivr_wafer",
        aggfunc="sum",
        fill_value=0,
    )
    pivot = pivot.reindex(columns=_sorted_numeric_columns(list(pivot.columns)), fill_value=0)
    pivot = pivot.reset_index()
    pivot.columns.name = None
    for col in [c for c in pivot.columns if c != "psf"]:
        pivot[col] = pd.to_numeric(pivot[col], errors="coerce").fillna(0).astype("Int64")
    return pivot


def _build_ivr_quarter_delta_pivot(old_pivot: pd.DataFrame, new_pivot: pd.DataFrame) -> pd.DataFrame:
    """Build IVR output-quarter delta pivot = new - old with full outer alignment."""

    old_work = old_pivot.copy()
    new_work = new_pivot.copy()
    if "psf" not in old_work.columns:
        old_work["psf"] = pd.Series(dtype="string")
    if "psf" not in new_work.columns:
        new_work["psf"] = pd.Series(dtype="string")

    old_work = old_work.set_index("psf")
    new_work = new_work.set_index("psf")
    old_cols = [c for c in old_work.columns]
    new_cols = [c for c in new_work.columns]
    quarter_cols = _sorted_numeric_columns(list(set(old_cols) | set(new_cols)))

    all_psf = old_work.index.union(new_work.index)
    old_aligned = old_work.reindex(index=all_psf, columns=quarter_cols, fill_value=0)
    new_aligned = new_work.reindex(index=all_psf, columns=quarter_cols, fill_value=0)
    delta = new_aligned.subtract(old_aligned, fill_value=0)
    for col in delta.columns:
        delta[col] = pd.to_numeric(delta[col], errors="coerce").fillna(0).astype("Int64")
    return delta.reset_index()


def _build_interposer_quarter_delta_pivot(old_pivot: pd.DataFrame, new_pivot: pd.DataFrame) -> pd.DataFrame:
    """Build Interposer output-quarter delta pivot = new - old with full outer alignment."""

    old_work = old_pivot.copy()
    new_work = new_pivot.copy()
    if "psf" not in old_work.columns:
        old_work["psf"] = pd.Series(dtype="string")
    if "psf" not in new_work.columns:
        new_work["psf"] = pd.Series(dtype="string")

    old_work = old_work.set_index("psf")
    new_work = new_work.set_index("psf")

    old_cols = [c for c in old_work.columns]
    new_cols = [c for c in new_work.columns]
    quarter_cols = _sorted_numeric_columns(list(set(old_cols) | set(new_cols)))

    all_psf = old_work.index.union(new_work.index)
    old_aligned = old_work.reindex(index=all_psf, columns=quarter_cols, fill_value=0)
    new_aligned = new_work.reindex(index=all_psf, columns=quarter_cols, fill_value=0)

    delta = new_aligned.subtract(old_aligned, fill_value=0)
    for col in delta.columns:
        delta[col] = pd.to_numeric(delta[col], errors="coerce").fillna(0).astype("Int64")

    return delta.reset_index()


def _parse_json_payload(value: Any, default: Any) -> Any:
    """Parse JSON payload from RCA evidence cell."""

    if value is None:
        return default
    if isinstance(value, float) and pd.isna(value):
        return default
    if isinstance(value, (list, dict)):
        return value

    text = str(value).strip()
    if not text:
        return default
    try:
        return json.loads(text)
    except Exception:
        return default


def _payload_to_df(value: Any) -> pd.DataFrame:
    payload = _parse_json_payload(value, [])
    if isinstance(payload, list):
        if not payload:
            return pd.DataFrame()
        if all(isinstance(x, dict) for x in payload):
            return pd.DataFrame(payload)
        return pd.DataFrame({"value": payload})
    if isinstance(payload, dict):
        return pd.DataFrame([payload])
    return pd.DataFrame()


def _month_to_quarter_code(month_code: int) -> int | None:
    year = int(month_code) // 100
    month = int(month_code) % 100
    if month < 1 or month > 12:
        return None
    return int(year * 100 + ((month - 1) // 3 + 1))


def _neighbor_quarters(quarter_code: int) -> set[int]:
    year = int(quarter_code) // 100
    quarter = int(quarter_code) % 100
    if quarter < 1 or quarter > 4:
        return {int(quarter_code)}

    if quarter == 1:
        prev_q = int((year - 1) * 100 + 4)
    else:
        prev_q = int(year * 100 + (quarter - 1))

    if quarter == 4:
        next_q = int((year + 1) * 100 + 1)
    else:
        next_q = int(year * 100 + (quarter + 1))

    return {prev_q, int(quarter_code), next_q}


def _filter_month_df_by_quarters(month_df: pd.DataFrame, target_quarters: set[int]) -> pd.DataFrame:
    if month_df.empty or ("output_month" not in month_df.columns):
        return month_df.copy()

    work = month_df.copy()
    out_month = pd.to_numeric(work["output_month"], errors="coerce")
    out_quarter = out_month.apply(lambda x: _month_to_quarter_code(int(x)) if pd.notna(x) else None)
    mask = out_quarter.isin(target_quarters)
    return work.loc[mask].reset_index(drop=True)


def _filter_quarter_df_by_quarters(quarter_df: pd.DataFrame, target_quarters: set[int]) -> pd.DataFrame:
    if quarter_df.empty or ("output_quarter" not in quarter_df.columns):
        return quarter_df.copy()

    work = quarter_df.copy()
    out_quarter = pd.to_numeric(work["output_quarter"], errors="coerce")
    mask = out_quarter.isin(target_quarters)
    return work.loc[mask].reset_index(drop=True)


def _filter_top_map_by_quarters(top_map: dict[str, Any], target_quarters: set[int]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in top_map.items():
        parsed = pd.to_numeric(pd.Series([key]), errors="coerce").iloc[0]
        if pd.isna(parsed):
            continue
        q = int(parsed)
        if q in target_quarters:
            out[str(q)] = value
    return out


def _render_ct_simulation_detail(
    case_row: pd.Series,
    key_prefix: str = "rca",
    focus_mode: str = "all",
    *,
    show_header: bool = True,
    include_stage_snapshot: bool = True,
    include_output_simulation: bool = True,
) -> None:
    """Render detailed CT simulation tables for one selected RCA case."""

    dev_mode = _is_dev_mode_enabled()
    if show_header:
        st.markdown("**CT Simulation Detail**")
    stage_df = _payload_to_df(case_row.get("ct_stage_snapshot_json"))
    if include_stage_snapshot:
        if not stage_df.empty:
            st.markdown("CT Stage Snapshot")
            _show_dataframe(stage_df, use_container_width=True)
        else:
            st.info("No CT simulation stage snapshot for this case.")

    soic_month_df = _payload_to_df(case_row.get("ct_soic_month_table_json"))
    cowos_month_df = _payload_to_df(case_row.get("ct_cowos_month_table_json"))
    ivr_month_df = _payload_to_df(case_row.get("ct_ivr_month_table_json"))
    soic_quarter_df = _payload_to_df(case_row.get("ct_soic_quarter_table_json"))
    cowos_quarter_df = _payload_to_df(case_row.get("ct_cowos_quarter_table_json"))
    ivr_quarter_df = _payload_to_df(case_row.get("ct_ivr_quarter_table_json"))

    if include_output_simulation:
        if focus_mode == "soic":
            st.markdown("SOIC Output-Month Simulation")
            _show_dataframe(soic_month_df, use_container_width=True)
            st.markdown("SOIC Output-Quarter Rollup")
            _show_dataframe(soic_quarter_df, use_container_width=True)
        elif focus_mode == "cowos":
            st.markdown("COWOS Output-Month Simulation")
            _show_dataframe(cowos_month_df, use_container_width=True)
            st.markdown("COWOS Output-Quarter Rollup")
            _show_dataframe(cowos_quarter_df, use_container_width=True)
        elif focus_mode == "ivr":
            st.markdown("IVR Output-Month Simulation")
            _show_dataframe(ivr_month_df, use_container_width=True)
            st.markdown("IVR Output-Quarter Rollup")
            _show_dataframe(ivr_quarter_df, use_container_width=True)
        else:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("SOIC Output-Month Simulation")
                _show_dataframe(soic_month_df, use_container_width=True)
            with c2:
                st.markdown("COWOS Output-Month Simulation")
                _show_dataframe(cowos_month_df, use_container_width=True)
            with c3:
                st.markdown("IVR Output-Month Simulation")
                _show_dataframe(ivr_month_df, use_container_width=True)

            q1, q2, q3 = st.columns(3)
            with q1:
                st.markdown("SOIC Output-Quarter Rollup")
                _show_dataframe(soic_quarter_df, use_container_width=True)
            with q2:
                st.markdown("COWOS Output-Quarter Rollup")
                _show_dataframe(cowos_quarter_df, use_container_width=True)
            with q3:
                st.markdown("IVR Output-Quarter Rollup")
                _show_dataframe(ivr_quarter_df, use_container_width=True)

        if st.checkbox(
            "Show row-level CT simulation sample",
            value=False,
            key=f"show_ct_row_sample_{key_prefix}",
        ):
            row_sample_df = _payload_to_df(case_row.get("ct_sim_rows_sample_json"))
            if row_sample_df.empty:
                st.info("No row-level simulation sample available.")
            else:
                _show_dataframe(row_sample_df, use_container_width=True)

        if focus_mode == "all":
            formula_payload = _parse_json_payload(case_row.get("ct_formula_trace_json"), [])
            if dev_mode:
                st.markdown("Calculation Logic")
                if isinstance(formula_payload, list) and formula_payload:
                    for line in formula_payload:
                        st.write(f"- {line}")
                else:
                    st.info("No CT formula trace available.")
            elif isinstance(formula_payload, list) and formula_payload:
                st.caption("Calculation logic is available for internal diagnostics.")

    if include_stage_snapshot and (not stage_df.empty):
        st.download_button(
            "Download CT stage snapshot CSV",
            data=_df_to_csv_bytes(stage_df),
            file_name=f"ct_stage_snapshot_{case_row.get('psf', 'case')}_{case_row.get('quarter_code', 'q')}.csv",
            mime="text/csv",
            key=f"download_ct_stage_snapshot_{key_prefix}",
        )
    if include_output_simulation and (focus_mode in {"all", "soic"}) and (not soic_month_df.empty):
        st.download_button(
            "Download SOIC CT month simulation CSV",
            data=_df_to_csv_bytes(soic_month_df),
            file_name=f"ct_soic_month_{case_row.get('psf', 'case')}_{case_row.get('quarter_code', 'q')}.csv",
            mime="text/csv",
            key=f"download_ct_soic_month_{key_prefix}",
        )
    if include_output_simulation and (focus_mode in {"all", "cowos"}) and (not cowos_month_df.empty):
        st.download_button(
            "Download COWOS CT month simulation CSV",
            data=_df_to_csv_bytes(cowos_month_df),
            file_name=f"ct_cowos_month_{case_row.get('psf', 'case')}_{case_row.get('quarter_code', 'q')}.csv",
            mime="text/csv",
            key=f"download_ct_cowos_month_{key_prefix}",
        )
    if include_output_simulation and (focus_mode in {"all", "ivr"}) and (not ivr_month_df.empty):
        st.download_button(
            "Download IVR CT month simulation CSV",
            data=_df_to_csv_bytes(ivr_month_df),
            file_name=f"ct_ivr_month_{case_row.get('psf', 'case')}_{case_row.get('quarter_code', 'q')}.csv",
            mime="text/csv",
            key=f"download_ct_ivr_month_{key_prefix}",
        )


def _render_yield_simulation_detail(
    case_row: pd.Series,
    key_prefix: str = "rca",
    focus_mode: str = "all",
) -> None:
    """Render detailed yield no-change simulation tables for one selected RCA case."""

    dev_mode = _is_dev_mode_enabled()
    st.markdown("**Yield No-Change Simulation Detail**")

    changed_fields = case_row.get("yield_sim_changed_fields")
    changed_stages = case_row.get("yield_sim_changed_stages")
    if changed_fields:
        st.caption(f"Changed yield fields: {changed_fields}")
    if changed_stages:
        st.caption(f"Changed yield stages: {changed_stages}")

    enabled = bool(case_row.get("yield_sim_enabled", False))
    reason = str(case_row.get("yield_sim_reason", ""))
    if not enabled:
        st.info(f"Yield simulation not available for this case. reason={reason}")
        return

    st.caption(
        f"Window basis={case_row.get('yield_sim_window_basis')} | "
        f"detection scope={case_row.get('yield_sim_detection_scope')} | "
        f"psf-invariant={case_row.get('yield_sim_scope_invariant_by_psf')} | "
        f"old rows={case_row.get('yield_sim_old_window_rows')} | "
        f"new rows={case_row.get('yield_sim_new_window_rows')}"
    )

    soic_month_df = _payload_to_df(case_row.get("yield_soic_month_table_json"))
    cowos_month_df = _payload_to_df(case_row.get("yield_cowos_month_table_json"))
    ivr_month_df = _payload_to_df(case_row.get("yield_ivr_month_table_json"))
    soic_quarter_df = _payload_to_df(case_row.get("yield_soic_quarter_table_json"))
    cowos_quarter_df = _payload_to_df(case_row.get("yield_cowos_quarter_table_json"))
    ivr_quarter_df = _payload_to_df(case_row.get("yield_ivr_quarter_table_json"))

    if focus_mode == "soic":
        st.markdown("SOIC Output-Month (Yield No-Change)")
        _show_dataframe(soic_month_df, use_container_width=True)
        st.markdown("SOIC Output-Quarter Rollup (Yield No-Change)")
        _show_dataframe(soic_quarter_df, use_container_width=True)
    elif focus_mode == "cowos":
        st.markdown("COWOS Output-Month (Yield No-Change)")
        _show_dataframe(cowos_month_df, use_container_width=True)
        st.markdown("COWOS Output-Quarter Rollup (Yield No-Change)")
        _show_dataframe(cowos_quarter_df, use_container_width=True)
    elif focus_mode == "ivr":
        st.markdown("IVR Output-Month (Yield No-Change)")
        _show_dataframe(ivr_month_df, use_container_width=True)
        st.markdown("IVR Output-Quarter Rollup (Yield No-Change)")
        _show_dataframe(ivr_quarter_df, use_container_width=True)
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("SOIC Output-Month (Yield No-Change)")
            _show_dataframe(soic_month_df, use_container_width=True)
        with c2:
            st.markdown("COWOS Output-Month (Yield No-Change)")
            _show_dataframe(cowos_month_df, use_container_width=True)
        with c3:
            st.markdown("IVR Output-Month (Yield No-Change)")
            _show_dataframe(ivr_month_df, use_container_width=True)

        q1, q2, q3 = st.columns(3)
        with q1:
            st.markdown("SOIC Output-Quarter Rollup (Yield No-Change)")
            _show_dataframe(soic_quarter_df, use_container_width=True)
        with q2:
            st.markdown("COWOS Output-Quarter Rollup (Yield No-Change)")
            _show_dataframe(cowos_quarter_df, use_container_width=True)
        with q3:
            st.markdown("IVR Output-Quarter Rollup (Yield No-Change)")
            _show_dataframe(ivr_quarter_df, use_container_width=True)

    if st.checkbox(
        "Show row-level Yield simulation sample",
        value=False,
        key=f"show_yield_row_sample_{key_prefix}",
    ):
        row_sample_df = _payload_to_df(case_row.get("yield_sim_rows_sample_json"))
        if row_sample_df.empty:
            st.info("No row-level yield simulation sample available.")
        else:
            _show_dataframe(row_sample_df, use_container_width=True)

    warnings_payload = _parse_json_payload(case_row.get("yield_sim_warnings_json"), [])
    if isinstance(warnings_payload, list) and warnings_payload:
        st.markdown("Warnings")
        for msg in warnings_payload[:50]:
            st.write(f"- {msg}")

    formula_payload = _parse_json_payload(case_row.get("yield_sim_formula_trace_json"), [])
    if isinstance(formula_payload, list) and formula_payload:
        if dev_mode:
            st.markdown("Calculation Logic")
            for line in formula_payload:
                st.write(f"- {line}")
        else:
            st.caption("Calculation logic is available for internal diagnostics.")

    if (focus_mode in {"all", "soic"}) and (not soic_month_df.empty):
        st.download_button(
            "Download SOIC Yield month simulation CSV",
            data=_df_to_csv_bytes(soic_month_df),
            file_name=f"yield_soic_month_{case_row.get('psf', 'case')}_{case_row.get('quarter_code', 'q')}.csv",
            mime="text/csv",
            key=f"download_yield_soic_month_{key_prefix}",
        )
    if (focus_mode in {"all", "cowos"}) and (not cowos_month_df.empty):
        st.download_button(
            "Download COWOS Yield month simulation CSV",
            data=_df_to_csv_bytes(cowos_month_df),
            file_name=f"yield_cowos_month_{case_row.get('psf', 'case')}_{case_row.get('quarter_code', 'q')}.csv",
            mime="text/csv",
            key=f"download_yield_cowos_month_{key_prefix}",
        )
    if (focus_mode in {"all", "ivr"}) and (not ivr_month_df.empty):
        st.download_button(
            "Download IVR Yield month simulation CSV",
            data=_df_to_csv_bytes(ivr_month_df),
            file_name=f"yield_ivr_month_{case_row.get('psf', 'case')}_{case_row.get('quarter_code', 'q')}.csv",
            mime="text/csv",
            key=f"download_yield_ivr_month_{key_prefix}",
        )


def _render_decomposition_detail(
    case_row: pd.Series,
    key_prefix: str = "rca",
    focus_mode: str = "all",
) -> None:
    """Render CT+Yield+Demand decomposition detail tables."""

    dev_mode = _is_dev_mode_enabled()
    st.markdown("**CT+Yield+Demand Decomposition Detail**")

    soic_month_full_df = _payload_to_df(case_row.get("decomp_soic_month_table_json"))
    cowos_month_full_df = _payload_to_df(case_row.get("decomp_cowos_month_table_json"))
    ivr_month_full_df = _payload_to_df(case_row.get("decomp_ivr_month_table_json"))
    soic_quarter_full_df = _payload_to_df(case_row.get("decomp_soic_quarter_table_json"))
    cowos_quarter_full_df = _payload_to_df(case_row.get("decomp_cowos_quarter_table_json"))
    ivr_quarter_full_df = _payload_to_df(case_row.get("decomp_ivr_quarter_table_json"))

    compute_scope = str(case_row.get("decomp_compute_scope", case_row.get("simulation_window_mode", "unknown")))
    scope_invariant = bool(case_row.get("decomp_scope_invariant_by_psf", compute_scope == "full_history"))
    selected_case_q_raw = case_row.get("decomp_selected_case_quarter", case_row.get("quarter_code"))
    selected_case_q = pd.to_numeric(pd.Series([selected_case_q_raw]), errors="coerce").iloc[0]

    display_scope = st.radio(
        "Decomposition display scope",
        options=("Scoped (selected quarter ± adjacent)", "Full history"),
        index=0,
        horizontal=True,
        key=f"decomp_view_mode_{key_prefix}",
        help=(
            "Scoped limits detail view to selected quarter and adjacent quarters. "
            "Full history shows all decomposition rows computed for this PSF."
        ),
    )
    use_scoped_display = display_scope.startswith("Scoped")

    soic_month_df = soic_month_full_df.copy()
    cowos_month_df = cowos_month_full_df.copy()
    ivr_month_df = ivr_month_full_df.copy()
    soic_quarter_df = soic_quarter_full_df.copy()
    cowos_quarter_df = cowos_quarter_full_df.copy()
    ivr_quarter_df = ivr_quarter_full_df.copy()

    soic_top_full = _parse_json_payload(case_row.get("decomp_soic_top_contributor_by_quarter"), {})
    cowos_top_full = _parse_json_payload(case_row.get("decomp_cowos_top_contributor_by_quarter"), {})
    ivr_top_full = _parse_json_payload(case_row.get("decomp_ivr_top_contributor_by_quarter"), {})
    if not isinstance(soic_top_full, dict):
        soic_top_full = {}
    if not isinstance(cowos_top_full, dict):
        cowos_top_full = {}
    if not isinstance(ivr_top_full, dict):
        ivr_top_full = {}
    soic_top = dict(soic_top_full)
    cowos_top = dict(cowos_top_full)
    ivr_top = dict(ivr_top_full)

    if use_scoped_display:
        if pd.isna(selected_case_q):
            st.info("Selected case quarter is unavailable, fallback to full-history display.")
        else:
            target_quarters = _neighbor_quarters(int(selected_case_q))
            soic_month_df = _filter_month_df_by_quarters(soic_month_df, target_quarters)
            cowos_month_df = _filter_month_df_by_quarters(cowos_month_df, target_quarters)
            ivr_month_df = _filter_month_df_by_quarters(ivr_month_df, target_quarters)
            soic_quarter_df = _filter_quarter_df_by_quarters(soic_quarter_df, target_quarters)
            cowos_quarter_df = _filter_quarter_df_by_quarters(cowos_quarter_df, target_quarters)
            ivr_quarter_df = _filter_quarter_df_by_quarters(ivr_quarter_df, target_quarters)
            soic_top = _filter_top_map_by_quarters(soic_top, target_quarters)
            cowos_top = _filter_top_map_by_quarters(cowos_top, target_quarters)
            ivr_top = _filter_top_map_by_quarters(ivr_top, target_quarters)
            st.caption(
                f"Scoped view around selected output quarter {int(selected_case_q)} "
                f"(prev/current/next: {sorted(target_quarters)})."
            )

    if compute_scope == "full_history" and scope_invariant:
        st.caption(
            "Computation scope is full history at PSF level; selecting another quarter of the same PSF can "
            "produce the same full decomposition table."
        )

    st.caption(f"Computation scope: {compute_scope}")
    st.caption(
        "Yield simulation detection scope: "
        f"{case_row.get('yield_sim_detection_scope')} "
        f"(PSF-invariant={case_row.get('yield_sim_scope_invariant_by_psf')})"
    )

    if focus_mode == "soic":
        st.markdown("SOIC Output-Month Decomposition")
        _show_dataframe(soic_month_df, use_container_width=True)
        if dev_mode:
            st.caption("Methodology / Formula Trace is available below for developer diagnostics.")
        else:
            st.caption("Methodology details are available for internal diagnostics.")
        st.markdown("SOIC Output-Quarter Decomposition")
        _show_dataframe(soic_quarter_df, use_container_width=True)
    elif focus_mode == "cowos":
        st.markdown("COWOS Output-Month Decomposition")
        _show_dataframe(cowos_month_df, use_container_width=True)
        if dev_mode:
            st.caption("Methodology / Formula Trace is available below for developer diagnostics.")
        else:
            st.caption("Methodology details are available for internal diagnostics.")
        st.markdown("COWOS Output-Quarter Decomposition")
        _show_dataframe(cowos_quarter_df, use_container_width=True)
    elif focus_mode == "ivr":
        st.markdown("IVR Output-Month Decomposition")
        _show_dataframe(ivr_month_df, use_container_width=True)
        if dev_mode:
            st.caption("Methodology / Formula Trace is available below for developer diagnostics.")
        else:
            st.caption("Methodology details are available for internal diagnostics.")
        st.markdown("IVR Output-Quarter Decomposition")
        _show_dataframe(ivr_quarter_df, use_container_width=True)
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("SOIC Output-Month Decomposition")
            _show_dataframe(soic_month_df, use_container_width=True)
        with c2:
            st.markdown("COWOS Output-Month Decomposition")
            _show_dataframe(cowos_month_df, use_container_width=True)
        with c3:
            st.markdown("IVR Output-Month Decomposition")
            _show_dataframe(ivr_month_df, use_container_width=True)

        if dev_mode:
            st.caption("Methodology / Formula Trace is available below for developer diagnostics.")
        else:
            st.caption("Methodology details are available for internal diagnostics.")
        q1, q2, q3 = st.columns(3)
        with q1:
            st.markdown("SOIC Output-Quarter Decomposition")
            _show_dataframe(soic_quarter_df, use_container_width=True)
        with q2:
            st.markdown("COWOS Output-Quarter Decomposition")
            _show_dataframe(cowos_quarter_df, use_container_width=True)
        with q3:
            st.markdown("IVR Output-Quarter Decomposition")
            _show_dataframe(ivr_quarter_df, use_container_width=True)

    if focus_mode == "soic":
        st.caption(f"Top contributor by SOIC output quarter: {soic_top}")
    elif focus_mode == "cowos":
        st.caption(f"Top contributor by COWOS output quarter: {cowos_top}")
    elif focus_mode == "ivr":
        st.caption(f"Top contributor by IVR output quarter: {ivr_top}")
    else:
        st.caption(f"Top contributor by SOIC output quarter: {soic_top}")
        st.caption(f"Top contributor by COWOS output quarter: {cowos_top}")
        st.caption(f"Top contributor by IVR output quarter: {ivr_top}")

    warnings_payload = _parse_json_payload(case_row.get("decomp_warnings_json"), [])
    if isinstance(warnings_payload, list) and warnings_payload:
        st.markdown("Warnings")
        for msg in warnings_payload[:20]:
            st.write(f"- {msg}")

    formula_payload = _parse_json_payload(case_row.get("decomp_formula_trace_json"), [])
    if isinstance(formula_payload, list) and formula_payload:
        if dev_mode:
            with st.expander("Methodology / Formula Trace", expanded=False):
                for line in formula_payload:
                    st.write(f"- {line}")

    if (focus_mode in {"all", "soic"}) and (not soic_quarter_df.empty):
        st.download_button(
            "Download SOIC decomposition quarter CSV (displayed)",
            data=_df_to_csv_bytes(soic_quarter_df),
            file_name=f"decomp_soic_quarter_{case_row.get('psf', 'case')}_{case_row.get('quarter_code', 'q')}.csv",
            mime="text/csv",
            key=f"download_decomp_soic_quarter_{key_prefix}",
        )
        if use_scoped_display and (not soic_quarter_full_df.empty):
            st.download_button(
                "Download SOIC decomposition quarter CSV (full history)",
                data=_df_to_csv_bytes(soic_quarter_full_df),
                file_name=f"decomp_soic_quarter_full_{case_row.get('psf', 'case')}_{case_row.get('quarter_code', 'q')}.csv",
                mime="text/csv",
                key=f"download_decomp_soic_quarter_full_{key_prefix}",
            )
    if (focus_mode in {"all", "cowos"}) and (not cowos_quarter_df.empty):
        st.download_button(
            "Download COWOS decomposition quarter CSV (displayed)",
            data=_df_to_csv_bytes(cowos_quarter_df),
            file_name=f"decomp_cowos_quarter_{case_row.get('psf', 'case')}_{case_row.get('quarter_code', 'q')}.csv",
            mime="text/csv",
            key=f"download_decomp_cowos_quarter_{key_prefix}",
        )
        if use_scoped_display and (not cowos_quarter_full_df.empty):
            st.download_button(
                "Download COWOS decomposition quarter CSV (full history)",
                data=_df_to_csv_bytes(cowos_quarter_full_df),
                file_name=f"decomp_cowos_quarter_full_{case_row.get('psf', 'case')}_{case_row.get('quarter_code', 'q')}.csv",
                mime="text/csv",
                    key=f"download_decomp_cowos_quarter_full_{key_prefix}",
                )
    if (focus_mode in {"all", "ivr"}) and (not ivr_quarter_df.empty):
        st.download_button(
            "Download IVR decomposition quarter CSV (displayed)",
            data=_df_to_csv_bytes(ivr_quarter_df),
            file_name=f"decomp_ivr_quarter_{case_row.get('psf', 'case')}_{case_row.get('quarter_code', 'q')}.csv",
            mime="text/csv",
            key=f"download_decomp_ivr_quarter_{key_prefix}",
        )
        if use_scoped_display and (not ivr_quarter_full_df.empty):
            st.download_button(
                "Download IVR decomposition quarter CSV (full history)",
                data=_df_to_csv_bytes(ivr_quarter_full_df),
                file_name=f"decomp_ivr_quarter_full_{case_row.get('psf', 'case')}_{case_row.get('quarter_code', 'q')}.csv",
                mime="text/csv",
                key=f"download_decomp_ivr_quarter_full_{key_prefix}",
            )


def _render_ingestion_summary(result: Phase1PipelineResult) -> None:
    """Render ingestion summary section."""

    st.subheader("Ingestion Summary")
    summary_df = pd.DataFrame(result.ingestion_summaries)
    _show_dataframe(summary_df, use_container_width=True)
    st.download_button(
        "Download ingestion summary CSV",
        data=_df_to_csv_bytes(summary_df),
        file_name="ingestion_summary.csv",
        mime="text/csv",
        key="download_ingestion",
    )


def _render_dataframe_block(
    title: str,
    df: pd.DataFrame,
    csv_name: str,
    key_prefix: str,
) -> None:
    """Render a DataFrame plus download button."""

    st.markdown(f"**{title}**")
    _show_dataframe(df, use_container_width=True)
    st.download_button(
        label=f"Download {title} CSV",
        data=_df_to_csv_bytes(df),
        file_name=csv_name,
        mime="text/csv",
        key=f"{key_prefix}_download",
    )


def _render_comparison_block(
    *,
    title: str,
    df: pd.DataFrame,
    old_value_col: str,
    new_value_col: str,
    key_prefix: str,
    csv_name: str,
) -> None:
    """Render one comparison table block with metrics, highlight, and download."""

    st.subheader(title)

    flagged_count = int(df["flag_gt_5pct"].sum()) if "flag_gt_5pct" in df.columns else 0
    new_count = int((df["change_type"] == "new").sum()) if "change_type" in df.columns else 0
    dropped_count = int((df["change_type"] == "dropped").sum()) if "change_type" in df.columns else 0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", len(df))
    col2.metric("Flagged (> threshold)", flagged_count)
    col3.metric("New", new_count)
    col4.metric("Dropped", dropped_count)

    show_flagged_only = st.checkbox(
        "Show flagged rows only",
        value=False,
        key=f"{key_prefix}_show_flagged_only",
    )
    view_df = df[df["flag_gt_5pct"]].copy() if show_flagged_only else df.copy()

    formatters: dict[str, Any] = {
        old_value_col: "{:.0f}",
        new_value_col: "{:.0f}",
        "delta_abs": "{:.0f}",
        "delta_pct": "{:.2%}",
    }
    style_formatters = {**_build_code_style_formatters(view_df), **formatters}

    try:
        styled = view_df.style.format(style_formatters).apply(
            lambda row: ["background-color: #fff3e0" if bool(row.get("flag_gt_5pct", False)) else "" for _ in row],
            axis=1,
        )
        _show_dataframe(styled, use_container_width=True)
    except Exception:
        _show_dataframe(view_df, use_container_width=True)

    st.download_button(
        "Download comparison CSV",
        data=_df_to_csv_bytes(view_df),
        file_name=csv_name,
        mime="text/csv",
        key=f"{key_prefix}_download",
    )


def _build_soic_quarter_comparison_for_ui(result: Phase1PipelineResult) -> pd.DataFrame:
    """Build SOIC output-quarter comparison table for Comparison tab."""

    run_meta = st.session_state.get("phase1_run_meta", {})
    old_report_name_hint = str(run_meta.get("old_report_name", "old_report"))
    new_report_name_hint = str(run_meta.get("new_report_name", "new_report"))
    threshold = float(run_meta.get("threshold", DEFAULT_DELTA_THRESHOLD))

    old_report_name, new_report_name = _resolve_report_names(
        result.soic_grouped,
        old_report_name_hint=old_report_name_hint,
        new_report_name_hint=new_report_name_hint,
    )

    old_soic = result.soic_grouped.loc[
        result.soic_grouped["report_name"] == old_report_name,
        ["psf", "soic_out_month", "soic_wafer_qty"],
    ]
    new_soic = result.soic_grouped.loc[
        result.soic_grouped["report_name"] == new_report_name,
        ["psf", "soic_out_month", "soic_wafer_qty"],
    ]
    return compare_quarterly_soic_wafer(
        old_soic_df=old_soic,
        new_soic_df=new_soic,
        threshold=threshold,
    )


def _build_cowos_quarter_comparison_for_ui(result: Phase1PipelineResult) -> pd.DataFrame:
    """Build COWOS/interposer output-quarter comparison table for RCA trigger."""

    run_meta = st.session_state.get("phase1_run_meta", {})
    old_report_name_hint = str(run_meta.get("old_report_name", "old_report"))
    new_report_name_hint = str(run_meta.get("new_report_name", "new_report"))
    threshold = float(run_meta.get("threshold", DEFAULT_DELTA_THRESHOLD))

    old_report_name, new_report_name = _resolve_report_names(
        result.cowos_grouped,
        old_report_name_hint=old_report_name_hint,
        new_report_name_hint=new_report_name_hint,
    )

    old_cowos = result.cowos_grouped.loc[
        result.cowos_grouped["report_name"] == old_report_name,
        ["psf", "cowos_out_month", "interposer_qty"],
    ]
    new_cowos = result.cowos_grouped.loc[
        result.cowos_grouped["report_name"] == new_report_name,
        ["psf", "cowos_out_month", "interposer_qty"],
    ]
    return compare_quarterly_interposer_qty(
        old_interposer_df=old_cowos,
        new_interposer_df=new_cowos,
        threshold=threshold,
    )


def _build_ivr_quarter_comparison_for_ui(result: Phase1PipelineResult) -> pd.DataFrame:
    """Build IVR output-quarter comparison table for UI/RCA trigger."""

    run_meta = st.session_state.get("phase1_run_meta", {})
    old_report_name_hint = str(run_meta.get("old_report_name", "old_report"))
    new_report_name_hint = str(run_meta.get("new_report_name", "new_report"))
    threshold = float(run_meta.get("threshold", DEFAULT_DELTA_THRESHOLD))

    old_report_name, new_report_name = _resolve_report_names(
        result.ivr_grouped,
        old_report_name_hint=old_report_name_hint,
        new_report_name_hint=new_report_name_hint,
    )

    old_ivr = result.ivr_grouped.loc[
        result.ivr_grouped["report_name"] == old_report_name,
        ["psf", "ivr_out_month", "ivr_wafer"],
    ]
    new_ivr = result.ivr_grouped.loc[
        result.ivr_grouped["report_name"] == new_report_name,
        ["psf", "ivr_out_month", "ivr_wafer"],
    ]
    return compare_quarterly_ivr_wafer(
        old_ivr_df=old_ivr,
        new_ivr_df=new_ivr,
        threshold=threshold,
    )


def _build_rca_trigger_comparison_from_soic(result: Phase1PipelineResult) -> pd.DataFrame:
    """Build RCA-compatible case table using SOIC-quarter comparison flags.

    RCA internals currently validate a demand-style comparison schema. This
    adapter preserves that interface while switching trigger cases to SOIC
    wafer quarterly deltas.
    """

    soic_cmp = _build_soic_quarter_comparison_for_ui(result)
    if soic_cmp.empty:
        return pd.DataFrame(
            columns=[
                "psf",
                "quarter_code",
                "old_demand",
                "new_demand",
                "delta_abs",
                "delta_pct",
                "flag_gt_5pct",
            ]
        )

    out = soic_cmp.rename(
        columns={
            "old_soic_wafer_qty": "old_demand",
            "new_soic_wafer_qty": "new_demand",
        }
    ).copy()
    out["old_demand"] = pd.to_numeric(out["old_demand"], errors="coerce").fillna(0).astype("Int64")
    out["new_demand"] = pd.to_numeric(out["new_demand"], errors="coerce").fillna(0).astype("Int64")
    out["quarter_code"] = pd.to_numeric(out["quarter_code"], errors="coerce").astype("Int64")
    out["delta_abs"] = pd.to_numeric(out["delta_abs"], errors="coerce")
    out["delta_pct"] = pd.to_numeric(out["delta_pct"], errors="coerce")
    out["flag_gt_5pct"] = out["flag_gt_5pct"].fillna(False).astype(bool)
    return out.loc[
        :,
        [
            "psf",
            "quarter_code",
            "old_demand",
            "new_demand",
            "delta_abs",
            "delta_pct",
            "flag_gt_5pct",
        ],
    ]


def _build_rca_trigger_comparison_from_cowos(result: Phase1PipelineResult) -> pd.DataFrame:
    """Build RCA-compatible case table using COWOS/interposer quarterly flags."""

    cowos_cmp = _build_cowos_quarter_comparison_for_ui(result)
    if cowos_cmp.empty:
        return pd.DataFrame(
            columns=[
                "psf",
                "quarter_code",
                "old_demand",
                "new_demand",
                "delta_abs",
                "delta_pct",
                "flag_gt_5pct",
            ]
        )

    out = cowos_cmp.rename(
        columns={
            "old_interposer_qty": "old_demand",
            "new_interposer_qty": "new_demand",
        }
    ).copy()
    out["old_demand"] = pd.to_numeric(out["old_demand"], errors="coerce").fillna(0).astype("Int64")
    out["new_demand"] = pd.to_numeric(out["new_demand"], errors="coerce").fillna(0).astype("Int64")
    out["quarter_code"] = pd.to_numeric(out["quarter_code"], errors="coerce").astype("Int64")
    out["delta_abs"] = pd.to_numeric(out["delta_abs"], errors="coerce")
    out["delta_pct"] = pd.to_numeric(out["delta_pct"], errors="coerce")
    out["flag_gt_5pct"] = out["flag_gt_5pct"].fillna(False).astype(bool)
    return out.loc[
        :,
        [
            "psf",
            "quarter_code",
            "old_demand",
            "new_demand",
            "delta_abs",
            "delta_pct",
            "flag_gt_5pct",
        ],
    ]


def _build_rca_trigger_comparison_from_ivr(result: Phase1PipelineResult) -> pd.DataFrame:
    """Build RCA-compatible case table using IVR quarterly flags."""

    ivr_cmp = _build_ivr_quarter_comparison_for_ui(result)
    if ivr_cmp.empty:
        return pd.DataFrame(
            columns=[
                "psf",
                "quarter_code",
                "old_demand",
                "new_demand",
                "delta_abs",
                "delta_pct",
                "flag_gt_5pct",
            ]
        )

    out = ivr_cmp.rename(
        columns={
            "old_ivr_wafer": "old_demand",
            "new_ivr_wafer": "new_demand",
        }
    ).copy()
    out["old_demand"] = pd.to_numeric(out["old_demand"], errors="coerce").fillna(0).astype("Int64")
    out["new_demand"] = pd.to_numeric(out["new_demand"], errors="coerce").fillna(0).astype("Int64")
    out["quarter_code"] = pd.to_numeric(out["quarter_code"], errors="coerce").astype("Int64")
    out["delta_abs"] = pd.to_numeric(out["delta_abs"], errors="coerce")
    out["delta_pct"] = pd.to_numeric(out["delta_pct"], errors="coerce")
    out["flag_gt_5pct"] = out["flag_gt_5pct"].fillna(False).astype(bool)
    return out.loc[
        :,
        [
            "psf",
            "quarter_code",
            "old_demand",
            "new_demand",
            "delta_abs",
            "delta_pct",
            "flag_gt_5pct",
        ],
    ]


def _build_yield_change_pivots_for_output_quarter(
    detail_df: pd.DataFrame,
    old_report_name: str,
    new_report_name: str,
    output_quarter: int,
    case_quarter_basis: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Build old/new/delta yield-factor avg pivots filtered by output quarter basis."""

    month_col_by_basis = {
        "soic_output_quarter": "soic_out_month",
        "cowos_output_quarter": "cowos_out_month",
        "ivr_output_quarter": "ivr_out_month",
    }
    extra_factor_cols_by_basis = {
        "soic_output_quarter": ["soic_ndpw"],
        "cowos_output_quarter": ["interposer_ndpw"],
        "ivr_output_quarter": ["ivr_dpw"],
    }
    month_col = month_col_by_basis.get(str(case_quarter_basis))
    if month_col is None:
        empty = pd.DataFrame()
        return empty, empty, empty, []

    yield_fields = [
        "yield_soic_aggregated",
        "yield_interposer_bump",
        "yield_board",
        "yield_tmp",
        "yield_cow",
        "yield_os",
        "yield_ast",
        "yield_ubi",
        "yield_ft",
        "yield_slt",
        "yield_fuse_pack",
    ]
    factor_fields = yield_fields + extra_factor_cols_by_basis.get(str(case_quarter_basis), [])
    available_yield_fields = [c for c in factor_fields if c in detail_df.columns]
    if not available_yield_fields:
        empty = pd.DataFrame()
        return empty, empty, empty, []

    work = detail_df.loc[:, ["report_name", "psf", month_col] + available_yield_fields].copy()
    work[month_col] = pd.to_numeric(work[month_col], errors="coerce").astype("Int64")
    work["output_quarter"] = (
        (work[month_col] // 100) * 100 + ((work[month_col] % 100 - 1) // 3 + 1)
    ).astype("Int64")
    work = work[work["output_quarter"] == int(output_quarter)].copy()
    if work.empty:
        empty = pd.DataFrame()
        return empty, empty, empty, available_yield_fields

    old_df = work[work["report_name"] == old_report_name]
    new_df = work[work["report_name"] == new_report_name]

    old_pivot = old_df.groupby("psf", dropna=False)[available_yield_fields].mean(numeric_only=True)
    new_pivot = new_df.groupby("psf", dropna=False)[available_yield_fields].mean(numeric_only=True)

    all_psf = old_pivot.index.union(new_pivot.index)
    old_pivot = old_pivot.reindex(all_psf)
    new_pivot = new_pivot.reindex(all_psf)
    delta_pivot = new_pivot - old_pivot
    return old_pivot, new_pivot, delta_pivot, available_yield_fields


def _build_yield_change_pivots_for_output_month(
    detail_df: pd.DataFrame,
    old_report_name: str,
    new_report_name: str,
    output_quarter: int,
    case_quarter_basis: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], str | None]:
    """Build old/new/delta yield-factor avg pivots at output-month level."""

    month_col_by_basis = {
        "soic_output_quarter": "soic_out_month",
        "cowos_output_quarter": "cowos_out_month",
        "ivr_output_quarter": "ivr_out_month",
    }
    extra_factor_cols_by_basis = {
        "soic_output_quarter": ["soic_ndpw"],
        "cowos_output_quarter": ["interposer_ndpw"],
        "ivr_output_quarter": ["ivr_dpw"],
    }
    month_col = month_col_by_basis.get(str(case_quarter_basis))
    if month_col is None:
        empty = pd.DataFrame()
        return empty, empty, empty, [], None

    yield_fields = [
        "yield_soic_aggregated",
        "yield_interposer_bump",
        "yield_board",
        "yield_tmp",
        "yield_cow",
        "yield_os",
        "yield_ast",
        "yield_ubi",
        "yield_ft",
        "yield_slt",
        "yield_fuse_pack",
    ]
    factor_fields = yield_fields + extra_factor_cols_by_basis.get(str(case_quarter_basis), [])
    available_yield_fields = [c for c in factor_fields if c in detail_df.columns]
    if not available_yield_fields:
        empty = pd.DataFrame()
        return empty, empty, empty, [], month_col

    work = detail_df.loc[:, ["report_name", "psf", month_col] + available_yield_fields].copy()
    work[month_col] = pd.to_numeric(work[month_col], errors="coerce").astype("Int64")
    work["output_quarter"] = (
        (work[month_col] // 100) * 100 + ((work[month_col] % 100 - 1) // 3 + 1)
    ).astype("Int64")
    work = work[work["output_quarter"] == int(output_quarter)].copy()
    if work.empty:
        empty = pd.DataFrame()
        return empty, empty, empty, available_yield_fields, month_col

    old_df = work[work["report_name"] == old_report_name]
    new_df = work[work["report_name"] == new_report_name]

    group_keys = ["psf", month_col]
    old_pivot = old_df.groupby(group_keys, dropna=False)[available_yield_fields].mean(numeric_only=True)
    new_pivot = new_df.groupby(group_keys, dropna=False)[available_yield_fields].mean(numeric_only=True)

    all_index = old_pivot.index.union(new_pivot.index).sort_values()
    old_pivot = old_pivot.reindex(all_index)
    new_pivot = new_pivot.reindex(all_index)
    delta_pivot = new_pivot - old_pivot
    return old_pivot, new_pivot, delta_pivot, available_yield_fields, month_col


def _render_output_quarter_yield_change_block(
    result: Phase1PipelineResult,
    selected_row: pd.Series,
    state_prefix: str,
    case_quarter_basis: str,
) -> None:
    """Render yield-change pivots for selected output-quarter RCA trigger."""

    quarter_code_val = pd.to_numeric(pd.Series([selected_row.get("quarter_code")]), errors="coerce").iloc[0]
    if pd.isna(quarter_code_val):
        return
    output_quarter = int(quarter_code_val)

    run_meta = st.session_state.get("phase1_run_meta", {})
    old_report_name_hint = str(run_meta.get("old_report_name", "old_report"))
    new_report_name_hint = str(run_meta.get("new_report_name", "new_report"))
    old_report_name, new_report_name = _resolve_report_names(
        result.quarterly_grouped,
        old_report_name_hint=old_report_name_hint,
        new_report_name_hint=new_report_name_hint,
    )
    old_source_file = run_meta.get("old_source_file")
    new_source_file = run_meta.get("new_source_file")
    old_title = _extract_file_stem(old_source_file, old_report_name)
    new_title = _extract_file_stem(new_source_file, new_report_name)

    old_pivot, new_pivot, delta_pivot, yield_cols = _build_yield_change_pivots_for_output_quarter(
        detail_df=result.canonical_detail,
        old_report_name=old_report_name,
        new_report_name=new_report_name,
        output_quarter=output_quarter,
        case_quarter_basis=case_quarter_basis,
    )

    basis_label = {
        "soic_output_quarter": "SOIC",
        "cowos_output_quarter": "COWOS",
        "ivr_output_quarter": "IVR",
    }.get(str(case_quarter_basis), "Output")

    st.markdown(f"**Yield Change (Avg) by {basis_label} Output Quarter**")
    st.caption(
        f"Filter: {case_quarter_basis}={output_quarter}. "
        "Rows=PSF, Columns=yield and DPW/NDPW factors, Values=avg."
    )

    if old_pivot.empty and new_pivot.empty:
        st.info("No yield rows found for this output quarter.")
        return

    threshold = float(RCAConfig().yield_change_threshold_pct)
    styles = pd.DataFrame("", index=new_pivot.index, columns=new_pivot.columns)
    if not delta_pivot.empty:
        change_mask = delta_pivot.abs() >= threshold
        styles = styles.where(~change_mask, "background-color: #fff3e0")

    old_display = _format_yield_display_df(old_pivot.reset_index(), yield_cols)
    new_display = _format_yield_display_df(new_pivot.reset_index(), yield_cols)
    delta_display = _format_yield_display_df(delta_pivot.reset_index(), yield_cols)

    st.markdown(f"**{old_title} (Old Report)**")
    _show_dataframe(old_display, use_container_width=True)

    st.markdown(f"**{new_title} (New Report)**")
    try:
        format_map = {col: "{:.4f}" for col in yield_cols if col in new_display.columns}
        style_format_map = {**_build_code_style_formatters(new_display), **format_map}
        styled_new = new_display.style.format(style_format_map)
        if yield_cols:
            style_matrix = pd.DataFrame("", index=new_display.index, columns=new_display.columns)
            for col in yield_cols:
                if col in style_matrix.columns and col in styles.columns:
                    style_matrix[col] = styles[col].values
            styled_new = styled_new.apply(lambda _: style_matrix, axis=None)
        _show_dataframe(styled_new, use_container_width=True)
    except Exception:
        _show_dataframe(new_display, use_container_width=True)

    st.markdown("**Delta (New - Old)**")
    _show_dataframe(delta_display, use_container_width=True)
    st.caption(f"Highlighted cells in New Report where abs(delta) >= {threshold:.4f}.")


def _render_output_month_yield_change_block(
    result: Phase1PipelineResult,
    selected_row: pd.Series,
    state_prefix: str,
    case_quarter_basis: str,
) -> None:
    """Render yield-change pivots for selected output-quarter at output-month level."""

    quarter_code_val = pd.to_numeric(pd.Series([selected_row.get("quarter_code")]), errors="coerce").iloc[0]
    if pd.isna(quarter_code_val):
        return
    output_quarter = int(quarter_code_val)

    run_meta = st.session_state.get("phase1_run_meta", {})
    old_report_name_hint = str(run_meta.get("old_report_name", "old_report"))
    new_report_name_hint = str(run_meta.get("new_report_name", "new_report"))
    old_report_name, new_report_name = _resolve_report_names(
        result.quarterly_grouped,
        old_report_name_hint=old_report_name_hint,
        new_report_name_hint=new_report_name_hint,
    )
    old_source_file = run_meta.get("old_source_file")
    new_source_file = run_meta.get("new_source_file")
    old_title = _extract_file_stem(old_source_file, old_report_name)
    new_title = _extract_file_stem(new_source_file, new_report_name)

    old_pivot, new_pivot, delta_pivot, yield_cols, month_col = _build_yield_change_pivots_for_output_month(
        detail_df=result.canonical_detail,
        old_report_name=old_report_name,
        new_report_name=new_report_name,
        output_quarter=output_quarter,
        case_quarter_basis=case_quarter_basis,
    )

    basis_label = {
        "soic_output_quarter": "SOIC",
        "cowos_output_quarter": "COWOS",
        "ivr_output_quarter": "IVR",
    }.get(str(case_quarter_basis), "Output")

    st.markdown(f"**Yield Change (Avg) by {basis_label} Output Monthly**")
    st.caption(
        f"Filter: {case_quarter_basis}={output_quarter}. "
        f"Rows=(PSF, {month_col or 'output_month'}), Columns=yield and DPW/NDPW factors, Values=avg."
    )

    if old_pivot.empty and new_pivot.empty:
        st.info("No yield rows found for this output quarter at output-month level.")
        return

    threshold = float(RCAConfig().yield_change_threshold_pct)
    styles = pd.DataFrame("", index=new_pivot.index, columns=new_pivot.columns)
    if not delta_pivot.empty:
        change_mask = delta_pivot.abs() >= threshold
        styles = styles.where(~change_mask, "background-color: #fff3e0")

    old_display = _format_yield_display_df(old_pivot.reset_index(), yield_cols)
    new_display = _format_yield_display_df(new_pivot.reset_index(), yield_cols)
    delta_display = _format_yield_display_df(delta_pivot.reset_index(), yield_cols)

    st.markdown(f"**{old_title} (Old Report)**")
    _show_dataframe(old_display, use_container_width=True)

    st.markdown(f"**{new_title} (New Report)**")
    try:
        format_map = {col: "{:.4f}" for col in yield_cols if col in new_display.columns}
        style_format_map = {**_build_code_style_formatters(new_display), **format_map}
        styled_new = new_display.style.format(style_format_map)
        if yield_cols:
            style_matrix = pd.DataFrame("", index=new_display.index, columns=new_display.columns)
            styles_reset = styles.reset_index(drop=True)
            for col in yield_cols:
                if col in style_matrix.columns and col in styles_reset.columns:
                    style_matrix[col] = styles_reset[col].values
            styled_new = styled_new.apply(lambda _: style_matrix, axis=None)
        _show_dataframe(styled_new, use_container_width=True)
    except Exception:
        _show_dataframe(new_display, use_container_width=True)

    st.markdown("**Delta (New - Old)**")
    _show_dataframe(delta_display, use_container_width=True)
    st.caption(f"Highlighted cells in New Report where abs(delta) >= {threshold:.4f}.")


def _render_comparison_table(result: Phase1PipelineResult) -> None:
    """Render comparison tab tables for demand and SOIC wafer quantities."""

    _render_comparison_block(
        title="Quarterly Demand Comparison",
        df=result.comparison,
        old_value_col="old_demand",
        new_value_col="new_demand",
        key_prefix="comparison_demand",
        csv_name="quarterly_demand_comparison.csv",
    )

    soic_comparison_df = _build_soic_quarter_comparison_for_ui(result)
    _render_comparison_block(
        title="Quarterly SOIC Wafer Comparison (from SOIC Out Month)",
        df=soic_comparison_df,
        old_value_col="old_soic_wafer_qty",
        new_value_col="new_soic_wafer_qty",
        key_prefix="comparison_soic_wafer",
        csv_name="quarterly_soic_wafer_comparison.csv",
    )

    cowos_comparison_df = _build_cowos_quarter_comparison_for_ui(result)
    _render_comparison_block(
        title="Quarterly COWOS/Interposer Comparison (from COWOS Out Month)",
        df=cowos_comparison_df,
        old_value_col="old_interposer_qty",
        new_value_col="new_interposer_qty",
        key_prefix="comparison_cowos",
        csv_name="quarterly_cowos_comparison.csv",
    )

    ivr_comparison_df = _build_ivr_quarter_comparison_for_ui(result)
    _render_comparison_block(
        title="Quarterly IVR Wafer Comparison (from IVR Out Month)",
        df=ivr_comparison_df,
        old_value_col="old_ivr_wafer",
        new_value_col="new_ivr_wafer",
        key_prefix="comparison_ivr_wafer",
        csv_name="quarterly_ivr_wafer_comparison.csv",
    )


def _render_rca_results_view(
    *,
    result: Phase1PipelineResult,
    rca_df: pd.DataFrame,
    state_prefix: str,
) -> None:
    """Render RCA output table and explanation blocks."""

    total_cases = len(rca_df)
    mixed_cases = int((rca_df["final_driver_family"] == "Mixed").sum()) if "final_driver_family" in rca_df else 0
    timing_cases = int(rca_df["timing_shift_detected"].fillna(False).sum()) if "timing_shift_detected" in rca_df else 0

    c1, c2, c3 = st.columns(3)
    c1.metric("RCA Cases", total_cases)
    c2.metric("Mixed Cases", mixed_cases)
    c3.metric("Timing Shift Cases", timing_cases)

    family_options = ["All"]
    if "primary_driver_family" in rca_df:
        family_options.extend(sorted([str(x) for x in rca_df["primary_driver_family"].dropna().unique().tolist()]))
    family_filter = st.selectbox(
        "Filter by primary driver family",
        options=family_options,
        index=0,
        key=f"rca_family_filter_{state_prefix}",
    )

    view_df = rca_df.copy()
    if family_filter != "All":
        view_df = view_df[view_df["primary_driver_family"] == family_filter].copy()

    key_cols = [
        "psf",
        "quarter_code",
        "final_driver_family",
        "primary_driver_family",
        "primary_driver_stage",
        "secondary_driver_family",
        "confidence",
        "conclusion",
        "changed_ct_fields",
        "ct_changed_stages",
        "ct_stage_delta_weeks_json",
        "ct_impacts_soic",
        "ct_impacts_interposer",
        "ct_impacts_ivr",
        "ct_shift_weeks_soic",
        "ct_shift_weeks_interposer",
        "ct_shift_weeks_ivr",
        "demand_contribution_soic_qty",
        "yield_contribution_soic_qty",
        "ct_shift_soic_qty",
        "demand_contribution_interposer_qty",
        "yield_contribution_interposer_qty",
        "ct_shift_interposer_qty",
        "demand_contribution_ivr_wafer",
        "yield_contribution_ivr_wafer",
        "ct_shift_ivr_qty",
        "contribution_source_mode_requested",
        "contribution_source_mode_effective",
        "contribution_source_quarter",
        "contribution_source_fallback_used",
        "contribution_source_fallback_reason",
        "yield_sim_enabled",
        "yield_sim_reason",
        "yield_sim_window_basis",
        "yield_sim_detection_scope",
        "yield_sim_scope_invariant_by_psf",
        "decomp_compute_scope",
        "decomp_scope_invariant_by_psf",
        "decomp_soic_top_contributor_by_quarter",
        "decomp_cowos_top_contributor_by_quarter",
        "soic_top_impact_output_quarter",
        "cowos_top_impact_output_quarter",
        "ivr_top_impact_output_quarter",
        "timing_shift_detected",
        "shift_direction",
        "shift_from_quarter",
        "shift_to_quarter",
    ]
    key_cols = [col for col in key_cols if col in view_df.columns]

    st.markdown("**RCA Results**")
    if "contribution_source_mode_effective" in view_df.columns:
        mode_values = sorted(
            {
                str(x)
                for x in view_df["contribution_source_mode_effective"].dropna().tolist()
                if str(x).strip()
            }
        )
        fallback_count = 0
        if "contribution_source_fallback_used" in view_df.columns:
            fallback_count = int(pd.to_numeric(view_df["contribution_source_fallback_used"], errors="coerce").fillna(0).astype(int).sum())
        if mode_values:
            st.caption(
                "Contribution source mode (effective): "
                f"{', '.join(mode_values)}. "
                "When mode is `decomp_soic_quarter`, SOIC contribution fields are sourced from decomposition "
                "in both Adjacent and Full history windows; Interposer contribution fields are sourced from "
                "COWOS decomposition in both Adjacent and Full history windows. "
                f"Fallback rows: {fallback_count}."
            )
    with st.expander("RCA Results Table", expanded=False):
        _show_dataframe(view_df.loc[:, key_cols + [c for c in view_df.columns if c not in key_cols]], use_container_width=True)

    st.download_button(
        "Download RCA evidence CSV",
        data=_df_to_csv_bytes(view_df),
        file_name="rca_evidence.csv",
        mime="text/csv",
        key=f"download_rca_{state_prefix}",
    )

    if "explanation" in view_df.columns and not view_df.empty:
        st.markdown("**Case Explanation**")
        case_labels = view_df.apply(
            lambda r: f"{r.get('psf', 'NA')} | {r.get('quarter_code', 'NA')}",
            axis=1,
        ).tolist()
        selected_label = st.selectbox(
            "Select case",
            options=case_labels,
            index=0,
            key=f"rca_case_select_{state_prefix}",
        )
        selected_idx = case_labels.index(selected_label)
        selected_explanation = str(view_df.iloc[selected_idx]["explanation"])
        st.markdown("Explanation")
        st.code(selected_explanation)
        selected_row = view_df.iloc[selected_idx]
        if state_prefix == "soic":
            focus_mode = "soic"
        elif state_prefix == "cowos":
            focus_mode = "cowos"
        elif state_prefix == "ivr":
            focus_mode = "ivr"
        else:
            focus_mode = "all"
        if state_prefix in {"soic", "cowos", "ivr"}:
            with st.expander("CT Stage Snapshot", expanded=True):
                _render_ct_simulation_detail(
                    selected_row,
                    key_prefix=state_prefix,
                    focus_mode=focus_mode,
                    show_header=False,
                    include_stage_snapshot=True,
                    include_output_simulation=False,
                )

            ct_output_label = "CT Output-Month Simulation Detail"
            if focus_mode == "soic":
                ct_output_label = "CT SOIC Output-Month Simulation Detail"
            elif focus_mode == "cowos":
                ct_output_label = "CT COWOS Output-Month Simulation Detail"
            elif focus_mode == "ivr":
                ct_output_label = "CT IVR Output-Month Simulation Detail"

            with st.expander(ct_output_label, expanded=False):
                _render_ct_simulation_detail(
                    selected_row,
                    key_prefix=state_prefix,
                    focus_mode=focus_mode,
                    show_header=False,
                    include_stage_snapshot=False,
                    include_output_simulation=True,
                )

            with st.expander("Yield No-Change Simulation", expanded=False):
                _render_yield_simulation_detail(
                    selected_row,
                    key_prefix=state_prefix,
                    focus_mode=focus_mode,
                )

            with st.expander("CT+Yield+Demand Decomposition", expanded=True):
                _render_decomposition_detail(
                    selected_row,
                    key_prefix=state_prefix,
                    focus_mode=focus_mode,
                )
            case_basis_by_prefix = {
                "soic": "soic_output_quarter",
                "cowos": "cowos_output_quarter",
                "ivr": "ivr_output_quarter",
            }
            _render_output_quarter_yield_change_block(
                result=result,
                selected_row=selected_row,
                state_prefix=state_prefix,
                case_quarter_basis=case_basis_by_prefix.get(state_prefix, "soic_output_quarter"),
            )
            if state_prefix == "soic":
                _render_output_month_yield_change_block(
                    result=result,
                    selected_row=selected_row,
                    state_prefix=state_prefix,
                    case_quarter_basis=case_basis_by_prefix.get(state_prefix, "soic_output_quarter"),
                )
        else:
            _render_ct_simulation_detail(
                selected_row,
                key_prefix=state_prefix,
                focus_mode=focus_mode,
            )


def _render_rca_table(
    *,
    result: Phase1PipelineResult,
    title: str,
    caption: str,
    trigger_df: pd.DataFrame,
    case_quarter_basis: str,
    state_key: str,
    run_button_key: str,
    state_prefix: str,
    enable_ct_window_selector: bool = False,
) -> None:
    """Render one RCA tab with configurable trigger source and case quarter basis."""

    st.subheader(title)
    st.caption(caption)

    simulation_window_mode = "adjacent"
    contribution_source_mode = "legacy_ratio_residual"
    if enable_ct_window_selector:
        selection = st.radio(
            "CT simulation output window",
            options=("Adjacent (prev/current/next)", "Full history (all available months/quarters)"),
            index=0,
            horizontal=True,
            key=f"ct_window_mode_{state_prefix}",
            help=(
                "Adjacent keeps previous/current/next output-quarter scope (default). "
                "Full history includes all available rows for the case PSF in old/new reports."
            ),
        )
        simulation_window_mode = "full_history" if selection.startswith("Full history") else "adjacent"
        # Auto wiring: both adjacent/full-history RCA views use decomposition-sourced SOIC contributions.
        contribution_source_mode = "decomp_soic_quarter"

    mode_suffix = "full" if simulation_window_mode == "full_history" else "adjacent"
    contrib_suffix = "decomp" if contribution_source_mode == "decomp_soic_quarter" else "legacy"
    if enable_ct_window_selector:
        effective_state_key = f"{state_key}_{mode_suffix}_{contrib_suffix}"
        effective_run_button_key = f"{run_button_key}_{mode_suffix}_{contrib_suffix}"
    else:
        effective_state_key = f"{state_key}_{contrib_suffix}"
        effective_run_button_key = f"{run_button_key}_{contrib_suffix}"

    if effective_state_key not in st.session_state:
        if not st.button("Run RCA", key=effective_run_button_key, type="primary"):
            st.info("Click **Run RCA** to analyze flagged quarter changes.")
            return

        try:
            with st.spinner("Running RCA engine..."):
                rca_df = run_rca_for_all_flagged_cases(
                    detail_df=result.canonical_detail,
                    comparison_df=trigger_df,
                    config=RCAConfig(
                        run_flagged_only=True,
                        ct_simulation_window_mode=simulation_window_mode,
                        contribution_source_mode=contribution_source_mode,
                    ),
                    case_quarter_basis=case_quarter_basis,
                )
                st.session_state[effective_state_key] = rca_df
        except SchemaValidationError as exc:
            st.error(f"RCA schema validation error: {exc}")
            return
        except Exception as exc:
            st.exception(exc)
            return

    rca_df = st.session_state.get(effective_state_key, pd.DataFrame())
    if rca_df.empty:
        st.warning("RCA returned no rows for this trigger.")
        return

    _render_rca_results_view(result=result, rca_df=rca_df, state_prefix=state_prefix)


def _render_results(result: Phase1PipelineResult) -> None:
    """Render all output tables from the Phase 1 run."""

    st.success("Phase 1 pipeline completed successfully.")
    _render_ingestion_summary(result)

    tabs = st.tabs(
        [
            "Canonical Detail",
            "SOIC Summary",
            "COWOS Summary",
            "IVR Summary",
            "Demand Summary",
            "Quarterly Summary",
            "Comparison",
            "RCA (Demand Trigger)",
            "RCA (SOIC Trigger)",
            "RCA (CoWos Trigger)",
            "RCA (IVR Trigger)",
        ]
    )

    with tabs[0]:
        _render_dataframe_block(
            title="Canonical detail",
            df=result.canonical_detail,
            csv_name="canonical_detail.csv",
            key_prefix="canonical",
        )

    with tabs[1]:
        _render_dataframe_block(
            title="SOIC grouped",
            df=result.soic_grouped,
            csv_name="soic_grouped.csv",
            key_prefix="soic_grouped",
        )

        run_meta = st.session_state.get("phase1_run_meta", {})
        old_report_name_hint = str(run_meta.get("old_report_name", "old_report"))
        new_report_name_hint = str(run_meta.get("new_report_name", "new_report"))
        old_report_name, new_report_name = _resolve_report_names(
            result.soic_grouped,
            old_report_name_hint=old_report_name_hint,
            new_report_name_hint=new_report_name_hint,
        )
        old_source_file = run_meta.get("old_source_file")
        new_source_file = run_meta.get("new_source_file")

        old_pivot = _build_soic_report_pivot(result.soic_grouped, old_report_name)
        new_pivot = _build_soic_report_pivot(result.soic_grouped, new_report_name)
        delta_pivot = _build_soic_delta_pivot(old_pivot, new_pivot)

        old_title = _extract_file_stem(old_source_file, old_report_name)
        new_title = _extract_file_stem(new_source_file, new_report_name)

        _render_dataframe_block(
            title=old_title,
            df=old_pivot,
            csv_name=f"{old_title}_soic_pivot.csv",
            key_prefix="soic_pivot_old",
        )
        _render_dataframe_block(
            title=new_title,
            df=new_pivot,
            csv_name=f"{new_title}_soic_pivot.csv",
            key_prefix="soic_pivot_new",
        )
        _render_dataframe_block(
            title="Delta (New - Old)",
            df=delta_pivot,
            csv_name="soic_pivot_delta_new_minus_old.csv",
            key_prefix="soic_pivot_delta",
        )

    with tabs[2]:
        _render_dataframe_block(
            title="COWOS grouped",
            df=result.cowos_grouped,
            csv_name="cowos_grouped.csv",
            key_prefix="cowos_grouped",
        )

        run_meta = st.session_state.get("phase1_run_meta", {})
        old_report_name_hint = str(run_meta.get("old_report_name", "old_report"))
        new_report_name_hint = str(run_meta.get("new_report_name", "new_report"))
        old_report_name, new_report_name = _resolve_report_names(
            result.cowos_grouped,
            old_report_name_hint=old_report_name_hint,
            new_report_name_hint=new_report_name_hint,
        )
        old_source_file = run_meta.get("old_source_file")
        new_source_file = run_meta.get("new_source_file")

        old_pivot = _build_cowos_report_pivot(result.cowos_grouped, old_report_name)
        new_pivot = _build_cowos_report_pivot(result.cowos_grouped, new_report_name)
        delta_pivot = _build_cowos_delta_pivot(old_pivot, new_pivot)

        old_title = _extract_file_stem(old_source_file, old_report_name)
        new_title = _extract_file_stem(new_source_file, new_report_name)

        _render_dataframe_block(
            title=old_title,
            df=old_pivot,
            csv_name=f"{old_title}_cowos_pivot.csv",
            key_prefix="cowos_pivot_old",
        )
        _render_dataframe_block(
            title=new_title,
            df=new_pivot,
            csv_name=f"{new_title}_cowos_pivot.csv",
            key_prefix="cowos_pivot_new",
        )
        _render_dataframe_block(
            title="Delta (New - Old)",
            df=delta_pivot,
            csv_name="cowos_pivot_delta_new_minus_old.csv",
            key_prefix="cowos_pivot_delta",
        )

    with tabs[3]:
        _render_dataframe_block(
            title="IVR grouped",
            df=result.ivr_grouped,
            csv_name="ivr_grouped.csv",
            key_prefix="ivr_grouped",
        )

        run_meta = st.session_state.get("phase1_run_meta", {})
        old_report_name_hint = str(run_meta.get("old_report_name", "old_report"))
        new_report_name_hint = str(run_meta.get("new_report_name", "new_report"))
        old_report_name, new_report_name = _resolve_report_names(
            result.ivr_grouped,
            old_report_name_hint=old_report_name_hint,
            new_report_name_hint=new_report_name_hint,
        )
        old_source_file = run_meta.get("old_source_file")
        new_source_file = run_meta.get("new_source_file")

        old_pivot = _build_ivr_report_pivot(result.ivr_grouped, old_report_name)
        new_pivot = _build_ivr_report_pivot(result.ivr_grouped, new_report_name)
        delta_pivot = _build_ivr_delta_pivot(old_pivot, new_pivot)

        old_title = _extract_file_stem(old_source_file, old_report_name)
        new_title = _extract_file_stem(new_source_file, new_report_name)

        _render_dataframe_block(
            title=old_title,
            df=old_pivot,
            csv_name=f"{old_title}_ivr_pivot.csv",
            key_prefix="ivr_pivot_old",
        )
        _render_dataframe_block(
            title=new_title,
            df=new_pivot,
            csv_name=f"{new_title}_ivr_pivot.csv",
            key_prefix="ivr_pivot_new",
        )
        _render_dataframe_block(
            title="Delta (New - Old)",
            df=delta_pivot,
            csv_name="ivr_pivot_delta_new_minus_old.csv",
            key_prefix="ivr_pivot_delta",
        )

    with tabs[4]:
        _render_dataframe_block(
            title="Demand monthly grouped",
            df=result.demand_monthly_grouped,
            csv_name="demand_monthly_grouped.csv",
            key_prefix="demand_monthly_grouped",
        )

        run_meta = st.session_state.get("phase1_run_meta", {})
        old_report_name_hint = str(run_meta.get("old_report_name", "old_report"))
        new_report_name_hint = str(run_meta.get("new_report_name", "new_report"))
        old_report_name, new_report_name = _resolve_report_names(
            result.demand_monthly_grouped,
            old_report_name_hint=old_report_name_hint,
            new_report_name_hint=new_report_name_hint,
        )
        old_source_file = run_meta.get("old_source_file")
        new_source_file = run_meta.get("new_source_file")

        old_pivot = _build_demand_month_report_pivot(result.demand_monthly_grouped, old_report_name)
        new_pivot = _build_demand_month_report_pivot(result.demand_monthly_grouped, new_report_name)
        delta_pivot = _build_demand_month_delta_pivot(old_pivot, new_pivot)

        old_title = _extract_file_stem(old_source_file, old_report_name)
        new_title = _extract_file_stem(new_source_file, new_report_name)

        _render_dataframe_block(
            title=old_title,
            df=old_pivot,
            csv_name=f"{old_title}_demand_month_pivot.csv",
            key_prefix="demand_month_pivot_old",
        )
        _render_dataframe_block(
            title=new_title,
            df=new_pivot,
            csv_name=f"{new_title}_demand_month_pivot.csv",
            key_prefix="demand_month_pivot_new",
        )
        _render_dataframe_block(
            title="Delta (New - Old)",
            df=delta_pivot,
            csv_name="demand_month_pivot_delta_new_minus_old.csv",
            key_prefix="demand_month_pivot_delta",
        )

    with tabs[5]:
        _render_dataframe_block(
            title="Quarterly grouped",
            df=result.quarterly_grouped,
            csv_name="quarterly_grouped.csv",
            key_prefix="quarterly_grouped",
        )
        _render_dataframe_block(
            title="Quarterly pivot display",
            df=result.quarterly_pivot_display,
            csv_name="quarterly_pivot_display.csv",
            key_prefix="quarterly_pivot",
        )

        run_meta = st.session_state.get("phase1_run_meta", {})
        old_report_name_hint = str(run_meta.get("old_report_name", "old_report"))
        new_report_name_hint = str(run_meta.get("new_report_name", "new_report"))
        old_report_name, new_report_name = _resolve_report_names(
            result.quarterly_grouped,
            old_report_name_hint=old_report_name_hint,
            new_report_name_hint=new_report_name_hint,
        )
        old_source_file = run_meta.get("old_source_file")
        new_source_file = run_meta.get("new_source_file")
        old_title = _extract_file_stem(old_source_file, old_report_name)
        new_title = _extract_file_stem(new_source_file, new_report_name)

        st.markdown("**Product Demand Pivot (from Demand Quarter / quarter_code)**")
        demand_old_pivot = _build_demand_quarter_report_pivot(result.quarterly_grouped, old_report_name)
        demand_new_pivot = _build_demand_quarter_report_pivot(result.quarterly_grouped, new_report_name)
        demand_delta_pivot = _build_demand_quarter_delta_pivot(demand_old_pivot, demand_new_pivot)
        _render_dataframe_block(
            title=old_title,
            df=demand_old_pivot,
            csv_name=f"{old_title}_demand_quarter_pivot.csv",
            key_prefix="demand_quarter_pivot_old",
        )
        _render_dataframe_block(
            title=new_title,
            df=demand_new_pivot,
            csv_name=f"{new_title}_demand_quarter_pivot.csv",
            key_prefix="demand_quarter_pivot_new",
        )
        _render_dataframe_block(
            title="Delta (New - Old)",
            df=demand_delta_pivot,
            csv_name="demand_quarter_pivot_delta_new_minus_old.csv",
            key_prefix="demand_quarter_pivot_delta",
        )

        st.markdown("**SOIC Output-Quarter Pivot (from SOIC Out Month)**")
        soic_old_pivot = _build_soic_quarter_report_pivot(result.soic_grouped, old_report_name)
        soic_new_pivot = _build_soic_quarter_report_pivot(result.soic_grouped, new_report_name)
        soic_delta_pivot = _build_soic_quarter_delta_pivot(soic_old_pivot, soic_new_pivot)

        _render_dataframe_block(
            title=old_title,
            df=soic_old_pivot,
            csv_name=f"{old_title}_soic_quarter_pivot.csv",
            key_prefix="soic_quarter_pivot_old",
        )
        _render_dataframe_block(
            title=new_title,
            df=soic_new_pivot,
            csv_name=f"{new_title}_soic_quarter_pivot.csv",
            key_prefix="soic_quarter_pivot_new",
        )
        _render_dataframe_block(
            title="Delta (New - Old)",
            df=soic_delta_pivot,
            csv_name="soic_quarter_pivot_delta_new_minus_old.csv",
            key_prefix="soic_quarter_pivot_delta",
        )

        st.markdown("**Interposer Output-Quarter Pivot (from COWOS Out Month)**")
        interposer_old_pivot = _build_interposer_quarter_report_pivot(result.cowos_grouped, old_report_name)
        interposer_new_pivot = _build_interposer_quarter_report_pivot(result.cowos_grouped, new_report_name)
        interposer_delta_pivot = _build_interposer_quarter_delta_pivot(
            interposer_old_pivot, interposer_new_pivot
        )

        _render_dataframe_block(
            title=old_title,
            df=interposer_old_pivot,
            csv_name=f"{old_title}_interposer_quarter_pivot.csv",
            key_prefix="interposer_quarter_pivot_old",
        )
        _render_dataframe_block(
            title=new_title,
            df=interposer_new_pivot,
            csv_name=f"{new_title}_interposer_quarter_pivot.csv",
            key_prefix="interposer_quarter_pivot_new",
        )
        _render_dataframe_block(
            title="Delta (New - Old)",
            df=interposer_delta_pivot,
            csv_name="interposer_quarter_pivot_delta_new_minus_old.csv",
            key_prefix="interposer_quarter_pivot_delta",
        )

        st.markdown("**IVR Output-Quarter Pivot (from IVR Out Month)**")
        ivr_old_pivot = _build_ivr_quarter_report_pivot(result.ivr_grouped, old_report_name)
        ivr_new_pivot = _build_ivr_quarter_report_pivot(result.ivr_grouped, new_report_name)
        ivr_delta_pivot = _build_ivr_quarter_delta_pivot(ivr_old_pivot, ivr_new_pivot)
        _render_dataframe_block(
            title=old_title,
            df=ivr_old_pivot,
            csv_name=f"{old_title}_ivr_quarter_pivot.csv",
            key_prefix="ivr_quarter_pivot_old",
        )
        _render_dataframe_block(
            title=new_title,
            df=ivr_new_pivot,
            csv_name=f"{new_title}_ivr_quarter_pivot.csv",
            key_prefix="ivr_quarter_pivot_new",
        )
        _render_dataframe_block(
            title="Delta (New - Old)",
            df=ivr_delta_pivot,
            csv_name="ivr_quarter_pivot_delta_new_minus_old.csv",
            key_prefix="ivr_quarter_pivot_delta",
        )

    with tabs[6]:
        _render_comparison_table(result)

    with tabs[7]:
        _render_rca_table(
            result=result,
            title="Root Cause Analysis (RCA)",
            caption="Runs deterministic RCA on flagged demand comparison rows (`flag_gt_5pct=True`).",
            trigger_df=result.comparison,
            case_quarter_basis="demand_quarter",
            state_key="phase2_rca_result_demand",
            run_button_key="run_rca_button_demand",
            state_prefix="demand",
        )

    with tabs[8]:
        _render_rca_table(
            result=result,
            title="Root Cause Analysis (RCA) - SOIC Trigger",
            caption=(
                "Runs deterministic RCA on flagged SOIC quarterly rows "
                "(`abs(soic_wafer_qty_delta_pct) > threshold`)."
            ),
            trigger_df=_build_rca_trigger_comparison_from_soic(result),
            case_quarter_basis="soic_output_quarter",
            state_key="phase2_rca_result_soic",
            run_button_key="run_rca_button_soic",
            state_prefix="soic",
            enable_ct_window_selector=True,
        )

    with tabs[9]:
        _render_rca_table(
            result=result,
            title="Root Cause Analysis (RCA) - CoWos Trigger",
            caption=(
                "Runs deterministic RCA on flagged COWOS/interposer quarterly rows "
                "(`abs(interposer_qty_delta_pct) > threshold`)."
            ),
            trigger_df=_build_rca_trigger_comparison_from_cowos(result),
            case_quarter_basis="cowos_output_quarter",
            state_key="phase2_rca_result_cowos",
            run_button_key="run_rca_button_cowos",
            state_prefix="cowos",
            enable_ct_window_selector=True,
        )

    with tabs[10]:
        _render_rca_table(
            result=result,
            title="Root Cause Analysis (RCA) - IVR Trigger",
            caption=(
                "Runs deterministic RCA on flagged IVR quarterly rows "
                "(`abs(ivr_wafer_delta_pct) > threshold`)."
            ),
            trigger_df=_build_rca_trigger_comparison_from_ivr(result),
            case_quarter_basis="ivr_output_quarter",
            state_key="phase2_rca_result_ivr",
            run_button_key="run_rca_button_ivr",
            state_prefix="ivr",
            enable_ct_window_selector=True,
        )


def main() -> None:
    """Render Streamlit interface and run pipeline on user input."""

    st.title("MI Report Comparison - Phase 1")
    st.caption("Upload two Excel reports to standardize, summarize, and compare demand deltas.")

    with st.expander("What this app does", expanded=False):
        st.markdown(
            "- Standardizes both reports into a canonical schema\n"
            "- Builds SOIC, COWOS, and optional IVR monthly summaries\n"
            "- Builds monthly demand summary pivots by PSF (old/new/delta)\n"
            "- Builds quarterly demand summary and display columns (2H'25, CY26)\n"
            "- Compares old vs new quarterly demand and flags material changes\n"
            "- Keeps Phase 2 RCA fields for later analysis"
        )
        st.markdown("**Required canonical columns after rename:**")
        st.code("\n".join(REQUIRED_PHASE1_COLUMNS))

    with st.sidebar:
        st.header("Run Settings")
        threshold_pct = st.slider(
            "Material delta threshold (%)",
            min_value=1.0,
            max_value=20.0,
            value=float(DEFAULT_DELTA_THRESHOLD * 100),
            step=0.5,
            help="Rows are flagged when abs(delta_pct) exceeds this threshold.",
        )

        old_report_name = st.text_input("Old report label", value="old_report")
        new_report_name = st.text_input("New report label", value="new_report")
        _render_dev_access_control()

    col_left, col_right = st.columns(2)
    with col_left:
        old_file = st.file_uploader(
            "Upload OLD report (.xlsx/.xlsm/.xls)",
            type=["xlsx", "xlsm", "xls"],
            key="old_file",
        )
    with col_right:
        new_file = st.file_uploader(
            "Upload NEW report (.xlsx/.xlsm/.xls)",
            type=["xlsx", "xlsm", "xls"],
            key="new_file",
        )

    old_sheet = None
    new_sheet = None

    if old_file is not None:
        try:
            old_sheets = _list_excel_sheets(old_file.getvalue())
            old_sheet = st.selectbox("OLD report sheet", options=old_sheets, index=0)
        except Exception as exc:
            st.error(f"Unable to read OLD report sheets: {exc}")
            return

    if new_file is not None:
        try:
            new_sheets = _list_excel_sheets(new_file.getvalue())
            new_sheet = st.selectbox("NEW report sheet", options=new_sheets, index=0)
        except Exception as exc:
            st.error(f"Unable to read NEW report sheets: {exc}")
            return

    can_run = bool(old_file and new_file and old_sheet and new_sheet)
    run_clicked = st.button("Run Phase 1 Summary", type="primary", disabled=not can_run)

    if run_clicked:
        try:
            with st.spinner("Processing reports..."):
                old_bytes = old_file.getvalue()
                new_bytes = new_file.getvalue()

                old_raw = _read_excel_sheet(old_bytes, old_sheet)
                new_raw = _read_excel_sheet(new_bytes, new_sheet)

                result = run_phase1_pipeline(
                    old_raw_df=old_raw,
                    new_raw_df=new_raw,
                    old_report_name=old_report_name.strip() or "old_report",
                    new_report_name=new_report_name.strip() or "new_report",
                    old_source_file=old_file.name,
                    new_source_file=new_file.name,
                    threshold=threshold_pct / 100.0,
                )
                st.session_state["phase1_result"] = result
                st.session_state["phase1_run_meta"] = {
                    "old_report_name": old_report_name.strip() or "old_report",
                    "new_report_name": new_report_name.strip() or "new_report",
                    "old_source_file": old_file.name,
                    "new_source_file": new_file.name,
                    "threshold": threshold_pct / 100.0,
                }
                st.session_state.pop("phase2_rca_result", None)
                st.session_state.pop("phase2_rca_result_demand", None)
                st.session_state.pop("phase2_rca_result_soic", None)
                st.session_state.pop("phase2_rca_result_cowos", None)
                st.session_state.pop("phase2_rca_result_ivr", None)
                st.session_state.pop("rca_case_select", None)
                st.session_state.pop("rca_case_select_demand", None)
                st.session_state.pop("rca_case_select_soic", None)
                st.session_state.pop("rca_case_select_cowos", None)
                st.session_state.pop("rca_case_select_ivr", None)

        except SchemaValidationError as exc:
            st.error(f"Schema validation error: {exc}")
            return
        except Exception as exc:
            st.exception(exc)
            return

    if "phase1_result" in st.session_state:
        _render_results(st.session_state["phase1_result"])


if __name__ == "__main__":
    main()
