"""Top-level orchestration for rule-based Phase 2 RCA."""

from __future__ import annotations

import json
import math
from typing import Any

import pandas as pd

from .rca_config import RCAConfig
from .rca_contribution import apply_pure_demand_override, quantify_total_contributions
from .rca_ct import compare_ct_fields, detect_ct_shift
from .rca_explain import build_explanation
from .rca_extract import (
    CTValueDiscrepancyError,
    extract_case_detail,
    get_flagged_cases,
    resolve_report_pair,
    validate_rca_inputs,
)
from .rca_rules import (
    assign_primary_secondary_by_contribution,
    classify_driver_family,
    detect_ct_driver,
    detect_demand_driver,
    detect_yield_driver,
)
from .rca_signals import (
    compute_all_signals,
    is_effective_zero_demand_change,
    safe_abs_delta,
    safe_pct_delta,
)
from .rca_types import RCACaseKey, RCAResult
from .rca_yield import compare_weekly_yields, simulate_yield_no_change

_DECOMP_FLOAT_EPS = 1e-9


def _serialize_distribution(dist: dict[int, float]) -> str:
    return json.dumps({str(k): v for k, v in sorted(dist.items())}, sort_keys=True)


def _serialize_json(value: Any) -> str:
    """Serialize arbitrary evidence payload into JSON string."""

    return json.dumps(value, default=str, sort_keys=False)


def _round_half_away_from_zero(value: float) -> int:
    """Round to nearest integer using half-away-from-zero behavior."""

    v = float(value)
    if v >= 0:
        return int(math.floor(v + 0.5))
    return int(math.ceil(v - 0.5))


def _serialize_whole_number_map(dist: dict[int, float]) -> str:
    """Serialize map values as whole numbers (no decimals)."""

    rounded = {str(k): _round_half_away_from_zero(v) for k, v in sorted(dist.items())}
    return json.dumps(rounded, sort_keys=True)


def _build_output_month_delta_map(
    old_df: pd.DataFrame,
    new_df: pd.DataFrame,
    month_col: str,
    qty_col: str,
) -> dict[int, float]:
    """Build new-old delta map by output month for one qty column."""

    if month_col not in old_df.columns or month_col not in new_df.columns:
        return {}
    if qty_col not in old_df.columns or qty_col not in new_df.columns:
        return {}

    old_work = old_df.loc[:, [month_col, qty_col]].copy()
    new_work = new_df.loc[:, [month_col, qty_col]].copy()
    old_work[month_col] = pd.to_numeric(old_work[month_col], errors="coerce")
    new_work[month_col] = pd.to_numeric(new_work[month_col], errors="coerce")
    old_work[qty_col] = pd.to_numeric(old_work[qty_col], errors="coerce")
    new_work[qty_col] = pd.to_numeric(new_work[qty_col], errors="coerce")
    old_work = old_work.dropna(subset=[month_col, qty_col])
    new_work = new_work.dropna(subset=[month_col, qty_col])

    old_grp = old_work.groupby(month_col, dropna=False)[qty_col].sum(min_count=1).rename("old")
    new_grp = new_work.groupby(month_col, dropna=False)[qty_col].sum(min_count=1).rename("new")
    merged = pd.concat([old_grp, new_grp], axis=1).fillna(0.0)
    delta = merged["new"] - merged["old"]

    out: dict[int, float] = {}
    for month_code, value in delta.sort_index().items():
        month_num = pd.to_numeric(pd.Series([month_code]), errors="coerce").iloc[0]
        if pd.isna(month_num):
            continue
        out[int(month_num)] = float(value)
    return out


def _safe_mean_from_col(df: pd.DataFrame, col: str) -> float:
    """Compute numeric mean from one column, returning NaN when unavailable."""

    if not isinstance(df, pd.DataFrame) or df.empty or col not in df.columns:
        return float("nan")
    values = pd.to_numeric(df[col], errors="coerce").dropna()
    if values.empty:
        return float("nan")
    return float(values.mean())


def _compute_case_scoped_egu_signals(case_data: dict[str, Any]) -> dict[str, float]:
    """Compute EGU old/new/delta from selected case window (old_current/new_current)."""

    old_current = case_data.get("old_current")
    new_current = case_data.get("new_current")
    if not isinstance(old_current, pd.DataFrame):
        old_current = pd.DataFrame()
    if not isinstance(new_current, pd.DataFrame):
        new_current = pd.DataFrame()

    old_soic_egu = _safe_mean_from_col(old_current, "soic_egu")
    new_soic_egu = _safe_mean_from_col(new_current, "soic_egu")
    old_cowos_egu = _safe_mean_from_col(old_current, "cowos_egu")
    new_cowos_egu = _safe_mean_from_col(new_current, "cowos_egu")

    return {
        "old_soic_egu": old_soic_egu,
        "new_soic_egu": new_soic_egu,
        "soic_egu_delta_pct": safe_pct_delta(old_soic_egu, new_soic_egu),
        "soic_egu_delta_abs": safe_abs_delta(old_soic_egu, new_soic_egu),
        "old_cowos_egu": old_cowos_egu,
        "new_cowos_egu": new_cowos_egu,
        "cowos_egu_delta_pct": safe_pct_delta(old_cowos_egu, new_cowos_egu),
        "cowos_egu_delta_abs": safe_abs_delta(old_cowos_egu, new_cowos_egu),
    }


def _month_to_quarter_code(month_code: int) -> int:
    year = int(month_code) // 100
    month = int(month_code) % 100
    quarter = (month - 1) // 3 + 1
    return year * 100 + quarter


def _rollup_output_month_to_quarter(month_map: dict[int, float]) -> dict[int, float]:
    """Roll up month delta map into YYYYQQ quarter delta map."""

    out: dict[int, float] = {}
    for month_code, value in month_map.items():
        quarter_code = _month_to_quarter_code(int(month_code))
        out[quarter_code] = out.get(quarter_code, 0.0) + float(value)
    return dict(sorted(out.items()))


def _top_impact_quarter(quarter_map: dict[int, float]) -> int | None:
    if not quarter_map:
        return None
    return int(max(quarter_map, key=lambda k: abs(float(quarter_map[k]))))


def _df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    if df.empty:
        return []
    work = df.copy()
    for col in work.columns:
        if pd.api.types.is_datetime64_any_dtype(work[col]):
            work[col] = work[col].dt.strftime("%Y-%m-%d")
    work = work.where(pd.notna(work), None)
    return work.to_dict(orient="records")


def _clean_decomp_value(value: float) -> float:
    if pd.isna(value):
        return 0.0
    v = float(value)
    if abs(v) < _DECOMP_FLOAT_EPS:
        return 0.0
    return v


def _abs_or_zero(value: Any) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0.0
    if (not math.isfinite(num)) or pd.isna(num):
        return 0.0
    return abs(num)


def _coerce_records_df(records: Any) -> pd.DataFrame:
    if isinstance(records, list) and records and all(isinstance(x, dict) for x in records):
        return pd.DataFrame(records)
    return pd.DataFrame()


def _month_to_quarter(month_code: int) -> int | None:
    month_int = int(month_code)
    year = month_int // 100
    month = month_int % 100
    if month < 1 or month > 12:
        return None
    return int(year * 100 + ((month - 1) // 3 + 1))


def _select_top_family_with_demand_residual_guard(
    demand_driven_qty: float,
    ct_driven_qty: float,
    yield_driven_qty: float,
    *,
    demand_delta_pct: float,
    minor_demand_threshold: float,
    demand_zero_epsilon_pct: float = _DECOMP_FLOAT_EPS,
) -> tuple[str, bool]:
    demand_abs = _abs_or_zero(demand_driven_qty)
    ct_abs = _abs_or_zero(ct_driven_qty)
    yield_abs = _abs_or_zero(yield_driven_qty)
    demand_delta_abs = _abs_or_zero(demand_delta_pct)

    demand_score = demand_abs
    suppressed = False
    _ = minor_demand_threshold  # kept for backward-compatible function signature.
    demand_zero_eps = max(_DECOMP_FLOAT_EPS, _abs_or_zero(demand_zero_epsilon_pct))
    if demand_delta_abs <= demand_zero_eps and demand_abs > _DECOMP_FLOAT_EPS:
        demand_score = 0.0
        suppressed = True

    ranking = [
        ("Demand", demand_score),
        ("CycleTime", ct_abs),
        ("Yield", yield_abs),
    ]
    max_abs = max(v for _, v in ranking)
    if max_abs <= _DECOMP_FLOAT_EPS:
        return "None", suppressed
    for family, score in ranking:
        if abs(score - max_abs) <= _DECOMP_FLOAT_EPS:
            return family, suppressed
    return "Demand", suppressed


def _reallocate_minor_demand_residual_to_yield(
    work: pd.DataFrame,
    *,
    demand_delta_pct: float,
    minor_demand_threshold: float,
    demand_zero_epsilon_pct: float,
    yield_sim_present_mask: pd.Series | None,
) -> None:
    """Reclassify demand residual to yield under zero-demand and zero-CT conditions."""

    if work.empty:
        return

    demand_delta_abs = _abs_or_zero(demand_delta_pct)
    demand_zero_eps = max(_DECOMP_FLOAT_EPS, _abs_or_zero(demand_zero_epsilon_pct))
    if demand_delta_abs > demand_zero_eps:
        return

    _ = minor_demand_threshold  # kept for backward-compatible function signature.
    demand_vals = pd.to_numeric(work.get("demand_driven_qty", 0.0), errors="coerce").fillna(0.0)
    ct_vals = pd.to_numeric(work.get("ct_driven_qty", 0.0), errors="coerce").fillna(0.0)
    yield_vals = pd.to_numeric(work.get("yield_driven_qty", 0.0), errors="coerce").fillna(0.0)

    realloc_mask = ct_vals.abs() <= _DECOMP_FLOAT_EPS
    if yield_sim_present_mask is not None:
        present = pd.Series(yield_sim_present_mask, index=work.index).fillna(False).astype(bool)
        realloc_mask = realloc_mask & present

    if not bool(realloc_mask.any()):
        return

    work.loc[realloc_mask, "yield_driven_qty"] = (
        yield_vals.loc[realloc_mask] + demand_vals.loc[realloc_mask]
    )
    work.loc[realloc_mask, "demand_driven_qty"] = 0.0


def _build_stream_decomposition(
    ct_month_records: Any,
    ct_aligned_yield_month_records: Any,
    *,
    demand_delta_pct: float,
    minor_demand_threshold: float,
    demand_zero_epsilon_pct: float = _DECOMP_FLOAT_EPS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build month/quarter decomposition table for one output stream."""

    ct_df = _coerce_records_df(ct_month_records)
    y_df = _coerce_records_df(ct_aligned_yield_month_records)

    if ct_df.empty and y_df.empty:
        empty_month = pd.DataFrame(
            columns=[
                "output_month",
                "old_qty",
                "new_actual_qty",
                "new_sim_no_ct_qty",
                "new_sim_no_yield_qty",
                "ct_driven_qty",
                "yield_driven_qty",
                "demand_driven_qty",
            ]
        )
        empty_quarter = pd.DataFrame(
            columns=[
                "output_quarter",
                "old_qty",
                "new_actual_qty",
                "new_sim_no_ct_qty",
                "new_sim_no_yield_qty",
                "ct_driven_qty",
                "yield_driven_qty",
                "demand_driven_qty",
                "abs_demand_driven_qty",
                "abs_ct_driven_qty",
                "abs_yield_driven_qty",
                "top_contributor_family",
                "demand_residual_ignored_for_top_family",
            ]
        )
        return empty_month, empty_quarter

    if "output_month" not in ct_df.columns:
        ct_df["output_month"] = pd.Series(dtype="Int64")
    if "output_month" not in y_df.columns:
        y_df["output_month"] = pd.Series(dtype="Int64")
    ct_df["output_month"] = pd.to_numeric(ct_df["output_month"], errors="coerce")
    y_df["output_month"] = pd.to_numeric(y_df["output_month"], errors="coerce")
    ct_df = ct_df.dropna(subset=["output_month"]).copy()
    y_df = y_df.dropna(subset=["output_month"]).copy()

    months = sorted(
        set(int(x) for x in ct_df["output_month"].tolist())
        | set(int(x) for x in y_df["output_month"].tolist())
    )
    if not months:
        empty_month = pd.DataFrame(
            columns=[
                "output_month",
                "old_qty",
                "new_actual_qty",
                "new_sim_no_ct_qty",
                "new_sim_no_yield_qty",
                "ct_driven_qty",
                "yield_driven_qty",
                "demand_driven_qty",
            ]
        )
        empty_quarter = pd.DataFrame(
            columns=[
                "output_quarter",
                "old_qty",
                "new_actual_qty",
                "new_sim_no_ct_qty",
                "new_sim_no_yield_qty",
                "ct_driven_qty",
                "yield_driven_qty",
                "demand_driven_qty",
                "abs_demand_driven_qty",
                "abs_ct_driven_qty",
                "abs_yield_driven_qty",
                "top_contributor_family",
                "demand_residual_ignored_for_top_family",
            ]
        )
        return empty_month, empty_quarter

    work = pd.DataFrame({"output_month": months})

    ct_cols = ["old_qty", "new_actual_qty", "new_sim_no_ct_qty", "ct_driven_qty"]
    for col in ct_cols:
        if col not in ct_df.columns:
            ct_df[col] = 0.0
        ct_df[col] = pd.to_numeric(ct_df[col], errors="coerce").fillna(0.0)
    if not ct_df.empty:
        ct_agg = ct_df.groupby("output_month", dropna=False)[ct_cols].sum(min_count=1).reset_index()
    else:
        ct_agg = pd.DataFrame(columns=["output_month"] + ct_cols)
    work = work.merge(ct_agg, on="output_month", how="left")

    if "new_sim_no_yield_qty" not in y_df.columns:
        y_df["new_sim_no_yield_qty"] = pd.Series(dtype="float64")
    y_df["new_sim_no_yield_qty"] = pd.to_numeric(y_df["new_sim_no_yield_qty"], errors="coerce")
    if not y_df.empty:
        y_agg = (
            y_df.groupby("output_month", dropna=False)[["new_sim_no_yield_qty"]]
            .sum(min_count=1)
            .reset_index()
        )
    else:
        y_agg = pd.DataFrame(columns=["output_month", "new_sim_no_yield_qty"])
    work = work.merge(y_agg, on="output_month", how="left")

    yield_missing_mask = work["new_sim_no_yield_qty"].isna() if "new_sim_no_yield_qty" in work.columns else None
    yield_sim_present_mask = (
        work["new_sim_no_yield_qty"].notna() if "new_sim_no_yield_qty" in work.columns else None
    )
    for col in ["old_qty", "new_actual_qty", "new_sim_no_ct_qty", "ct_driven_qty"]:
        if col not in work.columns:
            work[col] = 0.0
        work[col] = pd.to_numeric(work[col], errors="coerce").fillna(0.0)
    if "new_sim_no_yield_qty" not in work.columns:
        work["new_sim_no_yield_qty"] = work["new_sim_no_ct_qty"]
    else:
        work["new_sim_no_yield_qty"] = pd.to_numeric(work["new_sim_no_yield_qty"], errors="coerce")
        if y_df.empty:
            work["new_sim_no_yield_qty"] = work["new_sim_no_ct_qty"]
        elif yield_missing_mask is not None:
            work.loc[yield_missing_mask, "new_sim_no_yield_qty"] = work.loc[yield_missing_mask, "new_sim_no_ct_qty"]
        work["new_sim_no_yield_qty"] = work["new_sim_no_yield_qty"].fillna(work["new_sim_no_ct_qty"])

    # Preserve CT formula from existing simulation output.
    ct_from_formula = work["new_actual_qty"] - work["new_sim_no_ct_qty"]
    work["ct_driven_qty"] = ct_from_formula
    work["yield_driven_qty"] = work["new_sim_no_ct_qty"] - work["new_sim_no_yield_qty"]
    work["demand_driven_qty"] = (
        work["new_actual_qty"] - work["old_qty"] - work["ct_driven_qty"] - work["yield_driven_qty"]
    )
    _reallocate_minor_demand_residual_to_yield(
        work,
        demand_delta_pct=demand_delta_pct,
        minor_demand_threshold=minor_demand_threshold,
        demand_zero_epsilon_pct=demand_zero_epsilon_pct,
        yield_sim_present_mask=yield_sim_present_mask,
    )

    for col in [
        "old_qty",
        "new_actual_qty",
        "new_sim_no_ct_qty",
        "new_sim_no_yield_qty",
        "ct_driven_qty",
        "yield_driven_qty",
        "demand_driven_qty",
    ]:
        work[col] = work[col].map(_clean_decomp_value)

    month_table = work.loc[
        :,
        [
            "output_month",
            "old_qty",
            "new_actual_qty",
            "new_sim_no_ct_qty",
            "new_sim_no_yield_qty",
            "ct_driven_qty",
            "yield_driven_qty",
            "demand_driven_qty",
        ],
    ].sort_values("output_month", kind="stable")

    quarter_work = month_table.copy()
    quarter_work["output_quarter"] = quarter_work["output_month"].apply(_month_to_quarter)
    quarter_work = quarter_work.dropna(subset=["output_quarter"])
    if quarter_work.empty:
        quarter_table = pd.DataFrame(
            columns=[
                "output_quarter",
                "old_qty",
                "new_actual_qty",
                "new_sim_no_ct_qty",
                "new_sim_no_yield_qty",
                "ct_driven_qty",
                "yield_driven_qty",
                "demand_driven_qty",
                "abs_demand_driven_qty",
                "abs_ct_driven_qty",
                "abs_yield_driven_qty",
                "top_contributor_family",
                "demand_residual_ignored_for_top_family",
            ]
        )
        return month_table.reset_index(drop=True), quarter_table

    quarter_table = (
        quarter_work.groupby("output_quarter", dropna=False)[
            [
                "old_qty",
                "new_actual_qty",
                "new_sim_no_ct_qty",
                "new_sim_no_yield_qty",
                "ct_driven_qty",
                "yield_driven_qty",
                "demand_driven_qty",
            ]
        ]
        .sum(min_count=1)
        .reset_index()
    )
    for col in [
        "old_qty",
        "new_actual_qty",
        "new_sim_no_ct_qty",
        "new_sim_no_yield_qty",
        "ct_driven_qty",
        "yield_driven_qty",
        "demand_driven_qty",
    ]:
        quarter_table[col] = quarter_table[col].map(_clean_decomp_value)
    quarter_table["abs_demand_driven_qty"] = quarter_table["demand_driven_qty"].abs()
    quarter_table["abs_ct_driven_qty"] = quarter_table["ct_driven_qty"].abs()
    quarter_table["abs_yield_driven_qty"] = quarter_table["yield_driven_qty"].abs()
    top_family_with_flag = quarter_table.apply(
        lambda r: _select_top_family_with_demand_residual_guard(
            r.get("demand_driven_qty", 0.0),
            r.get("ct_driven_qty", 0.0),
            r.get("yield_driven_qty", 0.0),
            demand_delta_pct=demand_delta_pct,
            minor_demand_threshold=minor_demand_threshold,
            demand_zero_epsilon_pct=demand_zero_epsilon_pct,
        ),
        axis=1,
    )
    quarter_table["top_contributor_family"] = [str(x[0]) for x in top_family_with_flag]
    quarter_table["demand_residual_ignored_for_top_family"] = [bool(x[1]) for x in top_family_with_flag]
    quarter_table["output_quarter"] = pd.to_numeric(quarter_table["output_quarter"], errors="coerce").astype("Int64")
    quarter_table = quarter_table.sort_values("output_quarter", kind="stable").reset_index(drop=True)

    return month_table.reset_index(drop=True), quarter_table


def _apply_zero_demand_gate_to_classification(classification: dict[str, Any]) -> dict[str, Any]:
    """Remove Demand from detected families and rebuild final family label."""

    detected_raw = classification.get("detected_families", [])
    detected = [str(x) for x in detected_raw] if isinstance(detected_raw, list) else []
    detected = [fam for fam in detected if fam in {"Demand", "Yield", "CycleTime"} and fam != "Demand"]
    if not detected:
        final = "None"
    elif len(detected) == 1:
        final = detected[0]
    else:
        final = "Mixed"
    return {"detected_families": detected, "final_driver_family": final}


def _build_decomposition_payload(
    ct_shift: dict[str, Any],
    yield_sim: dict[str, Any],
    selected_case_quarter: int | None = None,
    *,
    demand_delta_pct: float = float("nan"),
    minor_demand_threshold: float = 0.0,
    demand_zero_epsilon_pct: float = _DECOMP_FLOAT_EPS,
) -> dict[str, Any]:
    soic_month, soic_quarter = _build_stream_decomposition(
        ct_shift.get("ct_soic_month_table", []),
        yield_sim.get("yield_soic_month_table_ct_aligned", []),
        demand_delta_pct=demand_delta_pct,
        minor_demand_threshold=minor_demand_threshold,
        demand_zero_epsilon_pct=demand_zero_epsilon_pct,
    )
    cowos_month, cowos_quarter = _build_stream_decomposition(
        ct_shift.get("ct_cowos_month_table", []),
        yield_sim.get("yield_cowos_month_table_ct_aligned", []),
        demand_delta_pct=demand_delta_pct,
        minor_demand_threshold=minor_demand_threshold,
        demand_zero_epsilon_pct=demand_zero_epsilon_pct,
    )
    ivr_month, ivr_quarter = _build_stream_decomposition(
        ct_shift.get("ct_ivr_month_table", []),
        yield_sim.get("yield_ivr_month_table_ct_aligned", []),
        demand_delta_pct=demand_delta_pct,
        minor_demand_threshold=minor_demand_threshold,
        demand_zero_epsilon_pct=demand_zero_epsilon_pct,
    )

    soic_top_map = {
        str(int(r["output_quarter"])): str(r["top_contributor_family"])
        for _, r in soic_quarter.iterrows()
        if pd.notna(r.get("output_quarter"))
    }
    cowos_top_map = {
        str(int(r["output_quarter"])): str(r["top_contributor_family"])
        for _, r in cowos_quarter.iterrows()
        if pd.notna(r.get("output_quarter"))
    }
    ivr_top_map = {
        str(int(r["output_quarter"])): str(r["top_contributor_family"])
        for _, r in ivr_quarter.iterrows()
        if pd.notna(r.get("output_quarter"))
    }
    soic_demand_residual_ignored_map = {
        str(int(r["output_quarter"])): True
        for _, r in soic_quarter.iterrows()
        if pd.notna(r.get("output_quarter")) and bool(r.get("demand_residual_ignored_for_top_family", False))
    }
    cowos_demand_residual_ignored_map = {
        str(int(r["output_quarter"])): True
        for _, r in cowos_quarter.iterrows()
        if pd.notna(r.get("output_quarter")) and bool(r.get("demand_residual_ignored_for_top_family", False))
    }
    ivr_demand_residual_ignored_map = {
        str(int(r["output_quarter"])): True
        for _, r in ivr_quarter.iterrows()
        if pd.notna(r.get("output_quarter")) and bool(r.get("demand_residual_ignored_for_top_family", False))
    }

    warnings: list[str] = []
    if soic_month.empty:
        warnings.append("SOIC decomposition unavailable for this case/window.")
    if cowos_month.empty:
        warnings.append("COWOS decomposition unavailable for this case/window.")
    if ivr_month.empty:
        warnings.append("IVR decomposition unavailable for this case/window.")
    if not bool(yield_sim.get("yield_sim_enabled", False)):
        warnings.append("Yield simulation disabled; decomposition uses zero yield contribution baseline.")
    if soic_demand_residual_ignored_map or cowos_demand_residual_ignored_map or ivr_demand_residual_ignored_map:
        warnings.append(
            "Demand delta is 0; demand-driven quantities are excluded from top-contributor labeling."
        )

    formula_trace = [
        "ct_driven_qty(month) = new_actual_qty(month) - new_sim_no_ct_qty(month)",
        "yield_driven_qty(month) = new_sim_no_ct_qty(month) - new_sim_no_yield_qty(month)",
        "demand_driven_qty(month) = new_actual_qty(month) - old_qty(month) - ct_driven_qty(month) - yield_driven_qty(month)",
        "when demand delta is 0 and CT contribution is 0, demand residual is reassigned to yield",
        "quarter top contributor = argmax(abs(demand_driven_qty), abs(ct_driven_qty), abs(yield_driven_qty))",
        "quarter tie-break precedence: Demand > CycleTime > Yield",
        "quarter top contributor = None when all absolute contributors are zero (within epsilon)",
        "when demand delta is 0, demand-driven quantities are ignored for top-contributor labeling",
    ]

    compute_scope = str(ct_shift.get("simulation_window_mode", "unknown") or "unknown")
    scope_invariant = compute_scope == "full_history"

    return {
        "decomp_soic_month_table": _df_to_records(soic_month),
        "decomp_cowos_month_table": _df_to_records(cowos_month),
        "decomp_ivr_month_table": _df_to_records(ivr_month),
        "decomp_soic_quarter_table": _df_to_records(soic_quarter),
        "decomp_cowos_quarter_table": _df_to_records(cowos_quarter),
        "decomp_ivr_quarter_table": _df_to_records(ivr_quarter),
        "decomp_soic_top_contributor_by_quarter": soic_top_map,
        "decomp_cowos_top_contributor_by_quarter": cowos_top_map,
        "decomp_ivr_top_contributor_by_quarter": ivr_top_map,
        "decomp_soic_demand_residual_ignored_by_quarter": soic_demand_residual_ignored_map,
        "decomp_cowos_demand_residual_ignored_by_quarter": cowos_demand_residual_ignored_map,
        "decomp_ivr_demand_residual_ignored_by_quarter": ivr_demand_residual_ignored_map,
        "decomp_compute_scope": compute_scope,
        "decomp_scope_invariant_by_psf": bool(scope_invariant),
        "decomp_selected_case_quarter": int(selected_case_quarter) if selected_case_quarter is not None else None,
        "decomp_formula_trace": formula_trace,
        "decomp_warnings": warnings,
    }


def _build_conclusion(evidence: dict[str, Any]) -> str:
    family = str(evidence.get("final_driver_family"))
    primary = str(evidence.get("primary_driver_family"))
    stage = str(evidence.get("primary_driver_stage"))
    secondary = evidence.get("secondary_driver_family")
    shift_from = evidence.get("shift_from_quarter")
    shift_to = evidence.get("shift_to_quarter")
    case_quarter_basis = str(evidence.get("case_quarter_basis", "demand_quarter"))

    if family == "Demand":
        if bool(evidence.get("pure_demand_override_applied", False)):
            if case_quarter_basis == "soic_output_quarter":
                return (
                    "The quarter variance is pure demand-driven. CT fields are unchanged and weekly "
                    "yield fields are unchanged; small residual differences are treated as round-up artifacts. "
                    f"SOIC impact is reflected in output quarter "
                    f"{evidence.get('soic_top_impact_output_quarter')}."
                )
            if case_quarter_basis == "cowos_output_quarter":
                return (
                    "The quarter variance is pure demand-driven. CT fields are unchanged and weekly "
                    "yield fields are unchanged; small residual differences are treated as round-up artifacts. "
                    f"Interposer impact is reflected in output quarter "
                    f"{evidence.get('cowos_top_impact_output_quarter')}."
                )
            if case_quarter_basis == "ivr_output_quarter":
                return (
                    "The quarter variance is pure demand-driven. CT fields are unchanged and weekly "
                    "yield fields are unchanged; small residual differences are treated as round-up artifacts. "
                    f"IVR impact is reflected in output quarter "
                    f"{evidence.get('ivr_top_impact_output_quarter')}."
                )
            return (
                "The quarter variance is pure demand-driven. CT fields are unchanged and weekly "
                "yield fields are unchanged; small residual differences are treated as round-up artifacts. "
                f"SOIC impact is reflected in output quarter {evidence.get('soic_top_impact_output_quarter')} "
                f"and Interposer impact in output quarter {evidence.get('cowos_top_impact_output_quarter')}."
            )
        return (
            "The quarter variance is demand-driven: demand, SOIC wafer qty, and "
            "interposer qty moved in-line within tolerance, with no material CT/yield change."
        )
    if family == "Yield":
        weeks = evidence.get("changed_yield_weeks", [])
        return (
            f"The quarter variance is primarily yield-driven at {stage}. "
            f"Detected weekly yield change(s) at week(s): {weeks}."
        )
    if family == "CycleTime":
        return (
            f"The quarter variance is primarily CT-driven at {stage}, with quantity re-bucketing "
            f"from {shift_from} to {shift_to}."
        )
    if family == "None":
        if case_quarter_basis == "cowos_output_quarter":
            return (
                "No material interposer-stream contribution is detected for this selected COWOS output quarter. "
                "Driver family is set to None under contribution-scoped Cowos logic."
            )
        if case_quarter_basis == "soic_output_quarter":
            return (
                "No material SOIC-stream contribution is detected for this selected SOIC output quarter. "
                "Driver family is set to None under contribution-scoped logic."
            )
        if case_quarter_basis == "ivr_output_quarter":
            return (
                "No material IVR-stream contribution is detected for this selected IVR output quarter. "
                "Driver family is set to None under contribution-scoped logic."
            )
        return "No material stream contribution is detected for this case; driver family is None."
    return (
        f"The case is mixed: primary={primary}({stage})"
        f"{f', secondary={secondary}' if secondary else ''}. "
        "Driver ranking is based on contribution magnitude on output quantity stream "
        "(SOIC/COWOS/IVR according to case basis)."
    )


def _classify_family_from_contribution_for_basis(
    contribution: dict[str, Any],
    *,
    case_quarter_basis: str,
    epsilon: float = 1e-9,
) -> dict[str, Any] | None:
    """Optionally derive driver family directly from basis-scoped contributions.

    Enabled for basis-specific RCA tabs to keep final/primary/secondary
    family outputs consistent on the selected output stream.
    """

    basis = str(case_quarter_basis or "").strip().lower()
    key_map_by_basis = {
        "cowos_output_quarter": {
            "Demand": "demand_contribution_interposer_qty",
            "Yield": "yield_contribution_interposer_qty",
            "CycleTime": "ct_shift_interposer_qty",
        },
        "ivr_output_quarter": {
            "Demand": "demand_contribution_ivr_wafer",
            "Yield": "yield_contribution_ivr_wafer",
            "CycleTime": "ct_shift_ivr_qty",
        },
    }
    key_map = key_map_by_basis.get(basis)
    if key_map is None:
        return None

    def _mag(key: str) -> float:
        value = contribution.get(key, 0.0)
        try:
            num = float(value)
        except (TypeError, ValueError):
            return 0.0
        if pd.isna(num):
            return 0.0
        return abs(num)

    magnitudes = {
        "Demand": _mag(key_map["Demand"]),
        "Yield": _mag(key_map["Yield"]),
        "CycleTime": _mag(key_map["CycleTime"]),
    }
    active = [fam for fam in ("Demand", "Yield", "CycleTime") if magnitudes[fam] > float(epsilon)]
    if not active:
        return {"detected_families": [], "final_driver_family": "None"}
    if len(active) == 1:
        return {"detected_families": active, "final_driver_family": active[0]}
    return {"detected_families": active, "final_driver_family": "Mixed"}


def _build_case_discrepancy_evidence(
    *,
    psf: str,
    quarter_code: int,
    old_report_name: str,
    new_report_name: str,
    message: str,
    stage_names: list[str],
    simulation_window_mode: str = "unknown",
    contribution_source_mode_requested: str = "legacy_ratio_residual",
) -> dict[str, Any]:
    """Build deterministic fallback RCA evidence row for case-level data issues."""

    top_stage = stage_names[0] if stage_names else "unknown"
    requested_mode = str(contribution_source_mode_requested or "legacy_ratio_residual")
    fallback_used = requested_mode == "decomp_soic_quarter"
    evidence: dict[str, Any] = {
        "report_old": old_report_name,
        "report_new": new_report_name,
        "psf": psf,
        "quarter_code": int(quarter_code),
        "final_driver_family": "DataIssue",
        "primary_driver_family": "DataIssue",
        "primary_driver_stage": top_stage,
        "secondary_driver_family": None,
        "secondary_driver_stage": None,
        "confidence": "Low",
        "conclusion": message,
        "explanation": message,
        "ct_discrepancy_detected": True,
        "ct_discrepancy_stages": stage_names,
        "ct_discrepancy_message": message,
        "simulation_window_mode": simulation_window_mode,
        "simulation_window_basis": "unavailable_data_issue",
        "simulation_old_window_rows": 0,
        "simulation_new_window_rows": 0,
        "ct_rule_triggered": False,
        "yield_rule_triggered": False,
        "demand_rule_triggered": False,
        "demand_zero_gate_applied": False,
        "timing_shift_detected": False,
        "old_soic_egu": float("nan"),
        "new_soic_egu": float("nan"),
        "soic_egu_delta_pct": float("nan"),
        "soic_egu_delta_abs": float("nan"),
        "old_cowos_egu": float("nan"),
        "new_cowos_egu": float("nan"),
        "cowos_egu_delta_pct": float("nan"),
        "cowos_egu_delta_abs": float("nan"),
        "shift_direction": "none",
        "shift_start_week": None,
        "shift_from_quarter": None,
        "shift_to_quarter": None,
        "soic_shift_from_month": None,
        "soic_shift_to_month": None,
        "cowos_shift_from_month": None,
        "cowos_shift_to_month": None,
        "ct_changed": False,
        "ct_unchanged_all": False,
        "yield_unchanged_all": False,
        "pure_demand_override_applied": False,
        "changed_ct_fields": [],
        "changed_ct_stages": [],
        "changed_yield_fields": [],
        "changed_yield_weeks": [],
        "demand_contribution_soic_qty": 0.0,
        "demand_contribution_interposer_qty": 0.0,
        "demand_contribution_ivr_wafer": 0.0,
        "yield_contribution_soic_qty": 0.0,
        "yield_contribution_interposer_qty": 0.0,
        "yield_contribution_ivr_wafer": 0.0,
        "ct_shift_soic_qty": 0.0,
        "ct_shift_interposer_qty": 0.0,
        "ct_shift_ivr_qty": 0.0,
        "contribution_source_mode_requested": requested_mode,
        "contribution_source_mode_effective": "legacy_ratio_residual",
        "contribution_source_quarter": int(quarter_code),
        "contribution_source_fallback_used": bool(fallback_used),
        "contribution_source_fallback_reason": "data_issue_no_decomposition" if fallback_used else "",
        "ct_impacts_soic": False,
        "ct_impacts_interposer": False,
        "ct_impacts_ivr": False,
        "ct_shift_weeks_soic": 0.0,
        "ct_shift_weeks_interposer": 0.0,
        "ct_shift_weeks_ivr": 0.0,
        "case_quarter_basis": "unknown",
        "case_quarter_field": "unknown",
        "old_current_row_count": 0,
        "new_current_row_count": 0,
        "soic_top_impact_output_quarter": None,
        "cowos_top_impact_output_quarter": None,
        "ivr_top_impact_output_quarter": None,
        "ct_stage_snapshot_json": _serialize_json([]),
        "ct_sim_rows_sample_json": _serialize_json([]),
        "ct_soic_month_table_json": _serialize_json([]),
        "ct_cowos_month_table_json": _serialize_json([]),
        "ct_ivr_month_table_json": _serialize_json([]),
        "ct_soic_quarter_table_json": _serialize_json([]),
        "ct_cowos_quarter_table_json": _serialize_json([]),
        "ct_ivr_quarter_table_json": _serialize_json([]),
        "ct_formula_trace_json": _serialize_json([message]),
        "ct_stage_delta_weeks_json": _serialize_json({}),
        "yield_sim_rows_sample_json": _serialize_json([]),
        "yield_soic_month_table_json": _serialize_json([]),
        "yield_cowos_month_table_json": _serialize_json([]),
        "yield_ivr_month_table_json": _serialize_json([]),
        "yield_soic_quarter_table_json": _serialize_json([]),
        "yield_cowos_quarter_table_json": _serialize_json([]),
        "yield_ivr_quarter_table_json": _serialize_json([]),
        "yield_soic_month_table_ct_aligned_json": _serialize_json([]),
        "yield_cowos_month_table_ct_aligned_json": _serialize_json([]),
        "yield_ivr_month_table_ct_aligned_json": _serialize_json([]),
        "yield_soic_quarter_table_ct_aligned_json": _serialize_json([]),
        "yield_cowos_quarter_table_ct_aligned_json": _serialize_json([]),
        "yield_ivr_quarter_table_ct_aligned_json": _serialize_json([]),
        "yield_sim_formula_trace_json": _serialize_json([]),
        "yield_sim_warnings_json": _serialize_json([]),
        "decomp_soic_month_table_json": _serialize_json([]),
        "decomp_cowos_month_table_json": _serialize_json([]),
        "decomp_ivr_month_table_json": _serialize_json([]),
        "decomp_soic_quarter_table_json": _serialize_json([]),
        "decomp_cowos_quarter_table_json": _serialize_json([]),
        "decomp_ivr_quarter_table_json": _serialize_json([]),
        "decomp_formula_trace_json": _serialize_json([]),
        "decomp_warnings_json": _serialize_json([]),
        "decomp_soic_top_contributor_by_quarter": {},
        "decomp_cowos_top_contributor_by_quarter": {},
        "decomp_ivr_top_contributor_by_quarter": {},
        "decomp_soic_demand_residual_ignored_by_quarter": {},
        "decomp_cowos_demand_residual_ignored_by_quarter": {},
        "decomp_ivr_demand_residual_ignored_by_quarter": {},
        "decomp_compute_scope": "unknown",
        "decomp_scope_invariant_by_psf": False,
        "decomp_selected_case_quarter": None,
        "yield_sim_enabled": False,
        "yield_sim_reason": "data_issue",
        "yield_sim_window_basis": "unavailable_data_issue",
        "yield_sim_detection_scope": "unknown",
        "yield_sim_scope_invariant_by_psf": False,
        "yield_sim_old_window_rows": 0,
        "yield_sim_new_window_rows": 0,
        "yield_sim_changed_fields": [],
        "yield_sim_changed_stages": [],
        "old_soic_out_month_distribution": _serialize_distribution({}),
        "new_soic_out_month_distribution": _serialize_distribution({}),
        "old_cowos_out_month_distribution": _serialize_distribution({}),
        "new_cowos_out_month_distribution": _serialize_distribution({}),
        "old_ivr_out_month_distribution": _serialize_distribution({}),
        "new_ivr_out_month_distribution": _serialize_distribution({}),
        "soic_output_month_delta_map": _serialize_distribution({}),
        "cowos_output_month_delta_map": _serialize_distribution({}),
        "ivr_output_month_delta_map": _serialize_distribution({}),
        "soic_output_quarter_delta_map": _serialize_distribution({}),
        "cowos_output_quarter_delta_map": _serialize_distribution({}),
        "ivr_output_quarter_delta_map": _serialize_distribution({}),
        "demand_soic_output_month_impact_map": _serialize_distribution({}),
        "demand_cowos_output_month_impact_map": _serialize_distribution({}),
        "demand_ivr_output_month_impact_map": _serialize_distribution({}),
        "demand_soic_output_quarter_impact_map": _serialize_distribution({}),
        "demand_cowos_output_quarter_impact_map": _serialize_distribution({}),
        "demand_ivr_output_quarter_impact_map": _serialize_distribution({}),
        "events_json": _serialize_json([]),
    }
    return evidence


def run_rca_for_case(
    detail_df: pd.DataFrame,
    comparison_row: pd.Series,
    old_report_name: str,
    new_report_name: str,
    config: RCAConfig,
    case_quarter_basis: str = "demand_quarter",
) -> RCAResult:
    """Run deterministic rule-based RCA for one flagged case."""

    psf = str(comparison_row["psf"])
    quarter_code = int(comparison_row["quarter_code"])

    case_data = extract_case_detail(
        detail_df=detail_df,
        old_report_name=old_report_name,
        new_report_name=new_report_name,
        psf=psf,
        quarter_code=quarter_code,
        case_quarter_basis=case_quarter_basis,
    )

    signals = compute_all_signals(case_data["old_metrics"], case_data["new_metrics"], config=config)
    # EGU deltas in RCA tabs should be scoped to the selected case window
    # (PSF + selected output quarter basis), using quarter-average EGU.
    signals.update(_compute_case_scoped_egu_signals(case_data))

    ct_compare = compare_ct_fields(case_data["old_metrics"], case_data["new_metrics"], config)
    ct_shift = detect_ct_shift(case_data, ct_compare, config)
    ct_simulated_new_window = ct_shift.pop("_ct_simulated_new_window_df", None)

    # Keep case-quarter yield detection for RCA rule/classification stability.
    yield_info_case = compare_weekly_yields(case_data["old_current"], case_data["new_current"], config)

    # For full-history CT simulation mode, yield simulation must also use full-history
    # yield-change detection so decomposition is PSF-invariant across selected quarters.
    simulation_window_mode = str(ct_shift.get("simulation_window_mode", "unknown"))
    if simulation_window_mode == "full_history":
        yield_info_sim = compare_weekly_yields(case_data["old_all"], case_data["new_all"], config)
        yield_sim_detection_scope = "full_history_psf"
        yield_sim_scope_invariant_by_psf = True
    else:
        yield_info_sim = yield_info_case
        yield_sim_detection_scope = "current_case_quarter"
        yield_sim_scope_invariant_by_psf = False

    yield_sim = simulate_yield_no_change(
        case_data,
        yield_info_sim,
        case_quarter_basis=case_quarter_basis,
        ct_simulated_new_window=ct_simulated_new_window,
    )
    try:
        demand_delta_pct = float(signals.get("demand_delta_pct", float("nan")))
    except (TypeError, ValueError):
        demand_delta_pct = float("nan")

    decomposition = _build_decomposition_payload(
        ct_shift,
        yield_sim,
        selected_case_quarter=quarter_code,
        demand_delta_pct=demand_delta_pct,
        minor_demand_threshold=float(getattr(config, "minor_contribution_threshold_qty", 0.0)),
        demand_zero_epsilon_pct=float(getattr(config, "demand_zero_epsilon_pct", _DECOMP_FLOAT_EPS)),
    )

    demand_rule = detect_demand_driver(signals, ct_compare, yield_info_case, config)
    ct_rule = detect_ct_driver(ct_compare)
    yield_rule = detect_yield_driver(yield_info_case)
    classification = classify_driver_family(demand_rule, yield_rule, ct_rule)

    contribution_ct_context = dict(ct_shift)
    contribution_ct_context["_decomp_soic_quarter_table"] = decomposition.get("decomp_soic_quarter_table", [])
    contribution_ct_context["_decomp_cowos_quarter_table"] = decomposition.get("decomp_cowos_quarter_table", [])
    contribution_ct_context["_decomp_ivr_quarter_table"] = decomposition.get("decomp_ivr_quarter_table", [])
    contribution_ct_context["_case_quarter_code"] = quarter_code
    contribution_ct_context["_case_quarter_basis"] = case_data.get("case_quarter_basis", case_quarter_basis)
    contribution = quantify_total_contributions(signals, contribution_ct_context, config)
    demand_zero_gate_applied = bool(contribution.get("demand_zero_gate_applied", False))
    pure_demand_override_applied = bool(demand_rule.get("is_pure_demand", False))
    if pure_demand_override_applied:
        contribution = apply_pure_demand_override(signals, contribution)
        # Hard override for pure demand cases.
        classification = {"detected_families": ["Demand"], "final_driver_family": "Demand"}
        ct_shift["timing_shift_detected"] = False
        ct_shift["shift_direction"] = "none"
        ct_shift["shift_from_quarter"] = None
        ct_shift["shift_to_quarter"] = None

    if demand_zero_gate_applied:
        classification = _apply_zero_demand_gate_to_classification(classification)

    basis_scoped_classification = _classify_family_from_contribution_for_basis(
        contribution,
        case_quarter_basis=case_data.get("case_quarter_basis", case_quarter_basis),
    )
    if basis_scoped_classification is not None:
        classification = basis_scoped_classification
    if demand_zero_gate_applied:
        classification = _apply_zero_demand_gate_to_classification(classification)

    stage_hints = {
        "Demand": "demand",
        "Yield": yield_info_case.get("top_yield_stage") or "unknown",
        "CycleTime": ct_compare.get("top_ct_stage") or "unknown",
    }
    primary_secondary = assign_primary_secondary_by_contribution(
        classification=classification,
        contribution=contribution,
        stage_hints=stage_hints,
        config=config,
        case_quarter_basis=case_data.get("case_quarter_basis", case_quarter_basis),
        demand_delta_pct=demand_delta_pct,
    )

    events: list[dict[str, Any]] = []
    events.extend(ct_compare.get("events", []))
    events.extend(yield_info_case.get("events", []))

    evidence: dict[str, Any] = {
        "report_old": old_report_name,
        "report_new": new_report_name,
        "psf": psf,
        "quarter_code": quarter_code,
    }
    ct_shift_evidence = dict(ct_shift)
    # Keep contribution ownership for CT quantity contribution fields.
    ct_shift_evidence.pop("ct_shift_soic_qty", None)
    ct_shift_evidence.pop("ct_shift_interposer_qty", None)
    evidence.update(signals)
    evidence.update(contribution)
    evidence.update(ct_shift_evidence)
    evidence.update(yield_sim)
    evidence.update(decomposition)
    for key, default in [
        ("ct_stage_snapshot", []),
        ("ct_sim_rows_sample", []),
        ("ct_soic_month_table", []),
        ("ct_cowos_month_table", []),
        ("ct_ivr_month_table", []),
        ("ct_soic_quarter_table", []),
        ("ct_cowos_quarter_table", []),
        ("ct_ivr_quarter_table", []),
        ("ct_formula_trace", []),
        ("ct_stage_delta_weeks", {}),
        ("yield_sim_rows_sample", []),
        ("yield_soic_month_table", []),
        ("yield_cowos_month_table", []),
        ("yield_ivr_month_table", []),
        ("yield_soic_quarter_table", []),
        ("yield_cowos_quarter_table", []),
        ("yield_ivr_quarter_table", []),
        ("yield_soic_month_table_ct_aligned", []),
        ("yield_cowos_month_table_ct_aligned", []),
        ("yield_ivr_month_table_ct_aligned", []),
        ("yield_soic_quarter_table_ct_aligned", []),
        ("yield_cowos_quarter_table_ct_aligned", []),
        ("yield_ivr_quarter_table_ct_aligned", []),
        ("yield_sim_formula_trace", []),
        ("yield_sim_warnings", []),
        ("decomp_soic_month_table", []),
        ("decomp_cowos_month_table", []),
        ("decomp_ivr_month_table", []),
        ("decomp_soic_quarter_table", []),
        ("decomp_cowos_quarter_table", []),
        ("decomp_ivr_quarter_table", []),
        ("decomp_formula_trace", []),
        ("decomp_warnings", []),
    ]:
        evidence[f"{key}_json"] = _serialize_json(evidence.get(key, default))
        evidence.pop(key, None)

    evidence["ct_changed"] = bool(ct_compare.get("ct_changed", False))
    evidence["ct_unchanged_all"] = bool(demand_rule.get("no_ct_change", not evidence["ct_changed"]))
    evidence["yield_unchanged_all"] = bool(
        demand_rule.get("no_yield_change", not yield_info_case.get("yield_changed", False))
    )
    evidence["pure_demand_override_applied"] = pure_demand_override_applied
    evidence["demand_zero_gate_applied"] = bool(
        demand_zero_gate_applied
        or is_effective_zero_demand_change(
            signals,
            epsilon_pct=float(getattr(config, "demand_zero_epsilon_pct", 1e-9)),
        )
    )
    evidence["changed_ct_fields"] = ct_compare.get("changed_ct_fields", [])
    evidence["changed_ct_stages"] = ct_compare.get("changed_ct_stages", [])
    evidence["changed_yield_fields"] = yield_info_case.get("changed_yield_fields", [])
    evidence["changed_yield_weeks"] = yield_info_case.get("changed_yield_weeks", [])
    evidence["top_ct_stage"] = ct_compare.get("top_ct_stage")
    evidence["top_yield_stage"] = yield_info_case.get("top_yield_stage")
    evidence["yield_sim_detection_scope"] = yield_sim_detection_scope
    evidence["yield_sim_scope_invariant_by_psf"] = bool(yield_sim_scope_invariant_by_psf)

    evidence["demand_rule_triggered"] = bool(demand_rule.get("is_demand", False))
    evidence["yield_rule_triggered"] = bool(yield_rule.get("is_yield", False))
    evidence["ct_rule_triggered"] = bool(ct_rule.get("is_ct", False))
    evidence["demand_alignment_match"] = bool(demand_rule.get("demand_alignment_match", False))
    evidence["demand_alignment_gap_soic"] = demand_rule.get("demand_alignment_gap_soic")
    evidence["demand_alignment_gap_interposer"] = demand_rule.get("demand_alignment_gap_interposer")
    evidence["detected_families"] = classification.get("detected_families", [])
    evidence["case_quarter_basis"] = case_data.get("case_quarter_basis", case_quarter_basis)
    evidence["case_quarter_field"] = case_data.get("case_quarter_field", "quarter_code")
    evidence["old_current_row_count"] = int(case_data.get("old_current_row_count", len(case_data["old_current"])))
    evidence["new_current_row_count"] = int(case_data.get("new_current_row_count", len(case_data["new_current"])))

    evidence["old_soic_out_month_distribution"] = _serialize_distribution(
        case_data["old_soic_out_month_distribution"]
    )
    evidence["new_soic_out_month_distribution"] = _serialize_distribution(
        case_data["new_soic_out_month_distribution"]
    )
    evidence["old_cowos_out_month_distribution"] = _serialize_distribution(
        case_data["old_cowos_out_month_distribution"]
    )
    evidence["new_cowos_out_month_distribution"] = _serialize_distribution(
        case_data["new_cowos_out_month_distribution"]
    )
    evidence["old_ivr_out_month_distribution"] = _serialize_distribution(
        case_data["old_ivr_out_month_distribution"]
    )
    evidence["new_ivr_out_month_distribution"] = _serialize_distribution(
        case_data["new_ivr_out_month_distribution"]
    )

    soic_output_month_delta_map = _build_output_month_delta_map(
        case_data["old_current"], case_data["new_current"], "soic_out_month", "soic_wafer_qty"
    )
    cowos_output_month_delta_map = _build_output_month_delta_map(
        case_data["old_current"], case_data["new_current"], "cowos_out_month", "interposer_qty"
    )
    ivr_output_month_delta_map = _build_output_month_delta_map(
        case_data["old_current"], case_data["new_current"], "ivr_out_month", "ivr_wafer"
    )
    soic_output_quarter_delta_map = _rollup_output_month_to_quarter(soic_output_month_delta_map)
    cowos_output_quarter_delta_map = _rollup_output_month_to_quarter(cowos_output_month_delta_map)
    ivr_output_quarter_delta_map = _rollup_output_month_to_quarter(ivr_output_month_delta_map)

    evidence["soic_output_month_delta_map"] = _serialize_distribution(soic_output_month_delta_map)
    evidence["cowos_output_month_delta_map"] = _serialize_distribution(cowos_output_month_delta_map)
    evidence["ivr_output_month_delta_map"] = _serialize_distribution(ivr_output_month_delta_map)
    evidence["soic_output_quarter_delta_map"] = _serialize_distribution(soic_output_quarter_delta_map)
    evidence["cowos_output_quarter_delta_map"] = _serialize_distribution(cowos_output_quarter_delta_map)
    evidence["ivr_output_quarter_delta_map"] = _serialize_distribution(ivr_output_quarter_delta_map)

    if pure_demand_override_applied:
        # In pure-demand cases, output-month deltas directly represent demand impact landing.
        evidence["demand_soic_output_month_impact_map"] = _serialize_whole_number_map(soic_output_month_delta_map)
        evidence["demand_cowos_output_month_impact_map"] = _serialize_whole_number_map(cowos_output_month_delta_map)
        evidence["demand_ivr_output_month_impact_map"] = _serialize_whole_number_map(ivr_output_month_delta_map)
        evidence["demand_soic_output_quarter_impact_map"] = _serialize_whole_number_map(soic_output_quarter_delta_map)
        evidence["demand_cowos_output_quarter_impact_map"] = _serialize_whole_number_map(cowos_output_quarter_delta_map)
        evidence["demand_ivr_output_quarter_impact_map"] = _serialize_whole_number_map(ivr_output_quarter_delta_map)
    else:
        evidence["demand_soic_output_month_impact_map"] = _serialize_distribution({})
        evidence["demand_cowos_output_month_impact_map"] = _serialize_distribution({})
        evidence["demand_ivr_output_month_impact_map"] = _serialize_distribution({})
        evidence["demand_soic_output_quarter_impact_map"] = _serialize_distribution({})
        evidence["demand_cowos_output_quarter_impact_map"] = _serialize_distribution({})
        evidence["demand_ivr_output_quarter_impact_map"] = _serialize_distribution({})

    evidence["soic_top_impact_output_quarter"] = _top_impact_quarter(soic_output_quarter_delta_map)
    evidence["cowos_top_impact_output_quarter"] = _top_impact_quarter(cowos_output_quarter_delta_map)
    evidence["ivr_top_impact_output_quarter"] = _top_impact_quarter(ivr_output_quarter_delta_map)

    evidence["final_driver_family"] = classification["final_driver_family"]
    evidence["primary_driver_family"] = primary_secondary["primary_driver_family"]
    evidence["primary_driver_stage"] = primary_secondary["primary_driver_stage"]
    evidence["secondary_driver_family"] = primary_secondary["secondary_driver_family"]
    evidence["secondary_driver_stage"] = primary_secondary["secondary_driver_stage"]
    evidence["confidence"] = primary_secondary["confidence"]
    evidence["contribution_rank"] = primary_secondary["contribution_rank"]
    evidence.update(primary_secondary["family_contribution_magnitude"])

    evidence["conclusion"] = _build_conclusion(evidence)
    evidence["events_json"] = json.dumps(events, default=str)

    explanation = build_explanation(psf=psf, quarter_code=quarter_code, evidence=evidence)
    evidence["explanation"] = explanation

    case_key = RCACaseKey(psf=psf, quarter_code=quarter_code)
    return RCAResult(
        case_key=case_key,
        evidence=evidence,
        primary_driver_family=evidence["primary_driver_family"],
        primary_driver_stage=evidence["primary_driver_stage"],
        secondary_driver_family=evidence["secondary_driver_family"],
        secondary_driver_stage=evidence["secondary_driver_stage"],
        confidence=evidence["confidence"],
        explanation=explanation,
        scores=None,
        events=events,
        contribution=contribution,
    )


def run_rca_tables_for_all_flagged_cases(
    detail_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    old_report_name: str | None = None,
    new_report_name: str | None = None,
    config: RCAConfig | None = None,
    case_quarter_basis: str = "demand_quarter",
) -> dict[str, pd.DataFrame]:
    """Run RCA and return summary/event/contribution/evidence tables."""

    cfg = config or RCAConfig()
    validate_rca_inputs(detail_df, comparison_df)
    resolved_old, resolved_new = resolve_report_pair(detail_df, old_report_name, new_report_name)

    cases = get_flagged_cases(comparison_df, cfg)
    summary_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    contribution_rows: list[dict[str, Any]] = []
    evidence_rows: list[dict[str, Any]] = []

    for _, case_row in cases.iterrows():
        psf = str(case_row.get("psf"))
        quarter_code = int(case_row.get("quarter_code"))
        case_events: list[dict[str, Any]] = []

        try:
            result = run_rca_for_case(
                detail_df=detail_df,
                comparison_row=case_row,
                old_report_name=resolved_old,
                new_report_name=resolved_new,
                config=cfg,
                case_quarter_basis=case_quarter_basis,
            )
            evidence = result.evidence
            case_events = result.events or []
        except CTValueDiscrepancyError as exc:
            evidence = _build_case_discrepancy_evidence(
                psf=psf,
                quarter_code=quarter_code,
                old_report_name=resolved_old,
                new_report_name=resolved_new,
                message=exc.user_message,
                stage_names=list(exc.stages),
                simulation_window_mode=str(getattr(cfg, "ct_simulation_window_mode", "adjacent")),
                contribution_source_mode_requested=str(
                    getattr(cfg, "contribution_source_mode", "legacy_ratio_residual")
                ),
            )

        evidence_rows.append(evidence)
        summary_rows.append(
            {
                "report_old": evidence.get("report_old"),
                "report_new": evidence.get("report_new"),
                "psf": evidence.get("psf"),
                "quarter_code": evidence.get("quarter_code"),
                "final_driver_family": evidence.get("final_driver_family"),
                "primary_driver_family": evidence.get("primary_driver_family"),
                "primary_driver_stage": evidence.get("primary_driver_stage"),
                "secondary_driver_family": evidence.get("secondary_driver_family"),
                "secondary_driver_stage": evidence.get("secondary_driver_stage"),
                "conclusion": evidence.get("conclusion"),
            }
        )
        contribution_rows.append(
            {
                "psf": evidence.get("psf"),
                "quarter_code": evidence.get("quarter_code"),
                "demand_contribution_soic_qty": evidence.get("demand_contribution_soic_qty"),
                "demand_contribution_interposer_qty": evidence.get("demand_contribution_interposer_qty"),
                "demand_contribution_ivr_wafer": evidence.get("demand_contribution_ivr_wafer"),
                "yield_contribution_soic_qty": evidence.get("yield_contribution_soic_qty"),
                "yield_contribution_interposer_qty": evidence.get("yield_contribution_interposer_qty"),
                "yield_contribution_ivr_wafer": evidence.get("yield_contribution_ivr_wafer"),
                "ct_shift_soic_qty": evidence.get("ct_shift_soic_qty"),
                "ct_shift_interposer_qty": evidence.get("ct_shift_interposer_qty"),
                "ct_shift_ivr_qty": evidence.get("ct_shift_ivr_qty"),
                "contribution_source_mode_requested": evidence.get("contribution_source_mode_requested"),
                "contribution_source_mode_effective": evidence.get("contribution_source_mode_effective"),
                "contribution_source_quarter": evidence.get("contribution_source_quarter"),
                "contribution_source_fallback_used": evidence.get("contribution_source_fallback_used"),
                "contribution_source_fallback_reason": evidence.get("contribution_source_fallback_reason"),
                "shift_start_week": evidence.get("shift_start_week"),
                "soic_shift_from_month": evidence.get("soic_shift_from_month"),
                "soic_shift_to_month": evidence.get("soic_shift_to_month"),
                "cowos_shift_from_month": evidence.get("cowos_shift_from_month"),
                "cowos_shift_to_month": evidence.get("cowos_shift_to_month"),
                "shift_from_quarter": evidence.get("shift_from_quarter"),
                "shift_to_quarter": evidence.get("shift_to_quarter"),
                "shift_direction": evidence.get("shift_direction"),
                "demand_soic_output_month_impact_map": evidence.get("demand_soic_output_month_impact_map"),
                "demand_cowos_output_month_impact_map": evidence.get("demand_cowos_output_month_impact_map"),
                "demand_ivr_output_month_impact_map": evidence.get("demand_ivr_output_month_impact_map"),
                "demand_soic_output_quarter_impact_map": evidence.get("demand_soic_output_quarter_impact_map"),
                "demand_cowos_output_quarter_impact_map": evidence.get("demand_cowos_output_quarter_impact_map"),
                "demand_ivr_output_quarter_impact_map": evidence.get("demand_ivr_output_quarter_impact_map"),
                "soic_top_impact_output_quarter": evidence.get("soic_top_impact_output_quarter"),
                "cowos_top_impact_output_quarter": evidence.get("cowos_top_impact_output_quarter"),
                "ivr_top_impact_output_quarter": evidence.get("ivr_top_impact_output_quarter"),
            }
        )
        for event in case_events:
            event_rows.append(
                {
                    "psf": evidence.get("psf"),
                    "quarter_code": evidence.get("quarter_code"),
                    **event,
                }
            )

    return {
        "summary": pd.DataFrame(summary_rows),
        "events": pd.DataFrame(event_rows),
        "contribution": pd.DataFrame(contribution_rows),
        "evidence": pd.DataFrame(evidence_rows),
    }


def run_rca_for_all_flagged_cases(
    detail_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    old_report_name: str | None = None,
    new_report_name: str | None = None,
    config: RCAConfig | None = None,
    case_quarter_basis: str = "demand_quarter",
) -> pd.DataFrame:
    """Run RCA and return the evidence table (compatibility entrypoint)."""

    tables = run_rca_tables_for_all_flagged_cases(
        detail_df=detail_df,
        comparison_df=comparison_df,
        old_report_name=old_report_name,
        new_report_name=new_report_name,
        config=config,
        case_quarter_basis=case_quarter_basis,
    )
    out = tables["evidence"]
    if out.empty:
        return out

    preferred_cols = [
        "report_old",
        "report_new",
        "psf",
        "quarter_code",
        "old_demand",
        "new_demand",
        "demand_delta_pct",
        "old_soic_wafer_qty",
        "new_soic_wafer_qty",
        "soic_qty_delta_pct",
        "old_interposer_qty",
        "new_interposer_qty",
        "interposer_qty_delta_pct",
        "old_ivr_wafer",
        "new_ivr_wafer",
        "ivr_wafer_delta_pct",
        "old_soic_egu",
        "new_soic_egu",
        "soic_egu_delta_pct",
        "soic_egu_delta_abs",
        "old_cowos_egu",
        "new_cowos_egu",
        "cowos_egu_delta_pct",
        "cowos_egu_delta_abs",
        "changed_ct_fields",
        "ct_changed_stages",
        "ct_discrepancy_detected",
        "ct_discrepancy_stages",
        "ct_discrepancy_message",
        "ct_stage_delta_weeks_json",
        "ct_impacts_soic",
        "ct_impacts_interposer",
        "ct_impacts_ivr",
        "ct_shift_weeks_soic",
        "ct_shift_weeks_interposer",
        "ct_shift_weeks_ivr",
        "changed_yield_fields",
        "changed_yield_weeks",
        "timing_shift_detected",
        "shift_direction",
        "soic_shift_from_month",
        "soic_shift_to_month",
        "cowos_shift_from_month",
        "cowos_shift_to_month",
        "ivr_shift_from_month",
        "ivr_shift_to_month",
        "demand_soic_output_month_impact_map",
        "demand_cowos_output_month_impact_map",
        "demand_ivr_output_month_impact_map",
        "demand_soic_output_quarter_impact_map",
        "demand_cowos_output_quarter_impact_map",
        "demand_ivr_output_quarter_impact_map",
        "soic_top_impact_output_quarter",
        "cowos_top_impact_output_quarter",
        "ivr_top_impact_output_quarter",
        "ct_stage_snapshot_json",
        "ct_sim_rows_sample_json",
        "ct_soic_month_table_json",
        "ct_cowos_month_table_json",
        "ct_ivr_month_table_json",
        "ct_soic_quarter_table_json",
        "ct_cowos_quarter_table_json",
        "ct_ivr_quarter_table_json",
        "ct_formula_trace_json",
        "yield_sim_enabled",
        "yield_sim_reason",
        "yield_sim_window_basis",
        "yield_sim_detection_scope",
        "yield_sim_scope_invariant_by_psf",
        "yield_sim_old_window_rows",
        "yield_sim_new_window_rows",
        "yield_sim_changed_fields",
        "yield_sim_changed_stages",
        "yield_sim_rows_sample_json",
        "yield_soic_month_table_json",
        "yield_cowos_month_table_json",
        "yield_ivr_month_table_json",
        "yield_soic_quarter_table_json",
        "yield_cowos_quarter_table_json",
        "yield_ivr_quarter_table_json",
        "yield_soic_month_table_ct_aligned_json",
        "yield_cowos_month_table_ct_aligned_json",
        "yield_ivr_month_table_ct_aligned_json",
        "yield_soic_quarter_table_ct_aligned_json",
        "yield_cowos_quarter_table_ct_aligned_json",
        "yield_ivr_quarter_table_ct_aligned_json",
        "yield_sim_formula_trace_json",
        "yield_sim_warnings_json",
        "decomp_soic_month_table_json",
        "decomp_cowos_month_table_json",
        "decomp_ivr_month_table_json",
        "decomp_soic_quarter_table_json",
        "decomp_cowos_quarter_table_json",
        "decomp_ivr_quarter_table_json",
        "decomp_soic_top_contributor_by_quarter",
        "decomp_cowos_top_contributor_by_quarter",
        "decomp_ivr_top_contributor_by_quarter",
        "decomp_soic_demand_residual_ignored_by_quarter",
        "decomp_cowos_demand_residual_ignored_by_quarter",
        "decomp_ivr_demand_residual_ignored_by_quarter",
        "decomp_compute_scope",
        "decomp_scope_invariant_by_psf",
        "decomp_selected_case_quarter",
        "decomp_formula_trace_json",
        "decomp_warnings_json",
        "shift_start_week",
        "shift_from_quarter",
        "shift_to_quarter",
        "ct_unchanged_all",
        "yield_unchanged_all",
        "pure_demand_override_applied",
        "demand_contribution_soic_qty",
        "demand_contribution_interposer_qty",
        "demand_contribution_ivr_wafer",
        "yield_contribution_soic_qty",
        "yield_contribution_interposer_qty",
        "yield_contribution_ivr_wafer",
        "ct_shift_soic_qty",
        "ct_shift_interposer_qty",
        "ct_shift_ivr_qty",
        "contribution_source_mode_requested",
        "contribution_source_mode_effective",
        "contribution_source_quarter",
        "contribution_source_fallback_used",
        "contribution_source_fallback_reason",
        "final_driver_family",
        "primary_driver_family",
        "primary_driver_stage",
        "secondary_driver_family",
        "secondary_driver_stage",
        "confidence",
        "conclusion",
        "explanation",
    ]
    existing_first = [c for c in preferred_cols if c in out.columns]
    remaining = [c for c in out.columns if c not in existing_first]
    return out.loc[:, existing_first + remaining]
