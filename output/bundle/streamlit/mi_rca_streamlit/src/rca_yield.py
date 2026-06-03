"""Yield change detection and localization at product-week granularity."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from .rca_config import RCAConfig
from .rca_signals import is_nan, safe_abs_delta, safe_pct_delta


YIELD_STAGE_FIELD_MAP: dict[str, str] = {
    "Board": "yield_board",
    "TMP": "yield_tmp",
    "AST": "yield_ast",
    "OS": "yield_os",
    "COW": "yield_cow",
    "Interposer": "yield_interposer_bump",
    "SOIC": "yield_soic_aggregated",
    "Substrate": "substrate_yield",
    "IVR": "yield_ivr",
}

_YIELD_WEEKLY_SIGNAL_FIELDS: tuple[tuple[str, str], ...] = (
    ("Board", "yield_board"),
    ("TMP", "yield_tmp"),
    ("AST", "yield_ast"),
    ("OS", "yield_os"),
    ("COW", "yield_cow"),
    ("Interposer", "yield_interposer_bump"),
    ("Interposer", "interposer_ndpw"),
    ("SOIC", "yield_soic_aggregated"),
    ("SOIC", "slice_per_wafer"),
    ("SOIC", "soic_ndpw"),
    ("Substrate", "substrate_yield"),
    ("IVR", "yield_ivr"),
    ("IVR", "ivr_dpw"),
)

TMP_SUBFIELD_MAP: dict[str, str] = {
    "UBI": "yield_ubi",
    "FT": "yield_ft",
    "SLT": "yield_slt",
    "Fuse/Pack": "yield_fuse_pack",
}

_YIELD_BASELINE_FIELDS: tuple[str, ...] = (
    "yield_board",
    "yield_tmp",
    "yield_ast",
    "yield_os",
    "yield_cow",
    "yield_soic_aggregated",
    "slice_per_wafer",
    "yield_interposer_bump",
    "interposer_ndpw",
    "substrate_yield",
    "yield_ivr",
    "soic_ndpw",
    "ivr_dpw",
)

_YIELD_STAGE_BY_FIELD: dict[str, str] = {
    "yield_board": "board",
    "yield_tmp": "tmp",
    "yield_ubi": "tmp",
    "yield_ft": "tmp",
    "yield_slt": "tmp",
    "yield_fuse_pack": "tmp",
    "yield_ast": "ast",
    "yield_os": "os",
    "yield_cow": "cow",
    "yield_soic_aggregated": "soic",
    "slice_per_wafer": "soic",
    "soic_ndpw": "soic",
    "yield_interposer_bump": "interposer",
    "interposer_ndpw": "interposer",
    "substrate_yield": "ivr",
    "yield_ivr": "ivr",
    "ivr_dpw": "ivr",
}

_STAGE_LABEL: dict[str, str] = {
    "board": "Board",
    "tmp": "TMP",
    "ast": "AST",
    "os": "OS",
    "cow": "COW",
    "soic": "SOIC",
    "interposer": "Interposer",
    "ivr": "IVR",
}

_OUTPUT_MONTH_COL_BY_BASIS: dict[str, str] = {
    "soic_output_quarter": "soic_out_month",
    "cowos_output_quarter": "cowos_out_month",
    "ivr_output_quarter": "ivr_out_month",
}

_QTY_EPS = 1e-12


def _weekly_agg(df: pd.DataFrame, fields: list[str]) -> pd.DataFrame:
    """Build week-level mean table for the given fields."""

    if df.empty or "week_code" not in df.columns:
        return pd.DataFrame(columns=fields, dtype="float64")

    present = [f for f in fields if f in df.columns]
    if not present:
        return pd.DataFrame(columns=fields, dtype="float64")

    work = df.loc[:, ["week_code"] + present].copy()
    work["week_code"] = pd.to_numeric(work["week_code"], errors="coerce")
    for field in present:
        work[field] = pd.to_numeric(work[field], errors="coerce")
    work = work.dropna(subset=["week_code"])
    if work.empty:
        return pd.DataFrame(columns=fields, dtype="float64")

    grouped = work.groupby("week_code", dropna=False)[present].mean()
    grouped.index = pd.to_numeric(grouped.index, errors="coerce")
    grouped = grouped[grouped.index.notna()].sort_index()

    for field in fields:
        if field not in grouped.columns:
            grouped[field] = float("nan")

    return grouped.loc[:, fields]


def _period_delta_map(
    old_df: pd.DataFrame,
    new_df: pd.DataFrame,
    period_col: str,
    qty_col: str,
) -> dict[int, float]:
    """Return period-level new-old quantity deltas."""

    if period_col not in old_df.columns or period_col not in new_df.columns:
        return {}
    if qty_col not in old_df.columns or qty_col not in new_df.columns:
        return {}

    old_work = old_df.loc[:, [period_col, qty_col]].copy()
    new_work = new_df.loc[:, [period_col, qty_col]].copy()
    old_work[period_col] = pd.to_numeric(old_work[period_col], errors="coerce")
    new_work[period_col] = pd.to_numeric(new_work[period_col], errors="coerce")
    old_work[qty_col] = pd.to_numeric(old_work[qty_col], errors="coerce")
    new_work[qty_col] = pd.to_numeric(new_work[qty_col], errors="coerce")

    old_work = old_work.dropna(subset=[period_col, qty_col])
    new_work = new_work.dropna(subset=[period_col, qty_col])

    old_grp = old_work.groupby(period_col, dropna=False)[qty_col].sum(min_count=1).rename("old")
    new_grp = new_work.groupby(period_col, dropna=False)[qty_col].sum(min_count=1).rename("new")

    merged = pd.concat([old_grp, new_grp], axis=1).fillna(0.0)
    delta = merged["new"] - merged["old"]

    out: dict[int, float] = {}
    for k, v in delta.sort_index().items():
        key = pd.to_numeric(pd.Series([k]), errors="coerce").iloc[0]
        if pd.isna(key):
            continue
        out[int(key)] = float(v)
    return out


def compare_weekly_yields(
    old_current_df: pd.DataFrame,
    new_current_df: pd.DataFrame,
    config: RCAConfig,
) -> dict[str, Any]:
    """Compare weekly yield fields and produce yield change events."""

    stage_fields = list(dict.fromkeys(field for _, field in _YIELD_WEEKLY_SIGNAL_FIELDS))
    old_weekly = _weekly_agg(old_current_df, stage_fields).add_suffix("_old")
    new_weekly = _weekly_agg(new_current_df, stage_fields).add_suffix("_new")
    merged = old_weekly.join(new_weekly, how="outer").sort_index()

    tmp_subfields = list(TMP_SUBFIELD_MAP.values())
    old_tmp = _weekly_agg(old_current_df, tmp_subfields).add_suffix("_old")
    new_tmp = _weekly_agg(new_current_df, tmp_subfields).add_suffix("_new")
    merged_tmp = old_tmp.join(new_tmp, how="outer").sort_index()

    threshold = float(config.yield_change_threshold_pct)
    events: list[dict[str, Any]] = []
    changed_fields: set[str] = set()
    changed_weeks: set[int] = set()
    stage_magnitude: dict[str, float] = {
        stage: 0.0 for stage in dict.fromkeys(stage for stage, _ in _YIELD_WEEKLY_SIGNAL_FIELDS)
    }

    for week_code, row in merged.iterrows():
        week_int = int(week_code)
        tmp_changed_this_week = False

        for stage, field in _YIELD_WEEKLY_SIGNAL_FIELDS:
            old_value = row.get(f"{field}_old", float("nan"))
            new_value = row.get(f"{field}_new", float("nan"))
            delta_value = safe_abs_delta(old_value, new_value)
            delta_pct = safe_pct_delta(old_value, new_value)

            if is_nan(delta_pct) or abs(float(delta_pct)) < threshold:
                continue

            stage_magnitude[stage] += abs(float(delta_pct))
            changed_fields.add(field)
            changed_weeks.add(week_int)
            events.append(
                {
                    "driver_type": "yield",
                    "stage": stage,
                    "sub_stage": None,
                    "field_name": field,
                    "week_code": week_int,
                    "old_value": old_value,
                    "new_value": new_value,
                    "delta_value": delta_value,
                    "notes": f"{stage} yield factor ({field}) changed materially at week level.",
                }
            )
            if field == "yield_tmp":
                tmp_changed_this_week = True

        if not tmp_changed_this_week or week_code not in merged_tmp.index:
            continue

        tmp_row = merged_tmp.loc[week_code]
        for sub_stage, sub_field in TMP_SUBFIELD_MAP.items():
            old_sub = tmp_row.get(f"{sub_field}_old", float("nan"))
            new_sub = tmp_row.get(f"{sub_field}_new", float("nan"))
            delta_sub = safe_abs_delta(old_sub, new_sub)
            delta_sub_pct = safe_pct_delta(old_sub, new_sub)
            if is_nan(delta_sub_pct) or abs(float(delta_sub_pct)) < threshold:
                continue

            changed_fields.add(sub_field)
            changed_weeks.add(week_int)
            events.append(
                {
                    "driver_type": "yield",
                    "stage": "TMP",
                    "sub_stage": sub_stage,
                    "field_name": sub_field,
                    "week_code": week_int,
                    "old_value": old_sub,
                    "new_value": new_sub,
                    "delta_value": delta_sub,
                    "notes": "TMP decomposition change detected (UBI/FT/SLT/Fuse-Pack).",
                }
            )

    top_stage = None
    if stage_magnitude and any(v > 0 for v in stage_magnitude.values()):
        top_stage = max(stage_magnitude, key=lambda k: stage_magnitude[k])

    return {
        "yield_changed": len(events) > 0,
        "events": events,
        "changed_yield_fields": sorted(changed_fields),
        "changed_yield_weeks": sorted(changed_weeks),
        "top_yield_stage": top_stage,
        "stage_change_magnitude": stage_magnitude,
        "soic_month_delta_map": _period_delta_map(
            old_current_df, new_current_df, "soic_out_month", "soic_wafer_qty"
        ),
        "cowos_month_delta_map": _period_delta_map(
            old_current_df, new_current_df, "cowos_out_month", "interposer_qty"
        ),
        "ivr_month_delta_map": _period_delta_map(
            old_current_df, new_current_df, "ivr_out_month", "ivr_wafer"
        ),
    }


def _to_float(value: Any) -> float:
    num = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return float(num) if pd.notna(num) else float("nan")


def _is_valid_positive(value: float) -> bool:
    return (not is_nan(value)) and float(value) > 0.0


def _ceil_qty(value: float) -> float:
    if is_nan(value):
        return float("nan")
    v = float(value)
    if v < 0:
        return float("nan")
    return float(math.ceil(v - _QTY_EPS))


def _agg_qty_by_period(df: pd.DataFrame, period_col: str, qty_col: str) -> pd.Series:
    """Aggregate quantity by period with robust numeric coercion."""

    if period_col not in df.columns or qty_col not in df.columns:
        return pd.Series(dtype="float64")

    work = df.loc[:, [period_col, qty_col]].copy()
    work[period_col] = pd.to_numeric(work[period_col], errors="coerce")
    work[qty_col] = pd.to_numeric(work[qty_col], errors="coerce")
    work = work.dropna(subset=[period_col, qty_col])
    if work.empty:
        return pd.Series(dtype="float64")

    grouped = work.groupby(period_col, dropna=False)[qty_col].sum(min_count=1)
    grouped.index = pd.to_numeric(grouped.index, errors="coerce")
    grouped = grouped[grouped.index.notna()].sort_index()
    return grouped.astype("float64")


def _month_to_quarter(month_code: int | None) -> int | None:
    if month_code is None:
        return None
    m = int(month_code)
    year = m // 100
    month = m % 100
    if month < 1 or month > 12:
        return None
    quarter = (month - 1) // 3 + 1
    return int(year * 100 + quarter)


def _build_month_table(
    old_qty: pd.Series,
    new_actual_qty: pd.Series,
    new_sim_qty: pd.Series,
) -> pd.DataFrame:
    """Build month-level yield simulation table."""

    merged = pd.concat(
        [
            old_qty.rename("old_qty"),
            new_actual_qty.rename("new_actual_qty"),
            new_sim_qty.rename("new_sim_no_yield_qty"),
        ],
        axis=1,
    ).fillna(0.0)
    if merged.empty:
        return pd.DataFrame(
            columns=[
                "output_month",
                "old_qty",
                "new_actual_qty",
                "new_sim_no_yield_qty",
                "yield_driven_qty",
                "non_yield_qty",
            ]
        )

    merged.index = pd.to_numeric(merged.index, errors="coerce")
    merged = merged[merged.index.notna()].sort_index()
    merged["output_month"] = merged.index.astype(int)
    merged["yield_driven_qty"] = merged["new_actual_qty"] - merged["new_sim_no_yield_qty"]
    merged["non_yield_qty"] = merged["new_sim_no_yield_qty"] - merged["old_qty"]
    return merged.loc[
        :,
        [
            "output_month",
            "old_qty",
            "new_actual_qty",
            "new_sim_no_yield_qty",
            "yield_driven_qty",
            "non_yield_qty",
        ],
    ].reset_index(drop=True)


def _build_quarter_table(month_table: pd.DataFrame) -> pd.DataFrame:
    """Roll up month simulation table into quarter table."""

    if month_table.empty or "output_month" not in month_table.columns:
        return pd.DataFrame(
            columns=[
                "output_quarter",
                "old_qty",
                "new_actual_qty",
                "new_sim_no_yield_qty",
                "yield_driven_qty",
                "non_yield_qty",
            ]
        )

    work = month_table.copy()
    work["output_quarter"] = work["output_month"].apply(lambda x: _month_to_quarter(int(x)) if pd.notna(x) else None)
    work = work.dropna(subset=["output_quarter"])
    if work.empty:
        return pd.DataFrame(
            columns=[
                "output_quarter",
                "old_qty",
                "new_actual_qty",
                "new_sim_no_yield_qty",
                "yield_driven_qty",
                "non_yield_qty",
            ]
        )

    grouped = (
        work.groupby("output_quarter", dropna=False)[
            ["old_qty", "new_actual_qty", "new_sim_no_yield_qty", "yield_driven_qty", "non_yield_qty"]
        ]
        .sum(min_count=1)
        .reset_index()
    )
    grouped["output_quarter"] = pd.to_numeric(grouped["output_quarter"], errors="coerce").astype("Int64")
    return grouped.sort_values("output_quarter", kind="stable").reset_index(drop=True)


def _build_sim_only_month_table(sim_qty: pd.Series) -> pd.DataFrame:
    """Build month table with simulated no-yield quantity only."""

    if sim_qty.empty:
        return pd.DataFrame(columns=["output_month", "new_sim_no_yield_qty"])

    work = pd.DataFrame({"new_sim_no_yield_qty": sim_qty}).copy()
    work.index = pd.to_numeric(work.index, errors="coerce")
    work = work[work.index.notna()].sort_index()
    if work.empty:
        return pd.DataFrame(columns=["output_month", "new_sim_no_yield_qty"])

    work["output_month"] = work.index.astype(int)
    return work.loc[:, ["output_month", "new_sim_no_yield_qty"]].reset_index(drop=True)


def _build_sim_only_quarter_table(month_table: pd.DataFrame) -> pd.DataFrame:
    """Roll up simulated no-yield month table into quarter table."""

    if month_table.empty or "output_month" not in month_table.columns:
        return pd.DataFrame(columns=["output_quarter", "new_sim_no_yield_qty"])

    work = month_table.copy()
    work["output_quarter"] = work["output_month"].apply(lambda x: _month_to_quarter(int(x)) if pd.notna(x) else None)
    work = work.dropna(subset=["output_quarter"])
    if work.empty:
        return pd.DataFrame(columns=["output_quarter", "new_sim_no_yield_qty"])

    grouped = (
        work.groupby("output_quarter", dropna=False)[["new_sim_no_yield_qty"]]
        .sum(min_count=1)
        .reset_index()
    )
    grouped["output_quarter"] = pd.to_numeric(grouped["output_quarter"], errors="coerce").astype("Int64")
    return grouped.sort_values("output_quarter", kind="stable").reset_index(drop=True)


def _df_to_records(df: pd.DataFrame, limit: int | None = None) -> list[dict[str, Any]]:
    if df.empty:
        return []
    work = df.copy()
    if limit is not None:
        work = work.head(int(limit))
    for col in work.columns:
        if pd.api.types.is_datetime64_any_dtype(work[col]):
            work[col] = work[col].dt.strftime("%Y-%m-%d")
    work = work.where(pd.notna(work), None)
    return work.to_dict(orient="records")


def _changed_stage_set(changed_fields: list[str]) -> tuple[set[str], list[str]]:
    stages: set[str] = set()
    unknown: list[str] = []
    for field in changed_fields:
        stage = _YIELD_STAGE_BY_FIELD.get(str(field))
        if stage is None:
            unknown.append(str(field))
            continue
        stages.add(stage)
    return stages, sorted(set(unknown))


def _simulate_row_no_yield_change(
    row: pd.Series,
    *,
    changed_stages: set[str],
    baseline_month_col: str,
) -> tuple[dict[str, float], list[str], list[str]]:
    """Simulate one new row under no-yield-change assumption."""

    warnings: list[str] = []
    applied_stages: list[str] = []

    actual_asic = _to_float(row.get("asic_required_qty"))
    actual_tmp = _to_float(row.get("tmp_required_qty"))
    actual_cowos = _to_float(row.get("cowos_required_qty"))
    actual_soic_req = _to_float(row.get("soic_required_qty"))
    actual_soic_wafer = _to_float(row.get("soic_wafer_qty"))
    actual_interposer = _to_float(row.get("interposer_qty"))
    actual_ivr_qty = _to_float(row.get("ivr_qty"))
    actual_ivr_wafer = _to_float(row.get("ivr_wafer"))

    sim_asic = actual_asic
    sim_tmp = actual_tmp
    sim_cowos = actual_cowos
    sim_soic_req = actual_soic_req
    sim_soic_wafer = actual_soic_wafer
    sim_interposer = actual_interposer
    sim_ivr_qty = actual_ivr_qty
    sim_ivr_wafer = actual_ivr_wafer

    baseline_month = _to_float(row.get(baseline_month_col))

    def _pick_stage_value(field: str) -> float:
        stage_key = _YIELD_STAGE_BY_FIELD.get(field, "")
        if stage_key in changed_stages:
            value = _to_float(row.get(f"baseline_{field}"))
            if not _is_valid_positive(value):
                warnings.append(
                    f"missing old monthly baseline for {field} at month {int(baseline_month) if not is_nan(baseline_month) else 'NA'}"
                )
            return value
        return _to_float(row.get(field))

    cascade = False
    if "board" in changed_stages:
        y_board = _pick_stage_value("yield_board")
        demand = _to_float(row.get("product_demand"))
        if _is_valid_positive(y_board) and (not is_nan(demand)) and demand >= 0:
            next_asic = _ceil_qty(demand / y_board)
            if not is_nan(next_asic):
                sim_asic = next_asic
                cascade = True
                applied_stages.append("Board")
        else:
            cascade = False

    if cascade or ("tmp" in changed_stages):
        y_tmp = _pick_stage_value("yield_tmp")
        if _is_valid_positive(y_tmp) and (not is_nan(sim_asic)):
            next_tmp = _ceil_qty(sim_asic / y_tmp)
            if not is_nan(next_tmp):
                sim_tmp = next_tmp
                cascade = True
                applied_stages.append("TMP")
            else:
                cascade = False
        else:
            cascade = False

    has_cowos_stage_change = bool({"cow", "os", "ast"} & changed_stages)
    if cascade or has_cowos_stage_change:
        y_cow = _pick_stage_value("yield_cow")
        y_os = _pick_stage_value("yield_os")
        y_ast = _pick_stage_value("yield_ast")
        denom = y_cow * y_os * y_ast
        if _is_valid_positive(denom) and (not is_nan(sim_tmp)):
            next_cowos = _ceil_qty(sim_tmp / denom)
            if not is_nan(next_cowos):
                sim_cowos = next_cowos
                cascade = True
                if "cow" in changed_stages:
                    applied_stages.append("COW")
                if "os" in changed_stages:
                    applied_stages.append("OS")
                if "ast" in changed_stages:
                    applied_stages.append("AST")
            else:
                cascade = False
        else:
            warnings.append("invalid COW/OS/AST denominator during simulation")
            cascade = False

    if cascade or ("soic" in changed_stages):
        y_soic = _pick_stage_value("yield_soic_aggregated")
        if _is_valid_positive(y_soic) and (not is_nan(sim_cowos)):
            next_soic_req = _ceil_qty(sim_cowos / y_soic)
            if not is_nan(next_soic_req):
                sim_soic_req = next_soic_req
                slice_per_wafer = _pick_stage_value("slice_per_wafer")
                soic_ndpw = _pick_stage_value("soic_ndpw")
                if _is_valid_positive(slice_per_wafer) and _is_valid_positive(soic_ndpw):
                    sim_soic_wafer = float(sim_soic_req * slice_per_wafer / soic_ndpw)
                    applied_stages.append("SOIC")
                else:
                    warnings.append("invalid slice_per_wafer/soic_ndpw for SOIC wafer simulation")
            else:
                warnings.append("failed SOIC required qty simulation")

    if cascade or ("interposer" in changed_stages):
        y_interposer = _pick_stage_value("yield_interposer_bump")
        interposer_ndpw = _pick_stage_value("interposer_ndpw")
        if _is_valid_positive(y_interposer) and _is_valid_positive(interposer_ndpw) and (not is_nan(sim_cowos)):
            sim_interposer = float(sim_cowos / interposer_ndpw / y_interposer)
            applied_stages.append("Interposer")
        else:
            warnings.append("invalid interposer_ndpw/yield_interposer_bump for interposer simulation")

    # IVR quantity chain (optional, PSF-specific):
    # ivr_qty = ceil(cowos_required_qty * substrate_ratio / substrate_yield / yield_ivr)
    # ivr_wafer = ceil(ivr_qty / ivr_dpw)
    if (not is_nan(sim_cowos)) and (cascade or bool(changed_stages)):
        substrate_ratio = _to_float(row.get("substrate_ratio"))
        substrate_yield = _pick_stage_value("substrate_yield")
        ivr_yield = _pick_stage_value("yield_ivr")
        ivr_dpw = _pick_stage_value("ivr_dpw")
        if (
            _is_valid_positive(substrate_ratio)
            and _is_valid_positive(substrate_yield)
            and _is_valid_positive(ivr_yield)
        ):
            next_ivr_qty = _ceil_qty(sim_cowos * substrate_ratio / substrate_yield / ivr_yield)
            if not is_nan(next_ivr_qty):
                sim_ivr_qty = next_ivr_qty
                if _is_valid_positive(ivr_dpw):
                    sim_ivr_wafer = _ceil_qty(sim_ivr_qty / ivr_dpw)
                    applied_stages.append("IVR")
                else:
                    warnings.append("invalid ivr_dpw for IVR wafer simulation")
            else:
                warnings.append("failed IVR qty simulation")
        elif "ivr" in changed_stages:
            warnings.append("invalid substrate_ratio/substrate_yield/yield_ivr for IVR simulation")

    result = {
        "sim_no_yield_asic_required_qty": sim_asic,
        "sim_no_yield_tmp_required_qty": sim_tmp,
        "sim_no_yield_cowos_required_qty": sim_cowos,
        "sim_no_yield_soic_required_qty": sim_soic_req,
        "sim_no_yield_soic_wafer_qty": sim_soic_wafer,
        "sim_no_yield_interposer_qty": sim_interposer,
        "sim_no_yield_ivr_qty": sim_ivr_qty,
        "sim_no_yield_ivr_wafer": sim_ivr_wafer,
    }
    applied_unique = sorted(set(applied_stages), key=applied_stages.index)
    return result, warnings, applied_unique


def simulate_yield_no_change(
    case_data: dict[str, Any],
    yield_info: dict[str, Any],
    *,
    case_quarter_basis: str,
    ct_simulated_new_window: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Simulate new-report quantities under no-yield-change assumption on full window."""

    changed_fields = [str(x) for x in yield_info.get("changed_yield_fields", []) if str(x)]
    changed_stages, unknown_fields = _changed_stage_set(changed_fields)
    month_col = _OUTPUT_MONTH_COL_BY_BASIS.get(str(case_quarter_basis))

    old_window = case_data.get("old_all")
    new_window = case_data.get("new_all")
    if not isinstance(old_window, pd.DataFrame):
        old_window = pd.DataFrame()
    if not isinstance(new_window, pd.DataFrame):
        new_window = pd.DataFrame()

    if month_col is None:
        return {
            "yield_sim_enabled": False,
            "yield_sim_reason": "yield_sim_not_supported_for_case_basis",
            "yield_sim_window_basis": "unsupported",
            "yield_sim_old_window_rows": int(len(old_window)),
            "yield_sim_new_window_rows": int(len(new_window)),
            "yield_sim_changed_fields": changed_fields,
            "yield_sim_changed_stages": sorted(_STAGE_LABEL.get(s, s) for s in changed_stages),
            "yield_sim_warnings": [f"unsupported basis: {case_quarter_basis}"],
            "yield_sim_formula_trace": [],
            "yield_sim_rows_sample": [],
            "yield_soic_month_table": [],
            "yield_cowos_month_table": [],
            "yield_ivr_month_table": [],
            "yield_soic_quarter_table": [],
            "yield_cowos_quarter_table": [],
            "yield_ivr_quarter_table": [],
            "yield_soic_month_table_ct_aligned": [],
            "yield_cowos_month_table_ct_aligned": [],
            "yield_ivr_month_table_ct_aligned": [],
            "yield_soic_quarter_table_ct_aligned": [],
            "yield_cowos_quarter_table_ct_aligned": [],
            "yield_ivr_quarter_table_ct_aligned": [],
        }

    if (not bool(yield_info.get("yield_changed", False))) or (not changed_stages):
        reason = "no_material_yield_change_detected"
        if changed_fields and not changed_stages:
            reason = "changed_yield_fields_not_supported"
        return {
            "yield_sim_enabled": False,
            "yield_sim_reason": reason,
            "yield_sim_window_basis": f"{month_col}_full_history",
            "yield_sim_old_window_rows": int(len(old_window)),
            "yield_sim_new_window_rows": int(len(new_window)),
            "yield_sim_changed_fields": changed_fields,
            "yield_sim_changed_stages": sorted(_STAGE_LABEL.get(s, s) for s in changed_stages),
            "yield_sim_warnings": [f"unsupported changed fields: {unknown_fields}"] if unknown_fields else [],
            "yield_sim_formula_trace": [],
            "yield_sim_rows_sample": [],
            "yield_soic_month_table": [],
            "yield_cowos_month_table": [],
            "yield_ivr_month_table": [],
            "yield_soic_quarter_table": [],
            "yield_cowos_quarter_table": [],
            "yield_ivr_quarter_table": [],
            "yield_soic_month_table_ct_aligned": [],
            "yield_cowos_month_table_ct_aligned": [],
            "yield_ivr_month_table_ct_aligned": [],
            "yield_soic_quarter_table_ct_aligned": [],
            "yield_cowos_quarter_table_ct_aligned": [],
            "yield_ivr_quarter_table_ct_aligned": [],
        }

    warnings: list[str] = []
    if unknown_fields:
        warnings.append(f"unsupported changed fields ignored: {unknown_fields}")

    baseline_cols = [month_col] + [c for c in _YIELD_BASELINE_FIELDS if c in old_window.columns]
    if month_col not in old_window.columns:
        warnings.append(f"old window missing month key column: {month_col}")
        baseline = pd.DataFrame(columns=[month_col])
    else:
        baseline = old_window.loc[:, baseline_cols].copy()
        baseline[month_col] = pd.to_numeric(baseline[month_col], errors="coerce").astype("Int64")
        for col in _YIELD_BASELINE_FIELDS:
            if col in baseline.columns:
                baseline[col] = pd.to_numeric(baseline[col], errors="coerce")
        baseline = baseline.dropna(subset=[month_col])
        if baseline.empty:
            warnings.append("old monthly baseline is empty")
        baseline = baseline.groupby(month_col, dropna=False).mean(numeric_only=True).reset_index()
        baseline = baseline.rename(columns={c: f"baseline_{c}" for c in baseline.columns if c != month_col})

    sim = new_window.copy().reset_index(drop=True)
    if month_col not in sim.columns:
        sim[month_col] = pd.Series([pd.NA] * len(sim), dtype="Int64")
    sim[month_col] = pd.to_numeric(sim[month_col], errors="coerce").astype("Int64")
    sim["yield_sim_baseline_month"] = sim[month_col]
    sim = sim.merge(baseline, on=month_col, how="left")
    sim["row_id"] = sim.index + 1

    row_warnings: list[str] = []
    applied_stage_text: list[str] = []
    sim_rows: list[dict[str, float]] = []
    changed_fields_set = set(changed_fields)

    for idx, row in sim.iterrows():
        sim_values, warn_list, applied_list = _simulate_row_no_yield_change(
            row,
            changed_stages=changed_stages,
            baseline_month_col=month_col,
        )
        sim_rows.append(sim_values)
        applied_stage_text.append(", ".join(applied_list) if applied_list else "")
        row_id = int(idx + 1)
        for warn in warn_list:
            row_warnings.append(f"row {row_id}: {warn}")

    sim_values_df = pd.DataFrame(sim_rows)
    for col in sim_values_df.columns:
        sim[col] = sim_values_df[col]
    sim["yield_sim_applied_stages"] = applied_stage_text

    warnings.extend(row_warnings[:200])

    old_soic = _agg_qty_by_period(old_window, "soic_out_month", "soic_wafer_qty")
    new_soic_actual = _agg_qty_by_period(new_window, "soic_out_month", "soic_wafer_qty")
    new_soic_sim = _agg_qty_by_period(sim, "soic_out_month", "sim_no_yield_soic_wafer_qty")
    soic_month_table = _build_month_table(old_soic, new_soic_actual, new_soic_sim)
    soic_quarter_table = _build_quarter_table(soic_month_table)

    old_cowos = _agg_qty_by_period(old_window, "cowos_out_month", "interposer_qty")
    new_cowos_actual = _agg_qty_by_period(new_window, "cowos_out_month", "interposer_qty")
    new_cowos_sim = _agg_qty_by_period(sim, "cowos_out_month", "sim_no_yield_interposer_qty")
    cowos_month_table = _build_month_table(old_cowos, new_cowos_actual, new_cowos_sim)
    cowos_quarter_table = _build_quarter_table(cowos_month_table)

    old_ivr = _agg_qty_by_period(old_window, "ivr_out_month", "ivr_wafer")
    new_ivr_actual = _agg_qty_by_period(new_window, "ivr_out_month", "ivr_wafer")
    new_ivr_sim = _agg_qty_by_period(sim, "ivr_out_month", "sim_no_yield_ivr_wafer")
    ivr_month_table = _build_month_table(old_ivr, new_ivr_actual, new_ivr_sim)
    ivr_quarter_table = _build_quarter_table(ivr_month_table)

    # CT-aligned no-yield simulation:
    # when CT changed, this estimates D1 + CT0 + Y0 month buckets.
    soic_month_table_ct_aligned = pd.DataFrame(columns=["output_month", "new_sim_no_yield_qty"])
    cowos_month_table_ct_aligned = pd.DataFrame(columns=["output_month", "new_sim_no_yield_qty"])
    ivr_month_table_ct_aligned = pd.DataFrame(columns=["output_month", "new_sim_no_yield_qty"])
    soic_quarter_table_ct_aligned = pd.DataFrame(columns=["output_quarter", "new_sim_no_yield_qty"])
    cowos_quarter_table_ct_aligned = pd.DataFrame(columns=["output_quarter", "new_sim_no_yield_qty"])
    ivr_quarter_table_ct_aligned = pd.DataFrame(columns=["output_quarter", "new_sim_no_yield_qty"])
    if str(case_quarter_basis) == "soic_output_quarter":
        ct_basis_col = "sim_soic_out_month"
    elif str(case_quarter_basis) == "cowos_output_quarter":
        ct_basis_col = "sim_cowos_out_month"
    else:
        ct_basis_col = "sim_ivr_out_month"
    ct_window = ct_simulated_new_window if isinstance(ct_simulated_new_window, pd.DataFrame) else pd.DataFrame()
    if ct_basis_col and (not ct_window.empty) and (ct_basis_col in ct_window.columns):
        baseline_ct = baseline.rename(columns={month_col: ct_basis_col})
        sim_ct = ct_window.copy().reset_index(drop=True)
        sim_ct[ct_basis_col] = pd.to_numeric(sim_ct[ct_basis_col], errors="coerce").astype("Int64")
        sim_ct["yield_sim_baseline_month_ct_aligned"] = sim_ct[ct_basis_col]
        sim_ct = sim_ct.merge(baseline_ct, on=ct_basis_col, how="left")

        ct_row_warnings: list[str] = []
        ct_sim_rows: list[dict[str, float]] = []
        for idx, row in sim_ct.iterrows():
            sim_values, warn_list, _ = _simulate_row_no_yield_change(
                row,
                changed_stages=changed_stages,
                baseline_month_col=ct_basis_col,
            )
            ct_sim_rows.append(sim_values)
            row_id = int(idx + 1)
            for warn in warn_list:
                ct_row_warnings.append(f"ct-window row {row_id}: {warn}")

        ct_values_df = pd.DataFrame(ct_sim_rows)
        for col in ct_values_df.columns:
            sim_ct[col] = ct_values_df[col]

        warnings.extend(ct_row_warnings[:200])

        soic_sim_ct = _agg_qty_by_period(sim_ct, "sim_soic_out_month", "sim_no_yield_soic_wafer_qty")
        cowos_sim_ct = _agg_qty_by_period(sim_ct, "sim_cowos_out_month", "sim_no_yield_interposer_qty")
        ivr_sim_ct = _agg_qty_by_period(sim_ct, "sim_ivr_out_month", "sim_no_yield_ivr_wafer")
        soic_month_table_ct_aligned = _build_sim_only_month_table(soic_sim_ct)
        cowos_month_table_ct_aligned = _build_sim_only_month_table(cowos_sim_ct)
        ivr_month_table_ct_aligned = _build_sim_only_month_table(ivr_sim_ct)
        soic_quarter_table_ct_aligned = _build_sim_only_quarter_table(soic_month_table_ct_aligned)
        cowos_quarter_table_ct_aligned = _build_sim_only_quarter_table(cowos_month_table_ct_aligned)
        ivr_quarter_table_ct_aligned = _build_sim_only_quarter_table(ivr_month_table_ct_aligned)
    elif bool(yield_info.get("yield_changed", False)):
        warnings.append("ct-aligned yield simulation unavailable: missing CT simulated month columns.")

    sample_cols = [
        "row_id",
        "quarter_code",
        "week_code",
        "soic_out_month",
        "cowos_out_month",
        "ivr_out_month",
        "product_demand",
        "asic_required_qty",
        "tmp_required_qty",
        "cowos_required_qty",
        "soic_required_qty",
        "soic_wafer_qty",
        "interposer_qty",
        "ivr_qty",
        "ivr_wafer",
        "sim_no_yield_asic_required_qty",
        "sim_no_yield_tmp_required_qty",
        "sim_no_yield_cowos_required_qty",
        "sim_no_yield_soic_required_qty",
        "sim_no_yield_soic_wafer_qty",
        "sim_no_yield_interposer_qty",
        "sim_no_yield_ivr_qty",
        "sim_no_yield_ivr_wafer",
        "yield_sim_baseline_month",
        "yield_sim_applied_stages",
    ]
    sample_cols = [c for c in sample_cols if c in sim.columns]

    formula_trace = [
        "asic_required_qty = ceil(product_demand / yield_board)",
        "tmp_required_qty = ceil(asic_required_qty / yield_tmp)",
        "cowos_required_qty = ceil(tmp_required_qty / (yield_cow * yield_os * yield_ast))",
        "soic_required_qty = ceil(cowos_required_qty / yield_soic_aggregated)",
        "soic_wafer_qty = soic_required_qty * slice_per_wafer / soic_ndpw",
        "interposer_qty = cowos_required_qty / interposer_ndpw / yield_interposer_bump",
        "ivr_qty = ceil(cowos_required_qty * substrate_ratio / substrate_yield / yield_ivr)",
        "ivr_wafer = ceil(ivr_qty / ivr_dpw)",
        "monthly baseline yields are taken from old report by output month key",
        f"baseline month key: {month_col}",
        "ct-aligned no-yield simulation uses CT-shifted month key when available",
        f"ct-aligned month key: {ct_basis_col}",
        f"changed fields used: {sorted(changed_fields_set)}",
    ]

    return {
        "yield_sim_enabled": True,
        "yield_sim_reason": "ok",
        "yield_sim_window_basis": f"{month_col}_full_history",
        "yield_sim_old_window_rows": int(len(old_window)),
        "yield_sim_new_window_rows": int(len(new_window)),
        "yield_sim_changed_fields": sorted(changed_fields_set),
        "yield_sim_changed_stages": sorted(_STAGE_LABEL.get(s, s) for s in changed_stages),
        "yield_sim_warnings": warnings,
        "yield_sim_formula_trace": formula_trace,
        "yield_sim_rows_sample": _df_to_records(sim.loc[:, sample_cols], limit=200),
        "yield_soic_month_table": _df_to_records(soic_month_table),
        "yield_cowos_month_table": _df_to_records(cowos_month_table),
        "yield_ivr_month_table": _df_to_records(ivr_month_table),
        "yield_soic_quarter_table": _df_to_records(soic_quarter_table),
        "yield_cowos_quarter_table": _df_to_records(cowos_quarter_table),
        "yield_ivr_quarter_table": _df_to_records(ivr_quarter_table),
        "yield_soic_month_table_ct_aligned": _df_to_records(soic_month_table_ct_aligned),
        "yield_cowos_month_table_ct_aligned": _df_to_records(cowos_month_table_ct_aligned),
        "yield_ivr_month_table_ct_aligned": _df_to_records(ivr_month_table_ct_aligned),
        "yield_soic_quarter_table_ct_aligned": _df_to_records(soic_quarter_table_ct_aligned),
        "yield_cowos_quarter_table_ct_aligned": _df_to_records(cowos_quarter_table_ct_aligned),
        "yield_ivr_quarter_table_ct_aligned": _df_to_records(ivr_quarter_table_ct_aligned),
    }
