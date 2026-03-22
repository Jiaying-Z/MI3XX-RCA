"""Yield change detection and localization at product-week granularity."""

from __future__ import annotations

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
}

TMP_SUBFIELD_MAP: dict[str, str] = {
    "UBI": "yield_ubi",
    "FT": "yield_ft",
    "SLT": "yield_slt",
    "Fuse/Pack": "yield_fuse_pack",
}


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

    stage_fields = list(YIELD_STAGE_FIELD_MAP.values())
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
    stage_magnitude: dict[str, float] = {stage: 0.0 for stage in YIELD_STAGE_FIELD_MAP}

    for week_code, row in merged.iterrows():
        week_int = int(week_code)
        tmp_changed_this_week = False

        for stage, field in YIELD_STAGE_FIELD_MAP.items():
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
                    "notes": f"{stage} yield changed materially at week level.",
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
    }
