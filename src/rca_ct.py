"""Cycle-time change detection and timing-shift localization."""

from __future__ import annotations

from typing import Any

import pandas as pd

from .rca_config import RCAConfig
from .rca_signals import is_nan, safe_abs_delta


CT_STAGE_FIELD_MAP: dict[str, str] = {
    "Board": "ct_board_weeks",
    "TMP": "ct_tmp_weeks",
    "CoWoS": "ct_cowos_weeks",
    "CPS_Ubump": "ct_cps_ubump_weeks",
}


def month_to_quarter(month_code: int | None) -> int | None:
    """Convert YYYYMM to YYYYQQ quarter code."""

    if month_code is None:
        return None
    m = int(month_code)
    year = m // 100
    month = m % 100
    if month < 1 or month > 12:
        return None
    quarter = (month - 1) // 3 + 1
    return year * 100 + quarter


def compare_ct_fields(
    old_metrics: dict[str, float],
    new_metrics: dict[str, float],
    config: RCAConfig,
) -> dict[str, Any]:
    """Compare CT fields at product snapshot level and emit CT events."""

    events: list[dict[str, Any]] = []
    changed_fields: list[str] = []
    changed_stages: list[str] = []
    top_stage: str | None = None
    top_delta = 0.0

    for stage, field in CT_STAGE_FIELD_MAP.items():
        old_value = old_metrics.get(field, float("nan"))
        new_value = new_metrics.get(field, float("nan"))
        delta = safe_abs_delta(old_value, new_value)

        if is_nan(delta):
            continue

        if abs(float(delta)) >= config.ct_change_threshold_weeks:
            changed_fields.append(field)
            changed_stages.append(stage)
            events.append(
                {
                    "driver_type": "ct",
                    "stage": stage,
                    "sub_stage": None,
                    "field_name": field,
                    "week_code": "snapshot",
                    "old_value": old_value,
                    "new_value": new_value,
                    "delta_value": delta,
                    "notes": "CT changed between report snapshots for this product.",
                }
            )
            if abs(float(delta)) > top_delta:
                top_delta = abs(float(delta))
                top_stage = stage

    return {
        "ct_changed": len(changed_fields) > 0,
        "changed_ct_fields": changed_fields,
        "changed_ct_stages": changed_stages,
        "top_ct_stage": top_stage,
        "events": events,
    }


def _period_delta(
    old_df: pd.DataFrame,
    new_df: pd.DataFrame,
    period_col: str,
    qty_col: str,
) -> pd.Series:
    """Compute new-old delta by period for one quantity column."""

    if period_col not in old_df.columns or period_col not in new_df.columns:
        return pd.Series(dtype="float64")
    if qty_col not in old_df.columns or qty_col not in new_df.columns:
        return pd.Series(dtype="float64")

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
    delta.index = pd.to_numeric(delta.index, errors="coerce")
    delta = delta[delta.index.notna()]
    if delta.empty:
        return pd.Series(dtype="float64")
    return delta.sort_index()


def _detect_shift_from_delta(delta: pd.Series, min_qty: float) -> dict[str, Any]:
    """Detect from/to period and shifted quantity from period deltas."""

    if delta.empty:
        return {
            "shift_detected": False,
            "from_period": None,
            "to_period": None,
            "shift_qty": 0.0,
            "direction": "none",
        }

    pos = delta[delta > min_qty]
    neg = delta[delta < -min_qty]
    if pos.empty or neg.empty:
        return {
            "shift_detected": False,
            "from_period": None,
            "to_period": None,
            "shift_qty": 0.0,
            "direction": "none",
        }

    from_period = int(neg.idxmin())
    to_period = int(pos.idxmax())
    shift_qty = float(min(abs(float(neg.min())), float(pos.max())))

    if to_period > from_period:
        direction = "later"
    elif to_period < from_period:
        direction = "earlier"
    else:
        direction = "none"

    return {
        "shift_detected": direction != "none" and shift_qty > min_qty,
        "from_period": from_period,
        "to_period": to_period,
        "shift_qty": shift_qty,
        "direction": direction,
    }


def _merge_window(case_data: dict[str, Any], key_prefix: str) -> pd.DataFrame:
    """Merge adjacent-quarter windows into one frame for shift tracing."""

    parts: list[pd.DataFrame] = []
    for suffix in ("prev", "current", "next"):
        key = f"{key_prefix}_{suffix}"
        frame = case_data.get(key)
        if isinstance(frame, pd.DataFrame) and not frame.empty:
            parts.append(frame)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, axis=0, ignore_index=True, sort=False)


def locate_shift_start_week(
    old_window_df: pd.DataFrame,
    new_window_df: pd.DataFrame,
    qty_col: str,
    direction: str,
    config: RCAConfig,
) -> int | None:
    """Locate approximate shift start week using sustained net week deltas."""

    week_delta = _period_delta(old_window_df, new_window_df, "week_code", qty_col)
    if week_delta.empty:
        return None

    if direction == "later":
        target_sign = -1
    elif direction == "earlier":
        target_sign = 1
    else:
        return None

    streak = 0
    cum_qty = 0.0
    for week_code, delta in week_delta.items():
        signed = float(delta) * float(target_sign)
        if signed > config.minor_contribution_threshold_qty:
            streak += 1
            cum_qty += abs(float(delta))
            if (
                streak >= int(config.shift_start_sustain_weeks)
                and cum_qty >= float(config.shift_start_min_cum_qty)
            ):
                return int(week_code)
        else:
            streak = 0
            cum_qty = 0.0
    return None


def detect_ct_shift(
    case_data: dict[str, Any],
    ct_compare: dict[str, Any],
    config: RCAConfig,
) -> dict[str, Any]:
    """Detect where quantity re-bucketing occurred for CT-driven changes."""

    old_window = _merge_window(case_data, "old")
    new_window = _merge_window(case_data, "new")

    soic_delta = _period_delta(old_window, new_window, "soic_out_month", "soic_wafer_qty")
    cowos_delta = _period_delta(old_window, new_window, "cowos_out_month", "interposer_qty")

    soic_shift = _detect_shift_from_delta(soic_delta, config.minor_contribution_threshold_qty)
    cowos_shift = _detect_shift_from_delta(cowos_delta, config.minor_contribution_threshold_qty)

    raw_month_shift_detected = bool(soic_shift["shift_detected"] or cowos_shift["shift_detected"])

    # CT timing shift is only considered valid root-cause evidence if CT changed.
    timing_shift_detected = bool(ct_compare["ct_changed"] and raw_month_shift_detected)

    if soic_shift["shift_qty"] >= cowos_shift["shift_qty"]:
        primary_shift = soic_shift
        primary_qty_col = "soic_wafer_qty"
    else:
        primary_shift = cowos_shift
        primary_qty_col = "interposer_qty"

    direction = primary_shift["direction"] if timing_shift_detected else "none"
    shift_from_quarter = (
        month_to_quarter(primary_shift["from_period"])
        if timing_shift_detected
        else None
    )
    shift_to_quarter = (
        month_to_quarter(primary_shift["to_period"])
        if timing_shift_detected
        else None
    )

    shift_start_week = (
        locate_shift_start_week(old_window, new_window, primary_qty_col, direction, config)
        if timing_shift_detected
        else None
    )

    notes = (
        f"CT changed={ct_compare['ct_changed']}; "
        f"SOIC month shift={soic_shift['direction']} {soic_shift['from_period']}->{soic_shift['to_period']} "
        f"(qty={soic_shift['shift_qty']:.2f}); "
        f"COWOS month shift={cowos_shift['direction']} {cowos_shift['from_period']}->{cowos_shift['to_period']} "
        f"(qty={cowos_shift['shift_qty']:.2f})."
    )

    return {
        "raw_month_shift_detected": raw_month_shift_detected,
        "timing_shift_detected": timing_shift_detected,
        "shift_direction": direction,
        "shift_start_week": shift_start_week,
        "shift_from_quarter": shift_from_quarter,
        "shift_to_quarter": shift_to_quarter,
        "shift_start_soic_out_month": soic_shift["from_period"],
        "shift_start_cowos_out_month": cowos_shift["from_period"],
        "soic_shift_from_month": soic_shift["from_period"],
        "soic_shift_to_month": soic_shift["to_period"],
        "cowos_shift_from_month": cowos_shift["from_period"],
        "cowos_shift_to_month": cowos_shift["to_period"],
        "soic_shift_direction": soic_shift["direction"],
        "cowos_shift_direction": cowos_shift["direction"],
        "soic_shift_qty": float(soic_shift["shift_qty"]),
        "cowos_shift_qty": float(cowos_shift["shift_qty"]),
        "ct_shift_soic_qty": float(soic_shift["shift_qty"]) if timing_shift_detected else 0.0,
        "ct_shift_interposer_qty": float(cowos_shift["shift_qty"]) if timing_shift_detected else 0.0,
        "timing_notes": notes,
    }
