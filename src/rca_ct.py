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
    "IVR_Out": "ct_ivr_out_weeks",
}

# Stage-to-output impact mapping used for CT contribution attribution.
# CPS_Ubump is downstream of Interposer output, so it affects SOIC only.
CT_STAGE_OUTPUT_IMPACT: dict[str, dict[str, bool]] = {
    "Board": {"soic": True, "interposer": True, "ivr": True},
    "TMP": {"soic": True, "interposer": True, "ivr": True},
    "CoWoS": {"soic": True, "interposer": True, "ivr": True},
    "CPS_Ubump": {"soic": True, "interposer": False, "ivr": False},
    "IVR_Out": {"soic": False, "interposer": False, "ivr": True},
}

_CT_FLOAT_EPS = 1e-9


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


def _safe_numeric_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(float("nan"), index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce")


def _safe_datetime_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    return pd.to_datetime(df[col], errors="coerce")


def _clean_ct_float(value: Any) -> float:
    """Normalize tiny floating-point noise for CT values/deltas."""

    if value is None:
        return float("nan")
    if isinstance(value, float) and pd.isna(value):
        return float("nan")

    num = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(num):
        return float("nan")

    v = float(num)
    if abs(v) < _CT_FLOAT_EPS:
        return 0.0

    nearest_int = round(v)
    if abs(v - float(nearest_int)) < _CT_FLOAT_EPS:
        return float(nearest_int)

    return float(round(v, 9))


def _to_sunday(dt_value: pd.Timestamp) -> pd.Timestamp:
    """Map any date to the week-ending Sunday."""

    weekday = int(dt_value.weekday())  # Monday=0 ... Sunday=6
    return dt_value + pd.to_timedelta(6 - weekday, unit="D")


def _parse_week_value_to_sunday(value: Any) -> pd.Timestamp | None:
    """Parse week/date-like value and normalize to week-ending Sunday date."""

    if value is None or (isinstance(value, float) and pd.isna(value)):
        return pd.NaT

    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return pd.NaT
        return _to_sunday(value)

    if isinstance(value, (int, float)) and not pd.isna(value):
        numeric_value = float(value)
        # Excel serial date fallback.
        if 30000 <= numeric_value <= 80000:
            try:
                dt_excel = pd.to_datetime(numeric_value, unit="D", origin="1899-12-30", errors="coerce")
                if not pd.isna(dt_excel):
                    return _to_sunday(pd.Timestamp(dt_excel))
            except Exception:
                pass

    text = str(value).strip()
    if not text:
        return pd.NaT

    # First pass: standard date parsing (handles Excel-readable date strings).
    dt_direct = pd.to_datetime(text, errors="coerce")
    if not pd.isna(dt_direct):
        return _to_sunday(pd.Timestamp(dt_direct))

    # Numeric patterns: YYYYMMDD / YYYYWW / YYYYWWD.
    digits = "".join(ch for ch in text if ch.isdigit())
    if len(digits) == 8:
        dt_ymd = pd.to_datetime(digits, format="%Y%m%d", errors="coerce")
        if not pd.isna(dt_ymd):
            return _to_sunday(pd.Timestamp(dt_ymd))

    if len(digits) >= 6:
        year = int(digits[:4])
        week = int(digits[4:6])
        weekday = 7
        if len(digits) >= 7:
            day_digit = int(digits[6])
            if 1 <= day_digit <= 7:
                weekday = day_digit
        try:
            dt_iso = pd.Timestamp.fromisocalendar(year, week, weekday)
            return _to_sunday(dt_iso)
        except Exception:
            return pd.NaT

    return pd.NaT


def _week_series_to_sunday(series: pd.Series) -> pd.Series:
    """Vectorized conversion of week-coded values to Sunday dates."""

    return series.apply(_parse_week_value_to_sunday)


def _parse_week_value_raw_datetime(value: Any) -> pd.Timestamp | None:
    """Parse week/date-like value and keep the parsed date without Sunday normalization."""

    if value is None or (isinstance(value, float) and pd.isna(value)):
        return pd.NaT

    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return pd.NaT
        return pd.Timestamp(value)

    if isinstance(value, (int, float)) and not pd.isna(value):
        numeric_value = float(value)
        # Excel serial date fallback.
        if 30000 <= numeric_value <= 80000:
            try:
                dt_excel = pd.to_datetime(numeric_value, unit="D", origin="1899-12-30", errors="coerce")
                if not pd.isna(dt_excel):
                    return pd.Timestamp(dt_excel)
            except Exception:
                pass

    text = str(value).strip()
    if not text:
        return pd.NaT

    dt_direct = pd.to_datetime(text, errors="coerce")
    if not pd.isna(dt_direct):
        return pd.Timestamp(dt_direct)

    digits = "".join(ch for ch in text if ch.isdigit())
    if len(digits) == 8:
        dt_ymd = pd.to_datetime(digits, format="%Y%m%d", errors="coerce")
        if not pd.isna(dt_ymd):
            return pd.Timestamp(dt_ymd)

    if len(digits) >= 6:
        year = int(digits[:4])
        week = int(digits[4:6])
        weekday = 7
        if len(digits) >= 7:
            day_digit = int(digits[6])
            if 1 <= day_digit <= 7:
                weekday = day_digit
        try:
            return pd.Timestamp.fromisocalendar(year, week, weekday)
        except Exception:
            return pd.NaT

    return pd.NaT


def _week_series_to_raw_datetime(series: pd.Series) -> pd.Series:
    """Vectorized conversion of week-coded values to raw datetime."""

    return series.apply(_parse_week_value_raw_datetime)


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


def _period_delta(
    old_df: pd.DataFrame,
    new_df: pd.DataFrame,
    period_col: str,
    qty_col: str,
) -> pd.Series:
    """Compute new-old delta by period for one quantity column."""

    old_grp = _agg_qty_by_period(old_df, period_col, qty_col).rename("old")
    new_grp = _agg_qty_by_period(new_df, period_col, qty_col).rename("new")
    if old_grp.empty and new_grp.empty:
        return pd.Series(dtype="float64")

    merged = pd.concat([old_grp, new_grp], axis=1).fillna(0.0)
    delta = merged["new"] - merged["old"]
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


def _resolve_simulation_window(
    case_data: dict[str, Any],
    case_quarter_basis: str,
    config: RCAConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, str, str]:
    """Resolve old/new simulation windows and metadata."""

    mode = str(getattr(config, "ct_simulation_window_mode", "adjacent") or "adjacent").strip().lower()

    if case_quarter_basis in {"soic_output_quarter", "cowos_output_quarter", "ivr_output_quarter"}:
        if mode == "full_history":
            old_window = case_data.get("old_all")
            new_window = case_data.get("new_all")
            simulation_window_basis = f"{case_quarter_basis}_full_history"
            simulation_window_mode = "full_history"
        else:
            old_window = _merge_window(case_data, "old")
            new_window = _merge_window(case_data, "new")
            simulation_window_basis = f"{case_quarter_basis}_prev_current_next"
            simulation_window_mode = "adjacent"
    else:
        old_window = case_data.get("old_current")
        new_window = case_data.get("new_current")
        simulation_window_basis = "demand_quarter_current_only"
        simulation_window_mode = "current_only"

    if not isinstance(old_window, pd.DataFrame):
        old_window = pd.DataFrame()
    if not isinstance(new_window, pd.DataFrame):
        new_window = pd.DataFrame()

    return old_window, new_window, simulation_window_mode, simulation_window_basis


def _stream_impacts_from_ct_stages(changed_stages: set[str]) -> tuple[bool, bool, bool]:
    """Return (soic_impacted, interposer_impacted, ivr_impacted) by changed CT stages."""

    soic_impacted = False
    interposer_impacted = False
    ivr_impacted = False
    for stage in changed_stages:
        impact = CT_STAGE_OUTPUT_IMPACT.get(stage)
        if impact is None:
            continue
        soic_impacted = soic_impacted or bool(impact.get("soic", False))
        interposer_impacted = interposer_impacted or bool(impact.get("interposer", False))
        ivr_impacted = ivr_impacted or bool(impact.get("ivr", False))
    return soic_impacted, interposer_impacted, ivr_impacted


def _shift_month_code_by_days(month_code: Any, days: float) -> int | None:
    """Shift YYYYMM month code by day offset using mid-month anchor."""

    month_num = pd.to_numeric(pd.Series([month_code]), errors="coerce").iloc[0]
    if pd.isna(month_num):
        return None
    m = int(month_num)
    year = m // 100
    month = m % 100
    if month < 1 or month > 12:
        return None
    base = pd.Timestamp(year=year, month=month, day=15)
    shifted = base + pd.to_timedelta(float(days), unit="D")
    return int(shifted.year * 100 + shifted.month)


def _month_code_from_datetime(dt: pd.Series) -> pd.Series:
    month = dt.dt.year * 100 + dt.dt.month
    return month.astype("Int64")


def _build_stage_snapshot(
    case_data: dict[str, Any],
    config: RCAConfig,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Build CT stage snapshot table and changed-stage delta map."""

    old_metrics = case_data.get("old_metrics", {})
    new_metrics = case_data.get("new_metrics", {})
    rows: list[dict[str, Any]] = []
    stage_delta_weeks: dict[str, float] = {}

    for stage, field in CT_STAGE_FIELD_MAP.items():
        old_value = _clean_ct_float(old_metrics.get(field, float("nan")))
        new_value = _clean_ct_float(new_metrics.get(field, float("nan")))
        delta = _clean_ct_float(safe_abs_delta(old_value, new_value))
        changed = (not is_nan(delta)) and (abs(float(delta)) >= config.ct_change_threshold_weeks)
        impacts = CT_STAGE_OUTPUT_IMPACT.get(stage, {"soic": False, "interposer": False, "ivr": False})

        if changed:
            stage_delta_weeks[stage] = float(delta)

        rows.append(
            {
                "stage": stage,
                "field_name": field,
                "old_ct_weeks": old_value,
                "new_ct_weeks": new_value,
                "delta_weeks": delta,
                "impacts_soic": bool(impacts.get("soic", False)),
                "impacts_interposer": bool(impacts.get("interposer", False)),
                "impacts_ivr": bool(impacts.get("ivr", False)),
                "changed_flag": bool(changed),
            }
        )

    return rows, stage_delta_weeks


def _build_simulated_new_window(
    new_window: pd.DataFrame,
    *,
    soic_impacted: bool,
    interposer_impacted: bool,
    ivr_impacted: bool,
    shift_weeks_soic: float,
    shift_weeks_interposer: float,
    shift_weeks_ivr: float,
    soic_use_week_direct: bool = False,
) -> pd.DataFrame:
    """Build new-report counterfactual rows under no-CT-change simulation."""

    out = new_window.copy().reset_index(drop=True)
    out["row_id"] = out.index + 1

    if "soic_out_week" in out.columns:
        if soic_use_week_direct:
            soic_week_actual = _week_series_to_raw_datetime(out["soic_out_week"])
        else:
            soic_week_actual = _week_series_to_sunday(out["soic_out_week"])
    else:
        soic_week_actual = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns]")
    # COWOS simulation uses direct week values (no Sunday normalization).
    cowos_week_actual = (
        _week_series_to_raw_datetime(out["cowos_out_week"])
        if "cowos_out_week" in out.columns
        else pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns]")
    )
    # IVR week is already Sunday-normalized in source report.
    ivr_week_actual = (
        _week_series_to_raw_datetime(out["ivr_out_week"])
        if "ivr_out_week" in out.columns
        else pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns]")
    )

    soic_date_actual = _safe_datetime_series(out, "soic_out_date")
    cowos_date_actual = _safe_datetime_series(out, "cowos_out_date")
    ivr_date_actual = _safe_datetime_series(out, "ivr_out_date")
    soic_out_actual = soic_week_actual.where(soic_week_actual.notna(), soic_date_actual)
    cowos_out_actual = cowos_week_actual.where(cowos_week_actual.notna(), cowos_date_actual)
    ivr_out_actual = ivr_week_actual.where(ivr_week_actual.notna(), ivr_date_actual)
    if soic_use_week_direct:
        soic_out_actual = soic_out_actual.apply(lambda x: pd.Timestamp(x) if pd.notna(x) else pd.NaT)
    else:
        soic_out_actual = soic_out_actual.apply(lambda x: _to_sunday(pd.Timestamp(x)) if pd.notna(x) else pd.NaT)
    cowos_out_actual = cowos_out_actual.apply(lambda x: pd.Timestamp(x) if pd.notna(x) else pd.NaT)
    ivr_out_actual = ivr_out_actual.apply(lambda x: pd.Timestamp(x) if pd.notna(x) else pd.NaT)

    soic_month_actual = _safe_numeric_series(out, "soic_out_month")
    cowos_month_actual = _safe_numeric_series(out, "cowos_out_month")
    ivr_month_actual = _safe_numeric_series(out, "ivr_out_month")

    # Backward scheduling identity:
    #   out_date = demand_date - total_ct_weeks*7
    # To simulate "no CT change" from new snapshot to old CT baseline:
    #   sim_no_ct_out_date = new_out_date + (new_ct - old_ct)*7
    soic_days_shift = float(shift_weeks_soic) * 7.0 if soic_impacted else 0.0
    cowos_days_shift = float(shift_weeks_interposer) * 7.0 if interposer_impacted else 0.0
    ivr_days_shift = float(shift_weeks_ivr) * 7.0 if ivr_impacted else 0.0

    if soic_impacted and abs(float(shift_weeks_soic)) > 0:
        soic_date_sim = soic_out_actual + pd.to_timedelta(soic_days_shift, unit="D")
    else:
        soic_date_sim = soic_out_actual

    if interposer_impacted and abs(float(shift_weeks_interposer)) > 0:
        cowos_date_sim = cowos_out_actual + pd.to_timedelta(cowos_days_shift, unit="D")
    else:
        cowos_date_sim = cowos_out_actual
    if ivr_impacted and abs(float(shift_weeks_ivr)) > 0:
        ivr_date_sim = ivr_out_actual + pd.to_timedelta(ivr_days_shift, unit="D")
    else:
        ivr_date_sim = ivr_out_actual

    if soic_use_week_direct:
        soic_date_sim = soic_date_sim.apply(lambda x: pd.Timestamp(x) if pd.notna(x) else pd.NaT)
    else:
        soic_date_sim = soic_date_sim.apply(lambda x: _to_sunday(pd.Timestamp(x)) if pd.notna(x) else pd.NaT)
    cowos_date_sim = cowos_date_sim.apply(lambda x: pd.Timestamp(x) if pd.notna(x) else pd.NaT)
    ivr_date_sim = ivr_date_sim.apply(lambda x: pd.Timestamp(x) if pd.notna(x) else pd.NaT)

    soic_month_sim = _month_code_from_datetime(soic_date_sim)
    cowos_month_sim = _month_code_from_datetime(cowos_date_sim)
    ivr_month_sim = _month_code_from_datetime(ivr_date_sim)

    soic_fallback = soic_month_actual.apply(
        lambda m: _shift_month_code_by_days(m, soic_days_shift)
    ).astype("Int64")
    cowos_fallback = cowos_month_actual.apply(
        lambda m: _shift_month_code_by_days(m, cowos_days_shift)
    ).astype("Int64")
    ivr_fallback = ivr_month_actual.apply(
        lambda m: _shift_month_code_by_days(m, ivr_days_shift)
    ).astype("Int64")

    soic_month_sim = soic_month_sim.where(soic_month_sim.notna(), soic_fallback)
    cowos_month_sim = cowos_month_sim.where(cowos_month_sim.notna(), cowos_fallback)
    ivr_month_sim = ivr_month_sim.where(ivr_month_sim.notna(), ivr_fallback)

    # No CT change (or no interposer-impact CT change) must keep source month buckets.
    if (not interposer_impacted) or (abs(float(shift_weeks_interposer)) < _CT_FLOAT_EPS):
        cowos_month_sim = cowos_month_actual.astype("Int64")
    if (not ivr_impacted) or (abs(float(shift_weeks_ivr)) < _CT_FLOAT_EPS):
        ivr_month_sim = ivr_month_actual.astype("Int64")

    out["actual_soic_out_week_sunday"] = soic_out_actual
    out["actual_cowos_out_week_sunday"] = cowos_out_actual
    out["actual_ivr_out_week_sunday"] = ivr_out_actual
    out["sim_soic_out_week_sunday"] = soic_date_sim
    out["sim_cowos_out_week_sunday"] = cowos_date_sim
    out["sim_ivr_out_week_sunday"] = ivr_date_sim
    out["sim_soic_out_date"] = soic_date_sim
    out["sim_cowos_out_date"] = cowos_date_sim
    out["sim_ivr_out_date"] = ivr_date_sim
    out["sim_soic_out_month"] = soic_month_sim
    out["sim_cowos_out_month"] = cowos_month_sim
    out["sim_ivr_out_month"] = ivr_month_sim
    return out


def _build_month_table(
    old_qty: pd.Series,
    new_actual_qty: pd.Series,
    new_sim_qty: pd.Series,
) -> pd.DataFrame:
    """Build month-level CT simulation table."""

    merged = pd.concat(
        [
            old_qty.rename("old_qty"),
            new_actual_qty.rename("new_actual_qty"),
            new_sim_qty.rename("new_sim_no_ct_qty"),
        ],
        axis=1,
    ).fillna(0.0)
    if merged.empty:
        return pd.DataFrame(
            columns=[
                "output_month",
                "old_qty",
                "new_actual_qty",
                "new_sim_no_ct_qty",
                "ct_driven_qty",
                "non_ct_qty",
            ]
        )

    merged.index = pd.to_numeric(merged.index, errors="coerce")
    merged = merged[merged.index.notna()].sort_index()
    merged["output_month"] = merged.index.astype(int)
    merged["ct_driven_qty"] = merged["new_actual_qty"] - merged["new_sim_no_ct_qty"]
    merged["non_ct_qty"] = merged["new_sim_no_ct_qty"] - merged["old_qty"]
    return merged.loc[
        :,
        [
            "output_month",
            "old_qty",
            "new_actual_qty",
            "new_sim_no_ct_qty",
            "ct_driven_qty",
            "non_ct_qty",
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
                "new_sim_no_ct_qty",
                "ct_driven_qty",
                "non_ct_qty",
            ]
        )

    work = month_table.copy()
    work["output_quarter"] = work["output_month"].apply(
        lambda x: month_to_quarter(int(x)) if pd.notna(x) else None
    )
    work = work.dropna(subset=["output_quarter"])
    if work.empty:
        return pd.DataFrame(
            columns=[
                "output_quarter",
                "old_qty",
                "new_actual_qty",
                "new_sim_no_ct_qty",
                "ct_driven_qty",
                "non_ct_qty",
            ]
        )

    grouped = (
        work.groupby("output_quarter", dropna=False)[
            ["old_qty", "new_actual_qty", "new_sim_no_ct_qty", "ct_driven_qty", "non_ct_qty"]
        ]
        .sum(min_count=1)
        .reset_index()
    )
    grouped["output_quarter"] = pd.to_numeric(grouped["output_quarter"], errors="coerce").astype("Int64")
    grouped = grouped.sort_values("output_quarter", kind="stable").reset_index(drop=True)
    return grouped


def _df_to_records(df: pd.DataFrame, limit: int | None = None) -> list[dict[str, Any]]:
    """Convert DataFrame to JSON-friendly records."""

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
        old_value = _clean_ct_float(old_metrics.get(field, float("nan")))
        new_value = _clean_ct_float(new_metrics.get(field, float("nan")))
        delta = _clean_ct_float(safe_abs_delta(old_value, new_value))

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

    case_quarter_basis = str(case_data.get("case_quarter_basis", "demand_quarter"))
    old_window, new_window, simulation_window_mode, simulation_window_basis = _resolve_simulation_window(
        case_data=case_data,
        case_quarter_basis=case_quarter_basis,
        config=config,
    )

    stage_snapshot, stage_delta_weeks = _build_stage_snapshot(case_data, config)
    changed_stages = set(stage_delta_weeks.keys())
    soic_impacted, interposer_impacted, ivr_impacted = _stream_impacts_from_ct_stages(changed_stages)

    shift_weeks_soic = sum(
        delta for stage, delta in stage_delta_weeks.items() if CT_STAGE_OUTPUT_IMPACT.get(stage, {}).get("soic")
    )
    shift_weeks_interposer = sum(
        delta for stage, delta in stage_delta_weeks.items() if CT_STAGE_OUTPUT_IMPACT.get(stage, {}).get("interposer")
    )
    shift_weeks_ivr = sum(
        delta for stage, delta in stage_delta_weeks.items() if CT_STAGE_OUTPUT_IMPACT.get(stage, {}).get("ivr")
    )

    simulated_new = _build_simulated_new_window(
        new_window,
        soic_impacted=soic_impacted,
        interposer_impacted=interposer_impacted,
        ivr_impacted=ivr_impacted,
        shift_weeks_soic=shift_weeks_soic,
        shift_weeks_interposer=shift_weeks_interposer,
        shift_weeks_ivr=shift_weeks_ivr,
        soic_use_week_direct=(case_quarter_basis == "soic_output_quarter"),
    )

    old_soic = _agg_qty_by_period(old_window, "soic_out_month", "soic_wafer_qty")
    new_soic_actual = _agg_qty_by_period(new_window, "soic_out_month", "soic_wafer_qty")
    new_soic_sim = _agg_qty_by_period(simulated_new, "sim_soic_out_month", "soic_wafer_qty")
    soic_month_table = _build_month_table(old_soic, new_soic_actual, new_soic_sim)
    soic_quarter_table = _build_quarter_table(soic_month_table)

    old_cowos = _agg_qty_by_period(old_window, "cowos_out_month", "interposer_qty")
    new_cowos_actual = _agg_qty_by_period(new_window, "cowos_out_month", "interposer_qty")
    new_cowos_sim = _agg_qty_by_period(simulated_new, "sim_cowos_out_month", "interposer_qty")
    cowos_month_table = _build_month_table(old_cowos, new_cowos_actual, new_cowos_sim)
    cowos_quarter_table = _build_quarter_table(cowos_month_table)

    old_ivr = _agg_qty_by_period(old_window, "ivr_out_month", "ivr_wafer")
    new_ivr_actual = _agg_qty_by_period(new_window, "ivr_out_month", "ivr_wafer")
    new_ivr_sim = _agg_qty_by_period(simulated_new, "sim_ivr_out_month", "ivr_wafer")
    ivr_month_table = _build_month_table(old_ivr, new_ivr_actual, new_ivr_sim)
    ivr_quarter_table = _build_quarter_table(ivr_month_table)

    soic_ct_delta = (
        soic_month_table.set_index("output_month")["ct_driven_qty"]
        if not soic_month_table.empty
        else pd.Series(dtype="float64")
    )
    cowos_ct_delta = (
        cowos_month_table.set_index("output_month")["ct_driven_qty"]
        if not cowos_month_table.empty
        else pd.Series(dtype="float64")
    )
    ivr_ct_delta = (
        ivr_month_table.set_index("output_month")["ct_driven_qty"]
        if not ivr_month_table.empty
        else pd.Series(dtype="float64")
    )

    soic_shift = _detect_shift_from_delta(soic_ct_delta, config.minor_contribution_threshold_qty)
    cowos_shift = _detect_shift_from_delta(cowos_ct_delta, config.minor_contribution_threshold_qty)
    ivr_shift = _detect_shift_from_delta(ivr_ct_delta, config.minor_contribution_threshold_qty)

    soic_shift_detected = bool(soic_impacted and soic_shift["shift_detected"])
    cowos_shift_detected = bool(interposer_impacted and cowos_shift["shift_detected"])
    ivr_shift_detected = bool(ivr_impacted and ivr_shift["shift_detected"])
    raw_month_shift_detected = bool(soic_shift_detected or cowos_shift_detected or ivr_shift_detected)

    # CT timing shift is only considered valid root-cause evidence if CT changed.
    timing_shift_detected = bool(ct_compare["ct_changed"] and raw_month_shift_detected)

    candidates: list[tuple[str, dict[str, Any], str]] = []
    if soic_shift_detected:
        candidates.append(("soic", soic_shift, "soic_wafer_qty"))
    if cowos_shift_detected:
        candidates.append(("interposer", cowos_shift, "interposer_qty"))
    if ivr_shift_detected:
        candidates.append(("ivr", ivr_shift, "ivr_wafer"))

    if candidates:
        _, primary_shift, primary_qty_col = max(candidates, key=lambda item: abs(float(item[1].get("shift_qty", 0.0))))
    else:
        primary_shift = {
            "shift_detected": False,
            "from_period": None,
            "to_period": None,
            "shift_qty": 0.0,
            "direction": "none",
        }
        primary_qty_col = "soic_wafer_qty"

    direction = primary_shift["direction"] if timing_shift_detected else "none"
    shift_from_quarter = month_to_quarter(primary_shift["from_period"]) if timing_shift_detected else None
    shift_to_quarter = month_to_quarter(primary_shift["to_period"]) if timing_shift_detected else None

    shift_start_week = (
        locate_shift_start_week(old_window, new_window, primary_qty_col, direction, config)
        if timing_shift_detected
        else None
    )

    if case_quarter_basis == "soic_output_quarter":
        formula_trace = [
            "ct_sim_method=direct_week_shift_output_basis",
            "sim_soic_out_week = soic_out_week + (sum(new_ct-old_ct for SOIC-impacted stages) * 7 days)",
            "sim_soic_out_month = YYYYMM(sim_soic_out_week)",
            "sim_cowos_out_week = cowos_out_week + (sum(new_ct-old_ct for Interposer-impacted stages) * 7 days)",
            "sim_cowos_out_month = YYYYMM(sim_cowos_out_week)",
            "sim_ivr_out_week = ivr_out_week + (sum(new_ct-old_ct for IVR-impacted stages) * 7 days)",
            "sim_ivr_out_month = YYYYMM(sim_ivr_out_week)",
            "ct_driven_qty(month) = new_actual_qty(month) - new_sim_no_ct_qty(month)",
            "non_ct_qty(month) = new_sim_no_ct_qty(month) - old_qty(month)",
            (
                f"shift_weeks_soic={shift_weeks_soic:.4f}; "
                f"shift_weeks_interposer={shift_weeks_interposer:.4f}; "
                f"shift_weeks_ivr={shift_weeks_ivr:.4f}"
            ),
        ]
    elif case_quarter_basis == "ivr_output_quarter":
        formula_trace = [
            "ct_sim_method=direct_ivr_week_shift",
            "sim_ivr_out_week = ivr_out_week + (sum(new_ct-old_ct for IVR-impacted stages) * 7 days)",
            "sim_ivr_out_month = YYYYMM(sim_ivr_out_week)",
            "sim_cowos_out_week = cowos_out_week + (sum(new_ct-old_ct for Interposer-impacted stages) * 7 days)",
            "sim_cowos_out_month = YYYYMM(sim_cowos_out_week)",
            "ct_driven_qty(month) = new_actual_qty(month) - new_sim_no_ct_qty(month)",
            "non_ct_qty(month) = new_sim_no_ct_qty(month) - old_qty(month)",
            (
                f"shift_weeks_soic={shift_weeks_soic:.4f}; "
                f"shift_weeks_interposer={shift_weeks_interposer:.4f}; "
                f"shift_weeks_ivr={shift_weeks_ivr:.4f}"
            ),
        ]
    else:
        formula_trace = [
            "ct_sim_method=week_sunday_shift_counterfactual",
            "out_date = demand_date - total_ct_weeks*7",
            "sim_no_ct_date = new_actual_out_date + (sum(new_ct-old_ct for impacted stages) * 7 days)",
            "sim_out_week_sunday = Sunday(sim_no_ct_date)",
            "sim_out_month = YYYYMM(sim_out_week_sunday)",
            "sim_cowos_out_week = cowos_out_week + (sum(new_ct-old_ct for Interposer-impacted stages) * 7 days)",
            "sim_cowos_out_month = YYYYMM(sim_cowos_out_week)",
            "sim_ivr_out_week = ivr_out_week + (sum(new_ct-old_ct for IVR-impacted stages) * 7 days)",
            "sim_ivr_out_month = YYYYMM(sim_ivr_out_week)",
            "ct_driven_qty(month) = new_actual_qty(month) - new_sim_no_ct_qty(month)",
            "non_ct_qty(month) = new_sim_no_ct_qty(month) - old_qty(month)",
            (
                f"shift_weeks_soic={shift_weeks_soic:.4f}; "
                f"shift_weeks_interposer={shift_weeks_interposer:.4f}; "
                f"shift_weeks_ivr={shift_weeks_ivr:.4f}"
            ),
        ]

    if not soic_month_table.empty:
        top_idx = soic_month_table["ct_driven_qty"].abs().idxmax()
        top_row = soic_month_table.loc[top_idx]
        formula_trace.append(
            "SOIC example: "
            f"{int(top_row['output_month'])}: "
            f"{float(top_row['new_actual_qty']):.4f} - {float(top_row['new_sim_no_ct_qty']):.4f} "
            f"= {float(top_row['ct_driven_qty']):.4f}"
        )
    if not cowos_month_table.empty:
        top_idx = cowos_month_table["ct_driven_qty"].abs().idxmax()
        top_row = cowos_month_table.loc[top_idx]
        formula_trace.append(
            "Interposer example: "
            f"{int(top_row['output_month'])}: "
            f"{float(top_row['new_actual_qty']):.4f} - {float(top_row['new_sim_no_ct_qty']):.4f} "
            f"= {float(top_row['ct_driven_qty']):.4f}"
        )
    if not ivr_month_table.empty:
        top_idx = ivr_month_table["ct_driven_qty"].abs().idxmax()
        top_row = ivr_month_table.loc[top_idx]
        formula_trace.append(
            "IVR example: "
            f"{int(top_row['output_month'])}: "
            f"{float(top_row['new_actual_qty']):.4f} - {float(top_row['new_sim_no_ct_qty']):.4f} "
            f"= {float(top_row['ct_driven_qty']):.4f}"
        )

    notes = (
        f"CT changed={ct_compare['ct_changed']}; changed stages={sorted(changed_stages)}; "
        f"SOIC impacted={soic_impacted}; Interposer impacted={interposer_impacted}; IVR impacted={ivr_impacted}; "
        f"SOIC simulated shift weeks={shift_weeks_soic:.4f}; "
        f"Interposer simulated shift weeks={shift_weeks_interposer:.4f}; "
        f"IVR simulated shift weeks={shift_weeks_ivr:.4f}; "
        f"SOIC month shift={soic_shift['direction']} {soic_shift['from_period']}->{soic_shift['to_period']} "
        f"(qty={soic_shift['shift_qty']:.4f}); "
        f"COWOS month shift={cowos_shift['direction']} {cowos_shift['from_period']}->{cowos_shift['to_period']} "
        f"(qty={cowos_shift['shift_qty']:.4f}); "
        f"IVR month shift={ivr_shift['direction']} {ivr_shift['from_period']}->{ivr_shift['to_period']} "
        f"(qty={ivr_shift['shift_qty']:.4f})."
    )

    sample_cols = [
        "row_id",
        "quarter_code",
        "week_code",
        "demand_date",
        "soic_out_week",
        "actual_soic_out_week_sunday",
        "sim_soic_out_week_sunday",
        "soic_out_date",
        "sim_soic_out_date",
        "soic_out_month",
        "sim_soic_out_month",
        "cowos_out_week",
        "actual_cowos_out_week_sunday",
        "sim_cowos_out_week_sunday",
        "cowos_out_date",
        "sim_cowos_out_date",
        "cowos_out_month",
        "sim_cowos_out_month",
        "ivr_out_week",
        "actual_ivr_out_week_sunday",
        "sim_ivr_out_week_sunday",
        "ivr_out_date",
        "sim_ivr_out_date",
        "ivr_out_month",
        "sim_ivr_out_month",
        "soic_wafer_qty",
        "interposer_qty",
        "ivr_wafer",
    ]
    sample_cols = [c for c in sample_cols if c in simulated_new.columns]
    row_sample = _df_to_records(simulated_new.loc[:, sample_cols], limit=200)

    return {
        "simulation_window_mode": simulation_window_mode,
        "simulation_window_basis": simulation_window_basis,
        "simulation_old_window_rows": int(len(old_window)),
        "simulation_new_window_rows": int(len(new_window)),
        "raw_month_shift_detected": raw_month_shift_detected,
        "timing_shift_detected": timing_shift_detected,
        "shift_direction": direction,
        "shift_start_week": shift_start_week,
        "shift_from_quarter": shift_from_quarter,
        "shift_to_quarter": shift_to_quarter,
        "shift_start_soic_out_month": soic_shift["from_period"],
        "shift_start_cowos_out_month": cowos_shift["from_period"],
        "shift_start_ivr_out_month": ivr_shift["from_period"],
        "soic_shift_from_month": soic_shift["from_period"],
        "soic_shift_to_month": soic_shift["to_period"],
        "cowos_shift_from_month": cowos_shift["from_period"],
        "cowos_shift_to_month": cowos_shift["to_period"],
        "ivr_shift_from_month": ivr_shift["from_period"],
        "ivr_shift_to_month": ivr_shift["to_period"],
        "soic_shift_direction": soic_shift["direction"],
        "cowos_shift_direction": cowos_shift["direction"],
        "ivr_shift_direction": ivr_shift["direction"],
        "soic_shift_qty": float(soic_shift["shift_qty"]),
        "cowos_shift_qty": float(cowos_shift["shift_qty"]),
        "ivr_shift_qty": float(ivr_shift["shift_qty"]),
        "ct_changed_stages": sorted(changed_stages),
        "ct_stage_delta_weeks": {k: float(v) for k, v in sorted(stage_delta_weeks.items())},
        "ct_impacts_soic": bool(soic_impacted),
        "ct_impacts_interposer": bool(interposer_impacted),
        "ct_impacts_ivr": bool(ivr_impacted),
        "ct_shift_weeks_soic": float(shift_weeks_soic),
        "ct_shift_weeks_interposer": float(shift_weeks_interposer),
        "ct_shift_weeks_ivr": float(shift_weeks_ivr),
        "ct_shift_soic_qty": float(soic_shift["shift_qty"]) if (timing_shift_detected and soic_impacted) else 0.0,
        "ct_shift_interposer_qty": (
            float(cowos_shift["shift_qty"]) if (timing_shift_detected and interposer_impacted) else 0.0
        ),
        "ct_shift_ivr_qty": float(ivr_shift["shift_qty"]) if (timing_shift_detected and ivr_impacted) else 0.0,
        "ct_stage_snapshot": stage_snapshot,
        "ct_sim_rows_sample": row_sample,
        "ct_soic_month_table": _df_to_records(soic_month_table),
        "ct_cowos_month_table": _df_to_records(cowos_month_table),
        "ct_ivr_month_table": _df_to_records(ivr_month_table),
        "ct_soic_quarter_table": _df_to_records(soic_quarter_table),
        "ct_cowos_quarter_table": _df_to_records(cowos_quarter_table),
        "ct_ivr_quarter_table": _df_to_records(ivr_quarter_table),
        "ct_formula_trace": formula_trace,
        "timing_notes": notes,
        # Internal payload for downstream decomposition logic (not serialized to evidence).
        "_ct_simulated_new_window_df": simulated_new,
    }
