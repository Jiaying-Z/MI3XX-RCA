"""Contribution quantification helpers for deterministic RCA."""

from __future__ import annotations

from typing import Any

from .rca_config import RCAConfig
from .rca_signals import is_effective_zero_demand_change, is_nan, safe_abs_delta


def _safe_ratio(numerator: float, denominator: float) -> float:
    if is_nan(numerator) or is_nan(denominator):
        return float("nan")
    den = float(denominator)
    if den == 0:
        return float("nan")
    return float(numerator) / den


def _signed_shift(magnitude: float, total_delta: float) -> float:
    if is_nan(magnitude) or is_nan(total_delta):
        return 0.0
    mag = abs(float(magnitude))
    if mag == 0:
        return 0.0
    sign = 1.0 if float(total_delta) >= 0 else -1.0
    return sign * mag


def _to_int_quarter(value: Any) -> int | None:
    try:
        if value is None:
            return None
        q = int(float(value))
        return q if q > 0 else None
    except (TypeError, ValueError):
        return None


def _to_float_or_none(value: Any) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if is_nan(v):
        return None
    return v


def _lookup_soic_decomp_row(
    ct_shift: dict[str, Any],
) -> tuple[dict[str, Any] | None, int | None, str | None]:
    case_quarter = _to_int_quarter(ct_shift.get("_case_quarter_code"))
    if case_quarter is None:
        return None, None, "missing_case_quarter_code"

    records = ct_shift.get("_decomp_soic_quarter_table")
    if not isinstance(records, list):
        return None, case_quarter, "missing_decomp_soic_quarter_table"

    for item in records:
        if not isinstance(item, dict):
            continue
        output_quarter = _to_int_quarter(item.get("output_quarter"))
        if output_quarter == case_quarter:
            return item, case_quarter, None

    return None, case_quarter, "matching_output_quarter_not_found"


def _lookup_cowos_decomp_row(
    ct_shift: dict[str, Any],
) -> tuple[dict[str, Any] | None, int | None, str | None]:
    case_quarter = _to_int_quarter(ct_shift.get("_case_quarter_code"))
    if case_quarter is None:
        return None, None, "missing_case_quarter_code"

    records = ct_shift.get("_decomp_cowos_quarter_table")
    if not isinstance(records, list):
        return None, case_quarter, "missing_decomp_cowos_quarter_table"

    for item in records:
        if not isinstance(item, dict):
            continue
        output_quarter = _to_int_quarter(item.get("output_quarter"))
        if output_quarter == case_quarter:
            return item, case_quarter, None

    return None, case_quarter, "matching_output_quarter_not_found"


def _lookup_ivr_decomp_row(
    ct_shift: dict[str, Any],
) -> tuple[dict[str, Any] | None, int | None, str | None]:
    case_quarter = _to_int_quarter(ct_shift.get("_case_quarter_code"))
    if case_quarter is None:
        return None, None, "missing_case_quarter_code"

    records = ct_shift.get("_decomp_ivr_quarter_table")
    if not isinstance(records, list):
        return None, case_quarter, "missing_decomp_ivr_quarter_table"

    for item in records:
        if not isinstance(item, dict):
            continue
        output_quarter = _to_int_quarter(item.get("output_quarter"))
        if output_quarter == case_quarter:
            return item, case_quarter, None

    return None, case_quarter, "matching_output_quarter_not_found"


def quantify_demand_contribution(signals: dict[str, Any]) -> dict[str, float]:
    """Estimate demand-only quantity impact using old conversion baselines."""

    old_demand = float(signals.get("old_demand", float("nan")))
    new_demand = float(signals.get("new_demand", float("nan")))
    old_soic = float(signals.get("old_soic_wafer_qty", float("nan")))
    new_soic = float(signals.get("new_soic_wafer_qty", float("nan")))
    old_interposer = float(signals.get("old_interposer_qty", float("nan")))
    new_interposer = float(signals.get("new_interposer_qty", float("nan")))
    old_ivr_wafer = float(signals.get("old_ivr_wafer", float("nan")))
    new_ivr_wafer = float(signals.get("new_ivr_wafer", float("nan")))

    if is_nan(old_demand) or is_nan(new_demand):
        return {
            "expected_new_soic_qty_demand_only": float("nan"),
            "expected_new_interposer_qty_demand_only": float("nan"),
            "expected_new_ivr_wafer_demand_only": float("nan"),
            "demand_contribution_soic_qty": float("nan"),
            "demand_contribution_interposer_qty": float("nan"),
            "demand_contribution_ivr_wafer": float("nan"),
        }

    soic_per_demand_old = _safe_ratio(old_soic, old_demand)
    interposer_per_demand_old = _safe_ratio(old_interposer, old_demand)
    ivr_per_demand_old = _safe_ratio(old_ivr_wafer, old_demand)

    if not is_nan(soic_per_demand_old):
        expected_soic_new = float(new_demand) * float(soic_per_demand_old)
    else:
        expected_soic_new = float(new_soic) if not is_nan(new_soic) else float("nan")

    if not is_nan(interposer_per_demand_old):
        expected_interposer_new = float(new_demand) * float(interposer_per_demand_old)
    else:
        expected_interposer_new = float(new_interposer) if not is_nan(new_interposer) else float("nan")
    if not is_nan(ivr_per_demand_old):
        expected_ivr_wafer_new = float(new_demand) * float(ivr_per_demand_old)
    else:
        expected_ivr_wafer_new = float(new_ivr_wafer) if not is_nan(new_ivr_wafer) else float("nan")

    return {
        "expected_new_soic_qty_demand_only": expected_soic_new,
        "expected_new_interposer_qty_demand_only": expected_interposer_new,
        "expected_new_ivr_wafer_demand_only": expected_ivr_wafer_new,
        "demand_contribution_soic_qty": safe_abs_delta(old_soic, expected_soic_new),
        "demand_contribution_interposer_qty": safe_abs_delta(old_interposer, expected_interposer_new),
        "demand_contribution_ivr_wafer": safe_abs_delta(old_ivr_wafer, expected_ivr_wafer_new),
    }


def quantify_total_contributions(
    signals: dict[str, Any],
    ct_shift: dict[str, Any],
    config: RCAConfig,
) -> dict[str, Any]:
    """Quantify demand/yield/CT contributions on SOIC and Interposer quantities."""

    old_soic = float(signals.get("old_soic_wafer_qty", float("nan")))
    new_soic = float(signals.get("new_soic_wafer_qty", float("nan")))
    old_interposer = float(signals.get("old_interposer_qty", float("nan")))
    new_interposer = float(signals.get("new_interposer_qty", float("nan")))
    old_ivr_wafer = float(signals.get("old_ivr_wafer", float("nan")))
    new_ivr_wafer = float(signals.get("new_ivr_wafer", float("nan")))

    total_soic_delta = safe_abs_delta(old_soic, new_soic)
    total_interposer_delta = safe_abs_delta(old_interposer, new_interposer)
    total_ivr_delta = safe_abs_delta(old_ivr_wafer, new_ivr_wafer)

    demand = quantify_demand_contribution(signals)

    raw_ct_soic = float(ct_shift.get("ct_shift_soic_qty", 0.0))
    raw_ct_interposer = float(ct_shift.get("ct_shift_interposer_qty", 0.0))
    raw_ct_ivr = float(ct_shift.get("ct_shift_ivr_qty", 0.0))
    ct_soic = _signed_shift(raw_ct_soic, total_soic_delta)
    ct_interposer = _signed_shift(raw_ct_interposer, total_interposer_delta)
    ct_ivr = _signed_shift(raw_ct_ivr, total_ivr_delta)

    legacy_yield_soic = (
        float(total_soic_delta)
        - float(demand.get("demand_contribution_soic_qty", 0.0))
        - float(ct_soic)
    )
    legacy_yield_interposer = (
        float(total_interposer_delta)
        - float(demand.get("demand_contribution_interposer_qty", 0.0))
        - float(ct_interposer)
    )
    legacy_yield_ivr = (
        float(total_ivr_delta)
        - float(demand.get("demand_contribution_ivr_wafer", 0.0))
        - float(ct_ivr)
    )

    if abs(legacy_yield_soic) < config.minor_contribution_threshold_qty:
        legacy_yield_soic = 0.0
    if abs(legacy_yield_interposer) < config.minor_contribution_threshold_qty:
        legacy_yield_interposer = 0.0
    if abs(legacy_yield_ivr) < config.minor_contribution_threshold_qty:
        legacy_yield_ivr = 0.0

    demand_contribution_soic = float(demand.get("demand_contribution_soic_qty", 0.0))
    ct_shift_soic = float(ct_soic)
    yield_contribution_soic = float(legacy_yield_soic)
    demand_contribution_interposer = float(demand.get("demand_contribution_interposer_qty", 0.0))
    ct_shift_interposer = float(ct_interposer)
    yield_contribution_interposer = float(legacy_yield_interposer)
    demand_contribution_ivr = float(demand.get("demand_contribution_ivr_wafer", 0.0))
    ct_shift_ivr = float(ct_ivr)
    yield_contribution_ivr = float(legacy_yield_ivr)

    requested_mode = str(getattr(config, "contribution_source_mode", "legacy_ratio_residual") or "").strip().lower()
    if requested_mode not in {"legacy_ratio_residual", "decomp_soic_quarter"}:
        requested_mode = "legacy_ratio_residual"

    source_mode_effective = "legacy_ratio_residual"
    source_quarter = _to_int_quarter(ct_shift.get("_case_quarter_code"))
    case_quarter_basis = str(ct_shift.get("_case_quarter_basis", "") or "").strip().lower()
    source_fallback_used = False
    source_fallback_reason = ""
    if requested_mode == "decomp_soic_quarter":
        row, source_quarter, miss_reason = _lookup_soic_decomp_row(ct_shift)
        if row is not None:
            d = _to_float_or_none(row.get("demand_driven_qty"))
            c = _to_float_or_none(row.get("ct_driven_qty"))
            y = _to_float_or_none(row.get("yield_driven_qty"))
            if d is not None and c is not None and y is not None:
                demand_contribution_soic = float(d)
                ct_shift_soic = float(c)
                yield_contribution_soic = float(y)
                source_mode_effective = "decomp_soic_quarter"
            else:
                source_fallback_used = True
                source_fallback_reason = "decomp_row_missing_numeric_fields"
        else:
            source_fallback_used = True
            source_fallback_reason = str(miss_reason or "decomp_row_unavailable")

        # Interposer contribution fields can use COWOS output-quarter decomposition.
        cowos_records = ct_shift.get("_decomp_cowos_quarter_table")
        has_cowos_decomp = isinstance(cowos_records, list) and len(cowos_records) > 0
        if has_cowos_decomp:
            cowos_row, _, cowos_miss_reason = _lookup_cowos_decomp_row(ct_shift)
            if cowos_row is not None:
                d_i = _to_float_or_none(cowos_row.get("demand_driven_qty"))
                c_i = _to_float_or_none(cowos_row.get("ct_driven_qty"))
                y_i = _to_float_or_none(cowos_row.get("yield_driven_qty"))
                if d_i is not None and c_i is not None and y_i is not None:
                    demand_contribution_interposer = float(d_i)
                    ct_shift_interposer = float(c_i)
                    yield_contribution_interposer = float(y_i)
                else:
                    source_fallback_used = True
                    if not source_fallback_reason:
                        source_fallback_reason = "cowos_decomp_row_missing_numeric_fields"
            else:
                source_fallback_used = True
                if not source_fallback_reason:
                    source_fallback_reason = str(cowos_miss_reason or "cowos_decomp_row_unavailable")
        elif case_quarter_basis == "cowos_output_quarter":
            source_fallback_used = True
            if not source_fallback_reason:
                source_fallback_reason = "missing_decomp_cowos_quarter_table"

        # IVR contribution fields can use IVR output-quarter decomposition.
        ivr_records = ct_shift.get("_decomp_ivr_quarter_table")
        has_ivr_decomp = isinstance(ivr_records, list) and len(ivr_records) > 0
        if has_ivr_decomp:
            ivr_row, _, ivr_miss_reason = _lookup_ivr_decomp_row(ct_shift)
            if ivr_row is not None:
                d_v = _to_float_or_none(ivr_row.get("demand_driven_qty"))
                c_v = _to_float_or_none(ivr_row.get("ct_driven_qty"))
                y_v = _to_float_or_none(ivr_row.get("yield_driven_qty"))
                if d_v is not None and c_v is not None and y_v is not None:
                    demand_contribution_ivr = float(d_v)
                    ct_shift_ivr = float(c_v)
                    yield_contribution_ivr = float(y_v)
                else:
                    source_fallback_used = True
                    if not source_fallback_reason:
                        source_fallback_reason = "ivr_decomp_row_missing_numeric_fields"
            else:
                source_fallback_used = True
                if not source_fallback_reason:
                    source_fallback_reason = str(ivr_miss_reason or "ivr_decomp_row_unavailable")
        elif case_quarter_basis == "ivr_output_quarter":
            source_fallback_used = True
            if not source_fallback_reason:
                source_fallback_reason = "missing_decomp_ivr_quarter_table"

    demand_zero_gate_applied = is_effective_zero_demand_change(
        signals,
        epsilon_pct=float(getattr(config, "demand_zero_epsilon_pct", 1e-9)),
    )
    if demand_zero_gate_applied:
        # Under zero demand change, re-attribute residual demand contribution
        # back into yield so Demand cannot be selected from simulation noise.
        demand_soic = 0.0 if is_nan(demand_contribution_soic) else float(demand_contribution_soic)
        demand_interposer = 0.0 if is_nan(demand_contribution_interposer) else float(demand_contribution_interposer)
        demand_ivr = 0.0 if is_nan(demand_contribution_ivr) else float(demand_contribution_ivr)
        yield_contribution_soic = float(yield_contribution_soic) + demand_soic
        yield_contribution_interposer = float(yield_contribution_interposer) + demand_interposer
        yield_contribution_ivr = float(yield_contribution_ivr) + demand_ivr
        demand_contribution_soic = 0.0
        demand_contribution_interposer = 0.0
        demand_contribution_ivr = 0.0

    return {
        "total_soic_qty_delta": float(total_soic_delta),
        "total_interposer_qty_delta": float(total_interposer_delta),
        "total_ivr_wafer_delta": float(total_ivr_delta),
        "expected_new_soic_qty_demand_only": float(demand["expected_new_soic_qty_demand_only"]),
        "expected_new_interposer_qty_demand_only": float(demand["expected_new_interposer_qty_demand_only"]),
        "expected_new_ivr_wafer_demand_only": float(demand["expected_new_ivr_wafer_demand_only"]),
        "demand_contribution_soic_qty": float(demand_contribution_soic),
        "demand_contribution_interposer_qty": float(demand_contribution_interposer),
        "demand_contribution_ivr_wafer": float(demand_contribution_ivr),
        "ct_shift_soic_qty": float(ct_shift_soic),
        "ct_shift_interposer_qty": float(ct_shift_interposer),
        "ct_shift_ivr_qty": float(ct_shift_ivr),
        "yield_contribution_soic_qty": float(yield_contribution_soic),
        "yield_contribution_interposer_qty": float(yield_contribution_interposer),
        "yield_contribution_ivr_wafer": float(yield_contribution_ivr),
        "contribution_source_mode_requested": requested_mode,
        "contribution_source_mode_effective": source_mode_effective,
        "contribution_source_quarter": source_quarter,
        "contribution_source_fallback_used": bool(source_fallback_used),
        "contribution_source_fallback_reason": source_fallback_reason,
        "demand_zero_gate_applied": bool(demand_zero_gate_applied),
    }


def apply_pure_demand_override(
    signals: dict[str, Any],
    contribution: dict[str, float],
) -> dict[str, float]:
    """Force contribution split for pure demand-driven cases.

    Business rule:
    - If CT and weekly yields are unchanged, small residual differences are
      treated as round-up artifacts from staged calculations.
    - Entire quantity delta is attributed to demand.
    """

    out = dict(contribution)
    old_soic = float(signals.get("old_soic_wafer_qty", float("nan")))
    new_soic = float(signals.get("new_soic_wafer_qty", float("nan")))
    old_interposer = float(signals.get("old_interposer_qty", float("nan")))
    new_interposer = float(signals.get("new_interposer_qty", float("nan")))
    old_ivr_wafer = float(signals.get("old_ivr_wafer", float("nan")))
    new_ivr_wafer = float(signals.get("new_ivr_wafer", float("nan")))

    total_soic_delta = float(out.get("total_soic_qty_delta", safe_abs_delta(old_soic, new_soic)))
    total_interposer_delta = float(
        out.get("total_interposer_qty_delta", safe_abs_delta(old_interposer, new_interposer))
    )
    total_ivr_delta = float(out.get("total_ivr_wafer_delta", safe_abs_delta(old_ivr_wafer, new_ivr_wafer)))

    out["demand_contribution_soic_qty"] = float(total_soic_delta)
    out["demand_contribution_interposer_qty"] = float(total_interposer_delta)
    out["demand_contribution_ivr_wafer"] = float(total_ivr_delta)
    out["yield_contribution_soic_qty"] = 0.0
    out["yield_contribution_interposer_qty"] = 0.0
    out["yield_contribution_ivr_wafer"] = 0.0
    out["ct_shift_soic_qty"] = 0.0
    out["ct_shift_interposer_qty"] = 0.0
    out["ct_shift_ivr_qty"] = 0.0
    return out
