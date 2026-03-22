"""Contribution quantification helpers for deterministic RCA."""

from __future__ import annotations

from typing import Any

from .rca_config import RCAConfig
from .rca_signals import is_nan, safe_abs_delta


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


def quantify_demand_contribution(signals: dict[str, Any]) -> dict[str, float]:
    """Estimate demand-only quantity impact using old conversion baselines."""

    old_demand = float(signals.get("old_demand", float("nan")))
    new_demand = float(signals.get("new_demand", float("nan")))
    old_soic = float(signals.get("old_soic_wafer_qty", float("nan")))
    new_soic = float(signals.get("new_soic_wafer_qty", float("nan")))
    old_interposer = float(signals.get("old_interposer_qty", float("nan")))
    new_interposer = float(signals.get("new_interposer_qty", float("nan")))

    if is_nan(old_demand) or is_nan(new_demand):
        return {
            "expected_new_soic_qty_demand_only": float("nan"),
            "expected_new_interposer_qty_demand_only": float("nan"),
            "demand_contribution_soic_qty": float("nan"),
            "demand_contribution_interposer_qty": float("nan"),
        }

    soic_per_demand_old = _safe_ratio(old_soic, old_demand)
    interposer_per_demand_old = _safe_ratio(old_interposer, old_demand)

    if not is_nan(soic_per_demand_old):
        expected_soic_new = float(new_demand) * float(soic_per_demand_old)
    else:
        expected_soic_new = float(new_soic) if not is_nan(new_soic) else float("nan")

    if not is_nan(interposer_per_demand_old):
        expected_interposer_new = float(new_demand) * float(interposer_per_demand_old)
    else:
        expected_interposer_new = float(new_interposer) if not is_nan(new_interposer) else float("nan")

    return {
        "expected_new_soic_qty_demand_only": expected_soic_new,
        "expected_new_interposer_qty_demand_only": expected_interposer_new,
        "demand_contribution_soic_qty": safe_abs_delta(old_soic, expected_soic_new),
        "demand_contribution_interposer_qty": safe_abs_delta(old_interposer, expected_interposer_new),
    }


def quantify_total_contributions(
    signals: dict[str, Any],
    ct_shift: dict[str, Any],
    config: RCAConfig,
) -> dict[str, float]:
    """Quantify demand/yield/CT contributions on SOIC and Interposer quantities."""

    old_soic = float(signals.get("old_soic_wafer_qty", float("nan")))
    new_soic = float(signals.get("new_soic_wafer_qty", float("nan")))
    old_interposer = float(signals.get("old_interposer_qty", float("nan")))
    new_interposer = float(signals.get("new_interposer_qty", float("nan")))

    total_soic_delta = safe_abs_delta(old_soic, new_soic)
    total_interposer_delta = safe_abs_delta(old_interposer, new_interposer)

    demand = quantify_demand_contribution(signals)

    raw_ct_soic = float(ct_shift.get("ct_shift_soic_qty", 0.0))
    raw_ct_interposer = float(ct_shift.get("ct_shift_interposer_qty", 0.0))
    ct_soic = _signed_shift(raw_ct_soic, total_soic_delta)
    ct_interposer = _signed_shift(raw_ct_interposer, total_interposer_delta)

    yield_soic = (
        float(total_soic_delta)
        - float(demand.get("demand_contribution_soic_qty", 0.0))
        - float(ct_soic)
    )
    yield_interposer = (
        float(total_interposer_delta)
        - float(demand.get("demand_contribution_interposer_qty", 0.0))
        - float(ct_interposer)
    )

    if abs(yield_soic) < config.minor_contribution_threshold_qty:
        yield_soic = 0.0
    if abs(yield_interposer) < config.minor_contribution_threshold_qty:
        yield_interposer = 0.0

    return {
        "total_soic_qty_delta": float(total_soic_delta),
        "total_interposer_qty_delta": float(total_interposer_delta),
        "expected_new_soic_qty_demand_only": float(demand["expected_new_soic_qty_demand_only"]),
        "expected_new_interposer_qty_demand_only": float(demand["expected_new_interposer_qty_demand_only"]),
        "demand_contribution_soic_qty": float(demand["demand_contribution_soic_qty"]),
        "demand_contribution_interposer_qty": float(demand["demand_contribution_interposer_qty"]),
        "ct_shift_soic_qty": float(ct_soic),
        "ct_shift_interposer_qty": float(ct_interposer),
        "yield_contribution_soic_qty": float(yield_soic),
        "yield_contribution_interposer_qty": float(yield_interposer),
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

    total_soic_delta = float(out.get("total_soic_qty_delta", safe_abs_delta(old_soic, new_soic)))
    total_interposer_delta = float(
        out.get("total_interposer_qty_delta", safe_abs_delta(old_interposer, new_interposer))
    )

    out["demand_contribution_soic_qty"] = float(total_soic_delta)
    out["demand_contribution_interposer_qty"] = float(total_interposer_delta)
    out["yield_contribution_soic_qty"] = 0.0
    out["yield_contribution_interposer_qty"] = 0.0
    out["ct_shift_soic_qty"] = 0.0
    out["ct_shift_interposer_qty"] = 0.0
    return out
