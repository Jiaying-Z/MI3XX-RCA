"""Signal computation helpers for RCA evidence."""

from __future__ import annotations

import math
from typing import Any

from .rca_config import RCAConfig


YIELD_STAGE_FIELD_MAP: dict[str, str] = {
    "board": "yield_board",
    "tmp": "yield_tmp",
    "ast": "yield_ast",
    "os": "yield_os",
    "cow": "yield_cow",
    "interposer": "yield_interposer_bump",
    "soic": "yield_soic_aggregated",
    "substrate": "substrate_yield",
    "ivr": "yield_ivr",
}

CT_STAGE_FIELD_MAP: dict[str, str] = {
    "board": "ct_board_weeks",
    "tmp": "ct_tmp_weeks",
    "cowos": "ct_cowos_weeks",
    "cps_ubump": "ct_cps_ubump_weeks",
}


def is_nan(value: Any) -> bool:
    """Return True for null-like numeric values."""

    try:
        return bool(math.isnan(float(value)))
    except (TypeError, ValueError):
        return False


def safe_pct_delta(old_value: float, new_value: float) -> float:
    """Compute safe percentage delta with explicit zero-baseline handling."""

    if is_nan(old_value) or is_nan(new_value):
        return float("nan")

    old_f = float(old_value)
    new_f = float(new_value)

    if old_f == 0:
        if new_f == 0:
            return 0.0
        return float("nan")

    return (new_f - old_f) / old_f


def safe_abs_delta(old_value: float, new_value: float) -> float:
    """Compute absolute delta with null-safe behavior."""

    if is_nan(old_value) or is_nan(new_value):
        return float("nan")
    return float(new_value) - float(old_value)


def is_effective_zero_delta(value: Any, epsilon: float = 1e-9) -> bool:
    """Return True when a scalar delta is effectively zero within epsilon."""

    if is_nan(value):
        return False
    return abs(float(value)) <= max(float(epsilon), 0.0)


def is_effective_zero_demand_change(
    signals: dict[str, Any],
    *,
    epsilon_pct: float = 1e-9,
    epsilon_abs: float = 1e-9,
) -> bool:
    """Return True when demand change is effectively zero.

    Prefer percentage delta when available; fallback to absolute old/new diff
    to handle explicit 0->0 cases where percentage may be unavailable.
    """

    demand_delta_pct = signals.get("demand_delta_pct", float("nan"))
    if is_effective_zero_delta(demand_delta_pct, epsilon=epsilon_pct):
        return True

    old_demand = signals.get("old_demand", float("nan"))
    new_demand = signals.get("new_demand", float("nan"))
    if is_nan(old_demand) or is_nan(new_demand):
        return False
    return abs(float(new_demand) - float(old_demand)) <= max(float(epsilon_abs), 0.0)


def _is_material_pct(value: float, threshold: float) -> bool:
    return (not is_nan(value)) and abs(float(value)) >= threshold


def _tracks(reference_pct: float, target_pct: float, tolerance: float) -> bool:
    if is_nan(reference_pct) or is_nan(target_pct):
        return False
    return abs(float(reference_pct) - float(target_pct)) <= tolerance


def compute_demand_signals(old_metrics: dict[str, float], new_metrics: dict[str, float]) -> dict[str, float]:
    """Compute demand delta signals."""

    old_demand = old_metrics.get("product_demand", float("nan"))
    new_demand = new_metrics.get("product_demand", float("nan"))
    return {
        "old_demand": old_demand,
        "new_demand": new_demand,
        "demand_delta_abs": safe_abs_delta(old_demand, new_demand),
        "demand_delta_pct": safe_pct_delta(old_demand, new_demand),
    }


def compute_qty_signals(old_metrics: dict[str, float], new_metrics: dict[str, float]) -> dict[str, float]:
    """Compute quantity-chain delta signals."""

    fields = [
        "soic_wafer_qty",
        "interposer_qty",
        "ivr_qty",
        "ivr_wafer",
        "asic_required_qty",
        "tmp_required_qty",
        "cowos_required_qty",
        "soic_required_qty",
    ]
    out: dict[str, float] = {}

    for field in fields:
        old_value = old_metrics.get(field, float("nan"))
        new_value = new_metrics.get(field, float("nan"))

        out[f"old_{field}"] = old_value
        out[f"new_{field}"] = new_value
        out[f"{field}_delta_pct"] = safe_pct_delta(old_value, new_value)

    # Alias names used in output contract.
    out["soic_qty_delta_pct"] = out.get("soic_wafer_qty_delta_pct", float("nan"))
    out["interposer_qty_delta_pct"] = out.get("interposer_qty_delta_pct", float("nan"))
    out["ivr_wafer_delta_pct"] = out.get("ivr_wafer_delta_pct", float("nan"))
    return out


def compute_egu_signals(old_metrics: dict[str, float], new_metrics: dict[str, float]) -> dict[str, float]:
    """Compute EGU signals used as compressed yield-stack indicators."""

    old_soic_egu = old_metrics.get("soic_egu", float("nan"))
    new_soic_egu = new_metrics.get("soic_egu", float("nan"))
    old_cowos_egu = old_metrics.get("cowos_egu", float("nan"))
    new_cowos_egu = new_metrics.get("cowos_egu", float("nan"))

    return {
        "old_soic_egu": old_soic_egu,
        "new_soic_egu": new_soic_egu,
        "soic_egu_delta_pct": safe_pct_delta(old_soic_egu, new_soic_egu),
        "old_cowos_egu": old_cowos_egu,
        "new_cowos_egu": new_cowos_egu,
        "cowos_egu_delta_pct": safe_pct_delta(old_cowos_egu, new_cowos_egu),
    }


def compute_stage_yield_signals(old_metrics: dict[str, float], new_metrics: dict[str, float]) -> dict[str, float]:
    """Compute old/new/delta signals for all yield stages."""

    out: dict[str, float] = {}
    for stage, field in YIELD_STAGE_FIELD_MAP.items():
        old_value = old_metrics.get(field, float("nan"))
        new_value = new_metrics.get(field, float("nan"))

        out[f"{field}_old"] = old_value
        out[f"{field}_new"] = new_value
        out[f"{field}_delta_pct"] = safe_pct_delta(old_value, new_value)
        out[f"yield_{stage}_delta_pct"] = safe_pct_delta(old_value, new_value)

    return out


def compute_ct_signals(old_metrics: dict[str, float], new_metrics: dict[str, float]) -> dict[str, float]:
    """Compute old/new/delta signals for all CT stages."""

    out: dict[str, float] = {}
    for stage, field in CT_STAGE_FIELD_MAP.items():
        old_value = old_metrics.get(field, float("nan"))
        new_value = new_metrics.get(field, float("nan"))

        out[f"ct_{stage}_old"] = old_value
        out[f"ct_{stage}_new"] = new_value
        out[f"ct_{stage}_delta_weeks"] = safe_abs_delta(old_value, new_value)

    return out


def compute_demand_confirmation_signals(
    signals: dict[str, Any],
    config: RCAConfig,
) -> dict[str, bool]:
    """Build demand-confirmation evidence from existing RCA signals.

    Demand-confirmed means:
    - demand delta is material for the flagged case,
    - SOIC and Interposer qty deltas both track demand delta within tolerance,
    - all yield stages are stable,
    - all CT stages are stable.
    """

    demand_pct = float(signals.get("demand_delta_pct", float("nan")))
    soic_qty_pct = float(signals.get("soic_qty_delta_pct", float("nan")))
    interposer_qty_pct = float(signals.get("interposer_qty_delta_pct", float("nan")))
    old_demand = float(signals.get("old_demand", float("nan")))
    new_demand = float(signals.get("new_demand", float("nan")))

    demand_match_tol = (
        config.demand_match_tolerance_pct
        if hasattr(config, "demand_match_tolerance_pct")
        else config.pattern_tolerance_pct
    )
    soic_tracks = _tracks(demand_pct, soic_qty_pct, demand_match_tol)
    interposer_tracks = _tracks(demand_pct, interposer_qty_pct, demand_match_tol)
    demand_tracking_match = soic_tracks and interposer_tracks

    yield_deltas = [signals.get(f"yield_{stage}_delta_pct", float("nan")) for stage in YIELD_STAGE_FIELD_MAP]
    valid_yield_deltas = [float(x) for x in yield_deltas if not is_nan(x)]
    yield_stable_all = bool(valid_yield_deltas) and all(
        abs(x) <= config.yield_change_threshold_pct for x in valid_yield_deltas
    )

    ct_deltas = [signals.get(f"ct_{stage}_delta_weeks", float("nan")) for stage in CT_STAGE_FIELD_MAP]
    valid_ct_deltas = [float(x) for x in ct_deltas if not is_nan(x)]
    ct_stable_all = bool(valid_ct_deltas) and all(abs(x) < config.ct_change_threshold_weeks for x in valid_ct_deltas)

    structural_demand_change = (
        (not is_nan(old_demand))
        and (not is_nan(new_demand))
        and ((old_demand == 0 and new_demand != 0) or (old_demand != 0 and new_demand == 0))
    )
    demand_material_change = _is_material_pct(demand_pct, config.flag_threshold_pct) or structural_demand_change

    demand_confirmed = demand_material_change and demand_tracking_match and yield_stable_all and ct_stable_all

    return {
        "soic_tracks_demand": soic_tracks,
        "interposer_tracks_demand": interposer_tracks,
        "demand_tracking_match": demand_tracking_match,
        "yield_stable_all": yield_stable_all,
        "ct_stable_all": ct_stable_all,
        "demand_material_change": demand_material_change,
        "demand_confirmed": demand_confirmed,
    }


def compute_all_signals(
    old_metrics: dict[str, float],
    new_metrics: dict[str, float],
    config: RCAConfig | None = None,
) -> dict[str, Any]:
    """Compute all RCA evidence signals for one case."""

    cfg = config or RCAConfig()

    signals: dict[str, Any] = {}
    signals.update(compute_demand_signals(old_metrics, new_metrics))
    signals.update(compute_qty_signals(old_metrics, new_metrics))
    signals.update(compute_egu_signals(old_metrics, new_metrics))
    signals.update(compute_stage_yield_signals(old_metrics, new_metrics))
    signals.update(compute_ct_signals(old_metrics, new_metrics))
    signals.update(compute_demand_confirmation_signals(signals, cfg))
    return signals
