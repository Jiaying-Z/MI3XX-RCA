"""Deterministic rule engine for RCA driver-family classification."""

from __future__ import annotations

import math
from typing import Any

from .rca_config import RCAConfig
from .rca_signals import is_effective_zero_delta, is_nan


def _material_demand_change(signals: dict[str, Any], config: RCAConfig) -> bool:
    demand_pct = signals.get("demand_delta_pct", float("nan"))
    old_demand = signals.get("old_demand", float("nan"))
    new_demand = signals.get("new_demand", float("nan"))

    if (not is_nan(demand_pct)) and abs(float(demand_pct)) >= config.flag_threshold_pct:
        return True
    if is_nan(old_demand) or is_nan(new_demand):
        return False
    return (float(old_demand) == 0 and float(new_demand) != 0) or (
        float(old_demand) != 0 and float(new_demand) == 0
    )


def _pct_gap(a: float, b: float) -> float:
    if is_nan(a) or is_nan(b):
        return float("nan")
    return abs(float(a) - float(b))


def detect_demand_driver(
    signals: dict[str, Any],
    ct_info: dict[str, Any],
    yield_info: dict[str, Any],
    config: RCAConfig,
) -> dict[str, Any]:
    """Apply deterministic demand-driven rule set."""

    demand_pct = signals.get("demand_delta_pct", float("nan"))
    soic_pct = signals.get("soic_qty_delta_pct", float("nan"))
    interposer_pct = signals.get("interposer_qty_delta_pct", float("nan"))

    gap_soic = _pct_gap(demand_pct, soic_pct)
    gap_interposer = _pct_gap(demand_pct, interposer_pct)

    aligned = (
        (not is_nan(gap_soic))
        and (not is_nan(gap_interposer))
        and gap_soic <= config.demand_match_tolerance_pct
        and gap_interposer <= config.demand_match_tolerance_pct
    )
    no_ct_change = not bool(ct_info.get("ct_changed", False))
    no_yield_change = not bool(yield_info.get("yield_changed", False))
    demand_material = _material_demand_change(signals, config)

    is_demand = bool(demand_material and aligned)
    is_pure_demand = bool(is_demand and no_ct_change and no_yield_change)
    return {
        "is_demand": is_demand,
        "is_pure_demand": is_pure_demand,
        "demand_material": demand_material,
        "demand_alignment_match": aligned,
        "demand_alignment_gap_soic": gap_soic,
        "demand_alignment_gap_interposer": gap_interposer,
        "no_ct_change": no_ct_change,
        "no_yield_change": no_yield_change,
    }


def detect_ct_driver(ct_info: dict[str, Any]) -> dict[str, Any]:
    """CT driver is true only when CT snapshot fields changed."""

    return {"is_ct": bool(ct_info.get("ct_changed", False))}


def detect_yield_driver(yield_info: dict[str, Any]) -> dict[str, Any]:
    """Yield driver is true when material weekly yield events are detected."""

    return {"is_yield": bool(yield_info.get("yield_changed", False))}


def classify_driver_family(
    demand_rule: dict[str, Any],
    yield_rule: dict[str, Any],
    ct_rule: dict[str, Any],
) -> dict[str, Any]:
    """Classify final family as Demand/Yield/CycleTime/Mixed."""

    detected: list[str] = []
    if bool(demand_rule.get("is_demand", False)):
        detected.append("Demand")
    if bool(yield_rule.get("is_yield", False)):
        detected.append("Yield")
    if bool(ct_rule.get("is_ct", False)):
        detected.append("CycleTime")

    if not detected:
        # Fallback keeps behavior deterministic when case is flagged but drivers are weak.
        final = "Demand"
    elif len(detected) == 1:
        if detected[0] == "Demand" and not bool(demand_rule.get("is_pure_demand", False)):
            final = "Mixed"
        else:
            final = detected[0]
    else:
        final = "Mixed"

    return {
        "detected_families": detected,
        "final_driver_family": final,
    }


def _abs_or_zero(value: Any) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0.0
    if (not math.isfinite(num)) or is_nan(num):
        return 0.0
    return abs(num)


def _family_contribution_magnitudes(
    contribution: dict[str, Any],
    case_quarter_basis: str | None = None,
) -> dict[str, float]:
    basis = str(case_quarter_basis or "").strip().lower()
    if basis == "soic_output_quarter":
        return {
            "Demand": _abs_or_zero(contribution.get("demand_contribution_soic_qty", 0.0)),
            "Yield": _abs_or_zero(contribution.get("yield_contribution_soic_qty", 0.0)),
            "CycleTime": _abs_or_zero(contribution.get("ct_shift_soic_qty", 0.0)),
        }
    if basis == "cowos_output_quarter":
        return {
            "Demand": _abs_or_zero(contribution.get("demand_contribution_interposer_qty", 0.0)),
            "Yield": _abs_or_zero(contribution.get("yield_contribution_interposer_qty", 0.0)),
            "CycleTime": _abs_or_zero(contribution.get("ct_shift_interposer_qty", 0.0)),
        }
    if basis == "ivr_output_quarter":
        return {
            "Demand": _abs_or_zero(contribution.get("demand_contribution_ivr_wafer", 0.0)),
            "Yield": _abs_or_zero(contribution.get("yield_contribution_ivr_wafer", 0.0)),
            "CycleTime": _abs_or_zero(contribution.get("ct_shift_ivr_qty", 0.0)),
        }
    # Demand-quarter RCA remains SOIC-stream anchored for primary/secondary
    # family ranking; COWOS/IVR-specific bases handle their own streams above.
    return {
        "Demand": _abs_or_zero(contribution.get("demand_contribution_soic_qty", 0.0)),
        "Yield": _abs_or_zero(contribution.get("yield_contribution_soic_qty", 0.0)),
        "CycleTime": _abs_or_zero(contribution.get("ct_shift_soic_qty", 0.0)),
    }


def assign_primary_secondary_by_contribution(
    classification: dict[str, Any],
    contribution: dict[str, Any],
    stage_hints: dict[str, str | None],
    config: RCAConfig,
    case_quarter_basis: str | None = None,
    demand_delta_pct: float | None = None,
) -> dict[str, Any]:
    """Assign primary/secondary families and stages by contribution magnitude.

    Ranking is trigger-scoped:
    - SOIC trigger: use SOIC contribution magnitudes only.
    - COWOS trigger: use Interposer contribution magnitudes only.
    - Unknown basis: fallback to combined stream magnitudes.
    """

    detected = classification.get("detected_families", [])
    detected_families = [str(x) for x in detected] if isinstance(detected, list) else []
    detected_families = [fam for fam in detected_families if fam in {"Demand", "Yield", "CycleTime"}]
    final_family = str(classification.get("final_driver_family", "") or "")
    basis = str(case_quarter_basis or "").strip().lower()
    demand_zero_gate_applied = False
    if demand_delta_pct is not None:
        demand_zero_gate_applied = is_effective_zero_delta(
            demand_delta_pct,
            epsilon=float(getattr(config, "demand_zero_epsilon_pct", 1e-9)),
        )
    if demand_zero_gate_applied:
        detected_families = [fam for fam in detected_families if fam != "Demand"]
        if final_family == "Demand":
            final_family = "None"

    ranking_families = ["Yield", "CycleTime"] if demand_zero_gate_applied else ["Demand", "Yield", "CycleTime"]
    if final_family == "Mixed" and detected_families and basis != "soic_output_quarter":
        ranking_families = [fam for fam in ranking_families if fam in detected_families]

    magnitudes = _family_contribution_magnitudes(contribution, case_quarter_basis=case_quarter_basis)
    active = [(fam, magnitudes.get(fam, 0.0)) for fam in ranking_families]
    active.sort(key=lambda kv: kv[1], reverse=True)

    zero_epsilon = 1e-9
    eligible = [(fam, mag) for fam, mag in active if float(mag) > zero_epsilon]
    if not eligible:
        return {
            "primary_driver_family": "None",
            "primary_driver_stage": "None",
            "secondary_driver_family": "None",
            "secondary_driver_stage": "None",
            "contribution_rank": [],
            "confidence": "Low",
            "family_contribution_magnitude": magnitudes,
        }

    tol = float(config.mixed_tie_tolerance)
    if len(eligible) > 1 and abs(eligible[0][1] - eligible[1][1]) <= tol:
        precedence = {fam: i for i, fam in enumerate(config.tie_break_precedence)}
        eligible.sort(key=lambda kv: (-(kv[1]), precedence.get(kv[0], 99)))

    primary_family = eligible[0][0]
    secondary_family = eligible[1][0] if len(eligible) > 1 else "None"

    # When mixed rules detect multiple families but only one has measurable
    # quantity contribution, preserve the detected secondary family for RCA UX.
    if secondary_family == "None" and len(detected_families) >= 2 and not (
        final_family == "Mixed" and basis == "soic_output_quarter"
    ):
        for fam in detected_families:
            if demand_zero_gate_applied and fam == "Demand":
                continue
            if fam in {"Demand", "Yield", "CycleTime"} and fam != primary_family:
                secondary_family = fam
                break

    primary_stage = stage_hints.get(primary_family)
    secondary_stage = stage_hints.get(secondary_family) if secondary_family != "None" else "None"

    if not primary_stage:
        primary_stage = "demand" if primary_family == "Demand" else "unknown"
    if secondary_family == "None":
        secondary_stage = "None"
    elif not secondary_stage:
        secondary_stage = "demand" if secondary_family == "Demand" else "unknown"

    secondary_mag = 0.0
    for fam, mag in eligible:
        if fam == secondary_family:
            secondary_mag = float(mag)
            break

    gap = eligible[0][1] - secondary_mag
    if eligible[0][1] <= tol:
        confidence = "Low"
    elif gap > tol:
        confidence = "Medium"
    else:
        confidence = "Low"

    rank = [fam for fam, _ in eligible]
    if secondary_family != "None" and secondary_family not in rank:
        rank.append(secondary_family)

    return {
        "primary_driver_family": primary_family,
        "primary_driver_stage": primary_stage,
        "secondary_driver_family": secondary_family,
        "secondary_driver_stage": secondary_stage,
        "contribution_rank": rank,
        "confidence": confidence,
        "family_contribution_magnitude": magnitudes,
    }
