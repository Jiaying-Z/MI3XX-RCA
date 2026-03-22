"""Rule-based scoring model for RCA driver attribution."""

from __future__ import annotations

from typing import Any

from .rca_config import RCAConfig
from .rca_signals import CT_STAGE_FIELD_MAP, YIELD_STAGE_FIELD_MAP, is_nan


def _is_material_pct(value: float, threshold: float) -> bool:
    return (not is_nan(value)) and abs(float(value)) >= threshold


def _is_stable_pct(value: float, threshold: float) -> bool:
    return (not is_nan(value)) and abs(float(value)) <= threshold


def _tracks(reference_pct: float, target_pct: float, tolerance: float) -> bool:
    if is_nan(reference_pct) or is_nan(target_pct):
        return False
    return abs(float(reference_pct) - float(target_pct)) <= tolerance


def _ct_stable(signals: dict[str, Any], threshold_weeks: float) -> bool:
    for stage in CT_STAGE_FIELD_MAP:
        delta = signals.get(f"ct_{stage}_delta_weeks", float("nan"))
        if is_nan(delta):
            continue
        if abs(delta) >= threshold_weeks:
            return False
    return True


def _qty_residual_material(signals: dict[str, Any], threshold: float) -> bool:
    demand_pct = signals.get("demand_delta_pct", float("nan"))
    soic_pct = signals.get("soic_qty_delta_pct", float("nan"))
    interposer_pct = signals.get("interposer_qty_delta_pct", float("nan"))

    residuals = []
    if not is_nan(demand_pct) and not is_nan(soic_pct):
        residuals.append(abs(soic_pct - demand_pct))
    if not is_nan(demand_pct) and not is_nan(interposer_pct):
        residuals.append(abs(interposer_pct - demand_pct))

    return any(r >= threshold for r in residuals)


def score_demand_driver(signals: dict[str, Any], timing: dict[str, Any], config: RCAConfig) -> float:
    """Score demand-driven explanation strength."""

    w = config.demand_score_weights

    demand_pct = signals.get("demand_delta_pct", float("nan"))
    old_demand = signals.get("old_demand", float("nan"))
    new_demand = signals.get("new_demand", float("nan"))
    soic_qty_pct = signals.get("soic_qty_delta_pct", float("nan"))
    interposer_qty_pct = signals.get("interposer_qty_delta_pct", float("nan"))
    soic_egu_pct = signals.get("soic_egu_delta_pct", float("nan"))
    cowos_egu_pct = signals.get("cowos_egu_delta_pct", float("nan"))
    soic_tracks_demand = bool(signals.get("soic_tracks_demand", False))
    interposer_tracks_demand = bool(signals.get("interposer_tracks_demand", False))
    demand_confirmed = bool(signals.get("demand_confirmed", False))
    ct_stable_all = bool(signals.get("ct_stable_all", False))

    score = 0.0
    structural_demand_change = (
        (not is_nan(old_demand))
        and (not is_nan(new_demand))
        and ((old_demand == 0 and new_demand != 0) or (old_demand != 0 and new_demand == 0))
    )

    if _is_material_pct(demand_pct, config.flag_threshold_pct) or structural_demand_change:
        score += w["material_demand_delta"]

    if soic_tracks_demand or _tracks(demand_pct, soic_qty_pct, config.pattern_tolerance_pct):
        score += w["soic_tracks_demand"]

    if interposer_tracks_demand or _tracks(demand_pct, interposer_qty_pct, config.pattern_tolerance_pct):
        score += w["interposer_tracks_demand"]

    if _is_stable_pct(soic_egu_pct, config.egu_stable_threshold_pct):
        score += w["soic_egu_stable"]

    if _is_stable_pct(cowos_egu_pct, config.egu_stable_threshold_pct):
        score += w["cowos_egu_stable"]

    if demand_confirmed:
        score += w.get("demand_confirmed_bonus", 0.0)

    if bool(timing.get("timing_shift_detected")) and (
        (not ct_stable_all) or (not _ct_stable(signals, config.ct_change_threshold_weeks))
    ):
        score = min(score, 0.45)

    return max(0.0, min(1.0, float(score)))


def score_yield_stage_drivers(
    signals: dict[str, Any],
    timing: dict[str, Any],
    config: RCAConfig,
) -> dict[str, float]:
    """Score all yield stages and return per-stage scores."""

    shared_weights = config.yield_shared_stage_weights
    soic_weights = config.yield_soic_stage_weights
    interposer_weights = config.yield_interposer_stage_weights

    soic_egu_pct = signals.get("soic_egu_delta_pct", float("nan"))
    cowos_egu_pct = signals.get("cowos_egu_delta_pct", float("nan"))
    demand_pct = signals.get("demand_delta_pct", float("nan"))
    soic_qty_pct = signals.get("soic_qty_delta_pct", float("nan"))
    interposer_qty_pct = signals.get("interposer_qty_delta_pct", float("nan"))

    soic_egu_changed = _is_material_pct(soic_egu_pct, config.egu_change_threshold_pct)
    cowos_egu_changed = _is_material_pct(cowos_egu_pct, config.egu_change_threshold_pct)
    soic_egu_stable = _is_stable_pct(soic_egu_pct, config.egu_stable_threshold_pct)
    cowos_egu_stable = _is_stable_pct(cowos_egu_pct, config.egu_stable_threshold_pct)

    demand_stable = _is_stable_pct(demand_pct, config.demand_stable_threshold_pct)
    ct_stable = _ct_stable(signals, config.ct_change_threshold_weeks)
    residual_material = _qty_residual_material(signals, config.qty_material_change_threshold_pct)

    soic_qty_material = _is_material_pct(soic_qty_pct, config.qty_material_change_threshold_pct)
    interposer_qty_material = _is_material_pct(interposer_qty_pct, config.qty_material_change_threshold_pct)

    scores: dict[str, float] = {}
    for stage in YIELD_STAGE_FIELD_MAP:
        stage_delta = signals.get(f"yield_{stage}_delta_pct", float("nan"))
        stage_changed = _is_material_pct(stage_delta, config.stage_yield_change_threshold_pct)

        score = 0.0
        if stage in {"board", "tmp", "ast", "os", "cow"}:
            if stage_changed:
                score += shared_weights["stage_changed"]
            if soic_egu_changed:
                score += shared_weights["soic_egu_changed"]
            if cowos_egu_changed:
                score += shared_weights["cowos_egu_changed"]
            if residual_material:
                score += shared_weights["qty_residual_material"]
            if ct_stable:
                score += shared_weights["ct_stable"]

        elif stage == "interposer":
            if stage_changed:
                score += interposer_weights["stage_changed"]
            if cowos_egu_changed:
                score += interposer_weights["cowos_egu_changed"]
            if soic_egu_stable:
                score += interposer_weights["soic_egu_stable"]
            if interposer_qty_material:
                score += interposer_weights["interposer_qty_material"]
            if demand_stable:
                score += interposer_weights["demand_stable"]

        elif stage == "soic":
            if stage_changed:
                score += soic_weights["stage_changed"]
            if soic_egu_changed:
                score += soic_weights["soic_egu_changed"]
            if cowos_egu_stable:
                score += soic_weights["cowos_egu_stable"]
            if soic_qty_material:
                score += soic_weights["soic_qty_material"]
            if demand_stable:
                score += soic_weights["demand_stable"]

        scores[stage] = max(0.0, min(1.0, float(score)))

    return scores


def score_ct_stage_drivers(
    signals: dict[str, Any],
    timing: dict[str, Any],
    config: RCAConfig,
) -> dict[str, float]:
    """Score all CT stages and return per-stage scores."""

    w = config.ct_stage_weights

    soic_egu_stable = _is_stable_pct(signals.get("soic_egu_delta_pct", float("nan")), config.egu_stable_threshold_pct)
    cowos_egu_stable = _is_stable_pct(signals.get("cowos_egu_delta_pct", float("nan")), config.egu_stable_threshold_pct)
    demand_stable = _is_stable_pct(signals.get("demand_delta_pct", float("nan")), config.demand_stable_threshold_pct)

    scores: dict[str, float] = {}
    for stage in CT_STAGE_FIELD_MAP:
        delta_weeks = signals.get(f"ct_{stage}_delta_weeks", float("nan"))
        ct_changed = (not is_nan(delta_weeks)) and abs(float(delta_weeks)) >= config.ct_change_threshold_weeks

        score = 0.0
        if ct_changed:
            score += w["ct_changed"]
        if bool(timing.get("timing_shift_detected")):
            score += w["timing_shift"]
        if soic_egu_stable and cowos_egu_stable:
            score += w["egu_stable"]
        if demand_stable:
            score += w["demand_stable"]
        if bool(timing.get("adjacent_offset_exists")):
            score += w["adjacent_offset"]

        scores[stage] = max(0.0, min(1.0, float(score)))

    return scores


def rollup_driver_scores(
    demand_score: float,
    yield_stage_scores: dict[str, float],
    ct_stage_scores: dict[str, float],
) -> dict[str, Any]:
    """Roll up family and top-stage scores for downstream classification."""

    top_yield_stage = max(yield_stage_scores, key=lambda k: yield_stage_scores[k])
    top_ct_stage = max(ct_stage_scores, key=lambda k: ct_stage_scores[k])

    yield_score = float(yield_stage_scores[top_yield_stage])
    ct_score = float(ct_stage_scores[top_ct_stage])

    return {
        "demand_score": float(demand_score),
        "yield_score": yield_score,
        "ct_score": ct_score,
        "top_yield_stage": top_yield_stage,
        "top_ct_stage": top_ct_stage,
    }
