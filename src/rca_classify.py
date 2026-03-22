"""Driver-family and confidence classification for RCA."""

from __future__ import annotations

from typing import Any

from .rca_config import RCAConfig


def _family_stage(family: str, top_yield_stage: str, top_ct_stage: str) -> str:
    if family == "Yield":
        return top_yield_stage
    if family == "CycleTime":
        return top_ct_stage
    if family == "Demand":
        return "demand"
    return "mixed"


def compute_confidence(top_score: float, second_score: float) -> str:
    """Compute confidence label from top and second family scores."""

    gap = top_score - second_score
    if top_score >= 0.80 and gap >= 0.20:
        return "High"
    if top_score >= 0.60:
        return "Medium"
    return "Low"


def classify_driver_family(
    rollup_scores: dict[str, Any],
    config: RCAConfig,
    demand_confirmed: bool = False,
) -> dict[str, Any]:
    """Classify primary/secondary family and stage with Mixed support."""

    family_scores = {
        "Demand": float(rollup_scores["demand_score"]),
        "Yield": float(rollup_scores["yield_score"]),
        "CycleTime": float(rollup_scores["ct_score"]),
    }

    ranked = sorted(family_scores.items(), key=lambda kv: kv[1], reverse=True)
    top_family, top_score = ranked[0]
    second_family, second_score = ranked[1]

    top_stage = _family_stage(top_family, rollup_scores["top_yield_stage"], rollup_scores["top_ct_stage"])
    second_stage = _family_stage(
        second_family,
        rollup_scores["top_yield_stage"],
        rollup_scores["top_ct_stage"],
    )

    is_mixed = (
        top_score >= config.mixed_driver_min_score
        and second_score >= config.mixed_driver_min_score
        and abs(top_score - second_score) < config.dominant_driver_gap
    )

    # User rule: if demand/qty tracking matches and yield+CT are stable,
    # lock classification to Demand to avoid false Mixed attribution.
    if demand_confirmed:
        return {
            "final_driver_family": "Demand",
            "primary_driver_family": "Demand",
            "primary_driver_stage": "demand",
            "secondary_driver_family": None,
            "secondary_driver_stage": None,
            "confidence": compute_confidence(family_scores["Demand"], max(family_scores["Yield"], family_scores["CycleTime"])),
            "family_scores": family_scores,
            "demand_confirmed_override": True,
        }

    if is_mixed:
        final_family = "Mixed"
        primary_family = top_family
        secondary_family = second_family
        primary_stage = top_stage
        secondary_stage = second_stage
    else:
        final_family = top_family
        primary_family = top_family
        secondary_family = second_family if second_score >= config.mixed_driver_min_score else None
        primary_stage = top_stage
        secondary_stage = second_stage if second_score >= config.mixed_driver_min_score else None

    return {
        "final_driver_family": final_family,
        "primary_driver_family": primary_family,
        "primary_driver_stage": primary_stage,
        "secondary_driver_family": secondary_family,
        "secondary_driver_stage": secondary_stage,
        "confidence": compute_confidence(top_score, second_score),
        "family_scores": family_scores,
        "demand_confirmed_override": False,
    }
