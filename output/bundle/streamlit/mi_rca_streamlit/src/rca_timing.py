"""Timing-shift detection utilities for RCA."""

from __future__ import annotations

from typing import Any

from .rca_config import RCAConfig
from .rca_signals import is_nan


def _safe_delta(new_value: float, old_value: float) -> float:
    if is_nan(new_value) or is_nan(old_value):
        return float("nan")
    return float(new_value) - float(old_value)


def _distribution_overlap(old_dist: dict[int, float], new_dist: dict[int, float]) -> float:
    keys = set(old_dist) | set(new_dist)
    return float(sum(min(old_dist.get(k, 0.0), new_dist.get(k, 0.0)) for k in keys))


def _distribution_center(dist: dict[int, float]) -> float:
    if not dist:
        return float("nan")
    return float(sum(float(k) * float(v) for k, v in dist.items()))


def _fmt_float(value: float) -> str:
    if is_nan(value):
        return "NA"
    return f"{value:.2f}"


def detect_adjacent_quarter_offset(case_data: dict[str, Any], config: RCAConfig) -> dict[str, Any]:
    """Detect whether current-quarter variance is offset by adjacent quarters."""

    q = int(case_data["quarter_code"])
    prev_q = int(case_data["prev_quarter_code"])
    next_q = int(case_data["next_quarter_code"])

    old_curr = case_data["old_metrics"].get("product_demand", float("nan"))
    new_curr = case_data["new_metrics"].get("product_demand", float("nan"))
    old_prev = case_data["old_prev_metrics"].get("product_demand", float("nan"))
    new_prev = case_data["new_prev_metrics"].get("product_demand", float("nan"))
    old_next = case_data["old_next_metrics"].get("product_demand", float("nan"))
    new_next = case_data["new_next_metrics"].get("product_demand", float("nan"))

    delta_q = _safe_delta(new_curr, old_curr)
    delta_prev = _safe_delta(new_prev, old_prev)
    delta_next = _safe_delta(new_next, old_next)

    if is_nan(delta_q) or delta_q == 0:
        return {
            "adjacent_offset_exists": False,
            "matched_offset_ratio_quarter": 0.0,
            "shift_direction": "none",
            "shift_from_quarter": None,
            "shift_to_quarter": None,
            "quarter_offset_evidence": "Insufficient quarter deltas for offset matching.",
        }

    candidates: list[tuple[str, int, float, float]] = []
    for label, other_q, delta_other in (("prev", prev_q, delta_prev), ("next", next_q, delta_next)):
        if is_nan(delta_other) or delta_other == 0:
            continue

        if delta_q * delta_other >= 0:
            continue

        ratio = min(abs(delta_q), abs(delta_other)) / abs(delta_q)
        candidates.append((label, other_q, delta_other, ratio))

    if not candidates:
        return {
            "adjacent_offset_exists": False,
            "matched_offset_ratio_quarter": 0.0,
            "shift_direction": "none",
            "shift_from_quarter": None,
            "shift_to_quarter": None,
            "quarter_offset_evidence": "No opposite-sign adjacent quarter deltas found.",
        }

    best_label, best_q, best_delta, best_ratio = max(candidates, key=lambda x: x[3])
    matched = best_ratio >= (1.0 - config.timing_shift_match_threshold_pct)

    if not matched:
        return {
            "adjacent_offset_exists": False,
            "matched_offset_ratio_quarter": float(best_ratio),
            "shift_direction": "none",
            "shift_from_quarter": None,
            "shift_to_quarter": None,
            "quarter_offset_evidence": (
                f"Best adjacent offset ratio {best_ratio:.2f} below required "
                f"{1.0 - config.timing_shift_match_threshold_pct:.2f}."
            ),
        }

    if best_label == "prev":
        if delta_q < 0:
            direction = "earlier"
            shift_from_q, shift_to_q = q, best_q
        else:
            direction = "later"
            shift_from_q, shift_to_q = best_q, q
    else:
        if delta_q < 0:
            direction = "later"
            shift_from_q, shift_to_q = q, best_q
        else:
            direction = "earlier"
            shift_from_q, shift_to_q = best_q, q

    return {
        "adjacent_offset_exists": True,
        "matched_offset_ratio_quarter": float(best_ratio),
        "shift_direction": direction,
        "shift_from_quarter": shift_from_q,
        "shift_to_quarter": shift_to_q,
        "quarter_offset_evidence": (
            f"Quarter delta {delta_q:.2f} matched by {best_label} quarter delta {best_delta:.2f} "
            f"with ratio {best_ratio:.2f}."
        ),
    }


def detect_month_distribution_shift(
    old_soic_dist: dict[int, float],
    new_soic_dist: dict[int, float],
    old_cowos_dist: dict[int, float],
    new_cowos_dist: dict[int, float],
    config: RCAConfig,
) -> dict[str, Any]:
    """Detect output-month distribution shifts for SOIC and COWOS chains."""

    soic_center_old = _distribution_center(old_soic_dist)
    soic_center_new = _distribution_center(new_soic_dist)
    cowos_center_old = _distribution_center(old_cowos_dist)
    cowos_center_new = _distribution_center(new_cowos_dist)

    soic_center_delta = _safe_delta(soic_center_new, soic_center_old)
    cowos_center_delta = _safe_delta(cowos_center_new, cowos_center_old)

    soic_shift_strength = 1.0 - _distribution_overlap(old_soic_dist, new_soic_dist)
    cowos_shift_strength = 1.0 - _distribution_overlap(old_cowos_dist, new_cowos_dist)

    soic_detected = (
        (not is_nan(soic_center_delta) and abs(soic_center_delta) >= config.month_shift_center_threshold)
        or soic_shift_strength >= config.month_shift_overlap_threshold
    )
    cowos_detected = (
        (not is_nan(cowos_center_delta) and abs(cowos_center_delta) >= config.month_shift_center_threshold)
        or cowos_shift_strength >= config.month_shift_overlap_threshold
    )

    deltas = [x for x in [soic_center_delta, cowos_center_delta] if not is_nan(x)]
    avg_delta = float(sum(deltas) / len(deltas)) if deltas else 0.0
    if avg_delta > 0:
        direction = "later"
    elif avg_delta < 0:
        direction = "earlier"
    else:
        direction = "none"

    all_months = sorted(set(old_soic_dist) | set(new_soic_dist) | set(old_cowos_dist) | set(new_cowos_dist))
    shift_to_months = [
        m
        for m in all_months
        if (
            (new_soic_dist.get(m, 0.0) - old_soic_dist.get(m, 0.0))
            + (new_cowos_dist.get(m, 0.0) - old_cowos_dist.get(m, 0.0))
        )
        > config.timing_shift_match_threshold_pct
    ]
    shift_from_months = [
        m
        for m in all_months
        if (
            (new_soic_dist.get(m, 0.0) - old_soic_dist.get(m, 0.0))
            + (new_cowos_dist.get(m, 0.0) - old_cowos_dist.get(m, 0.0))
        )
        < -config.timing_shift_match_threshold_pct
    ]

    matched_offset_ratio_month = float(max(soic_shift_strength, cowos_shift_strength))

    return {
        "month_shift_detected": bool(soic_detected or cowos_detected),
        "month_shift_direction": direction,
        "shift_from_months": shift_from_months,
        "shift_to_months": shift_to_months,
        "matched_offset_ratio_month": matched_offset_ratio_month,
        "month_shift_evidence": (
            f"SOIC center delta={_fmt_float(soic_center_delta)}, "
            f"COWOS center delta={_fmt_float(cowos_center_delta)}, "
            f"SOIC shift={soic_shift_strength:.2f}, COWOS shift={cowos_shift_strength:.2f}"
        ),
    }


def detect_timing_shift(case_data: dict[str, Any], config: RCAConfig) -> dict[str, Any]:
    """Detect timing-shift evidence by combining quarter and month tests."""

    quarter_shift = detect_adjacent_quarter_offset(case_data, config)
    month_shift = detect_month_distribution_shift(
        case_data["old_soic_out_month_distribution"],
        case_data["new_soic_out_month_distribution"],
        case_data["old_cowos_out_month_distribution"],
        case_data["new_cowos_out_month_distribution"],
        config,
    )

    timing_shift_detected = bool(
        quarter_shift["adjacent_offset_exists"] or month_shift["month_shift_detected"]
    )

    direction = quarter_shift["shift_direction"]
    if direction == "none" and month_shift["month_shift_direction"] != "none":
        direction = month_shift["month_shift_direction"]

    return {
        "timing_shift_detected": timing_shift_detected,
        "shift_direction": direction,
        "shift_from_quarter": quarter_shift["shift_from_quarter"],
        "shift_to_quarter": quarter_shift["shift_to_quarter"],
        "adjacent_offset_exists": quarter_shift["adjacent_offset_exists"],
        "matched_offset_ratio_quarter": quarter_shift["matched_offset_ratio_quarter"],
        "matched_offset_ratio_month": month_shift["matched_offset_ratio_month"],
        "shift_from_months": month_shift["shift_from_months"],
        "shift_to_months": month_shift["shift_to_months"],
        "timing_evidence": (
            f"{quarter_shift['quarter_offset_evidence']} | {month_shift['month_shift_evidence']}"
        ),
    }
