"""Deterministic explanation rendering for rule-based RCA outputs."""

from __future__ import annotations

from typing import Any

from .rca_signals import is_nan


def _fmt_pct(value: float) -> str:
    if is_nan(value):
        return "NA"
    return f"{float(value) * 100:.2f}%"


def _fmt_num(value: float) -> str:
    if is_nan(value):
        return "NA"
    return f"{float(value):.2f}"


def _fmt_list(value: Any) -> str:
    if value is None:
        return "None"
    if isinstance(value, list):
        if not value:
            return "None"
        return ", ".join(str(x) for x in value)
    return str(value)


def build_explanation(
    psf: str,
    quarter_code: int,
    evidence: dict[str, Any],
    classification: dict[str, Any] | None = None,
    rollup_scores: dict[str, Any] | None = None,
    yield_stage_scores: dict[str, float] | None = None,
    ct_stage_scores: dict[str, float] | None = None,
) -> str:
    """Build deterministic RCA explanation from rule evidence.

    Unused score-related arguments are retained for backward compatibility.
    """

    primary_family = str(evidence.get("primary_driver_family", "Unknown"))
    primary_stage = str(evidence.get("primary_driver_stage", "unknown"))
    secondary_family = evidence.get("secondary_driver_family")
    secondary_stage = evidence.get("secondary_driver_stage")

    lines: list[str] = [
        f"Product: {psf}",
        f"Quarter: {quarter_code}",
        f"Primary driver: {primary_family}",
        f"Primary stage: {primary_stage}",
        f"Secondary driver: {secondary_family or 'None'}",
        f"Secondary stage: {secondary_stage or 'None'}",
        "",
        "Evidence:",
        (
            f"- Demand delta: {_fmt_pct(evidence.get('demand_delta_pct', float('nan')))}; "
            f"SOIC qty delta: {_fmt_pct(evidence.get('soic_qty_delta_pct', float('nan')))}; "
            f"Interposer qty delta: {_fmt_pct(evidence.get('interposer_qty_delta_pct', float('nan')))}."
        ),
        (
            f"- SOIC EGU delta: {_fmt_pct(evidence.get('soic_egu_delta_pct', float('nan')))}; "
            f"COWOS EGU delta: {_fmt_pct(evidence.get('cowos_egu_delta_pct', float('nan')))}."
        ),
        (
            f"- Changed CT fields: {_fmt_list(evidence.get('changed_ct_fields'))}; "
            f"Changed yield fields: {_fmt_list(evidence.get('changed_yield_fields'))}; "
            f"Changed yield weeks: {_fmt_list(evidence.get('changed_yield_weeks'))}."
        ),
        (
            f"- SOIC month shift: {evidence.get('soic_shift_from_month')} -> "
            f"{evidence.get('soic_shift_to_month')} ({evidence.get('soic_shift_direction')}); "
            f"COWOS month shift: {evidence.get('cowos_shift_from_month')} -> "
            f"{evidence.get('cowos_shift_to_month')} ({evidence.get('cowos_shift_direction')})."
        ),
        (
            f"- Contribution (SOIC): demand={_fmt_num(evidence.get('demand_contribution_soic_qty', float('nan')))}, "
            f"yield={_fmt_num(evidence.get('yield_contribution_soic_qty', float('nan')))}, "
            f"CT-shift={_fmt_num(evidence.get('ct_shift_soic_qty', float('nan')))}."
        ),
        (
            f"- Contribution (Interposer): demand={_fmt_num(evidence.get('demand_contribution_interposer_qty', float('nan')))}, "
            f"yield={_fmt_num(evidence.get('yield_contribution_interposer_qty', float('nan')))}, "
            f"CT-shift={_fmt_num(evidence.get('ct_shift_interposer_qty', float('nan')))}."
        ),
        (
            "- Demand context is calendar-based (quarter_code/month_code/week_code); "
            "impact landing is output-month-based (soic_out_month for SOIC, "
            "cowos_out_month for Interposer)."
        ),
    ]

    if bool(evidence.get("pure_demand_override_applied", False)):
        lines.append(
            "- Pure demand override applied: CT and weekly yields are unchanged; "
            "small residual differences are treated as round-up artifacts."
        )

    if bool(evidence.get("timing_shift_detected")):
        lines.append(
            (
                f"- CT timing shift detected: {evidence.get('shift_direction')} "
                f"({evidence.get('shift_from_quarter')} -> {evidence.get('shift_to_quarter')})."
            )
        )
    else:
        lines.append("- No CT timing-shift root-cause evidence detected.")

    lines.extend(
        [
            "",
            "Conclusion:",
            str(evidence.get("conclusion", "Rule-based RCA conclusion unavailable.")),
        ]
    )
    return "\n".join(lines)
