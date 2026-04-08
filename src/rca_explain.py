"""Deterministic explanation rendering for rule-based RCA outputs."""

from __future__ import annotations

import json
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


def _fmt_formula_trace(value: Any) -> str:
    if value is None:
        return "None"
    if isinstance(value, list):
        return "; ".join(str(x) for x in value) if value else "None"
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return "None"
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return "; ".join(str(x) for x in parsed) if parsed else "None"
        except Exception:
            return text
        return text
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
    case_basis = str(evidence.get("case_quarter_basis", ""))
    is_soic_focus = case_basis == "soic_output_quarter"
    is_cowos_focus = case_basis == "cowos_output_quarter"

    lines: list[str] = [
        f"Product: {psf}",
        f"Quarter: {quarter_code}",
        f"Primary driver: {primary_family}",
        f"Primary stage: {primary_stage}",
        f"Secondary driver: {secondary_family or 'None'}",
        f"Secondary stage: {secondary_stage or 'None'}",
        "",
        "Evidence:",
    ]

    if is_soic_focus:
        lines.extend(
            [
                (
                    f"- Demand delta: {_fmt_pct(evidence.get('demand_delta_pct', float('nan')))}; "
                    f"SOIC qty delta: {_fmt_pct(evidence.get('soic_qty_delta_pct', float('nan')))}."
                ),
                (
                    f"- SOIC EGU delta: {_fmt_pct(evidence.get('soic_egu_delta_pct', float('nan')))}; "
                    f"COWOS EGU delta: {_fmt_pct(evidence.get('cowos_egu_delta_pct', float('nan')))}."
                ),
                (
                    f"- Changed CT fields: {_fmt_list(evidence.get('changed_ct_fields'))}; "
                    f"Changed CT stages: {_fmt_list(evidence.get('ct_changed_stages'))}; "
                    f"CT stage delta weeks: {_fmt_list(evidence.get('ct_stage_delta_weeks_json'))}; "
                    f"SOIC={evidence.get('ct_impacts_soic')}; "
                    f"Changed yield fields: {_fmt_list(evidence.get('changed_yield_fields'))}; "
                    f"Changed yield weeks: {_fmt_list(evidence.get('changed_yield_weeks'))}."
                ),
                (
                    f"- CT simulated shift weeks: "
                    f"SOIC={_fmt_num(evidence.get('ct_shift_weeks_soic', float('nan')))}."
                ),
                (
                    f"- SOIC month shift: {evidence.get('soic_shift_from_month')} -> "
                    f"{evidence.get('soic_shift_to_month')} ({evidence.get('soic_shift_direction')})."
                ),
                (
                    f"- Contribution (SOIC): "
                    f"demand={_fmt_num(evidence.get('demand_contribution_soic_qty', float('nan')))}, "
                    f"yield={_fmt_num(evidence.get('yield_contribution_soic_qty', float('nan')))}, "
                    f"CT-shift={_fmt_num(evidence.get('ct_shift_soic_qty', float('nan')))}."
                ),
            ]
        )
    elif is_cowos_focus:
        lines.extend(
            [
                (
                    f"- Demand delta: {_fmt_pct(evidence.get('demand_delta_pct', float('nan')))}; "
                    f"Interposer qty delta: {_fmt_pct(evidence.get('interposer_qty_delta_pct', float('nan')))}."
                ),
                (
                    f"- SOIC EGU delta: {_fmt_pct(evidence.get('soic_egu_delta_pct', float('nan')))}; "
                    f"COWOS EGU delta: {_fmt_pct(evidence.get('cowos_egu_delta_pct', float('nan')))}."
                ),
                (
                    f"- Changed CT fields: {_fmt_list(evidence.get('changed_ct_fields'))}; "
                    f"Changed CT stages: {_fmt_list(evidence.get('ct_changed_stages'))}; "
                    f"CT stage delta weeks: {_fmt_list(evidence.get('ct_stage_delta_weeks_json'))}; "
                    f"Interposer={evidence.get('ct_impacts_interposer')}; "
                    f"Changed yield fields: {_fmt_list(evidence.get('changed_yield_fields'))}; "
                    f"Changed yield weeks: {_fmt_list(evidence.get('changed_yield_weeks'))}."
                ),
                (
                    f"- CT simulated shift weeks: "
                    f"Interposer={_fmt_num(evidence.get('ct_shift_weeks_interposer', float('nan')))}."
                ),
                (
                    f"- COWOS month shift: {evidence.get('cowos_shift_from_month')} -> "
                    f"{evidence.get('cowos_shift_to_month')} ({evidence.get('cowos_shift_direction')})."
                ),
                (
                    f"- Contribution (Interposer): "
                    f"demand={_fmt_num(evidence.get('demand_contribution_interposer_qty', float('nan')))}, "
                    f"yield={_fmt_num(evidence.get('yield_contribution_interposer_qty', float('nan')))}, "
                    f"CT-shift={_fmt_num(evidence.get('ct_shift_interposer_qty', float('nan')))}."
                ),
            ]
        )
    else:
        lines.extend(
            [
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
                    f"Changed CT stages: {_fmt_list(evidence.get('ct_changed_stages'))}; "
                    f"CT stage delta weeks: {_fmt_list(evidence.get('ct_stage_delta_weeks_json'))}; "
                    f"CT impacts: SOIC={evidence.get('ct_impacts_soic')}, "
                    f"Interposer={evidence.get('ct_impacts_interposer')}; "
                    f"Changed yield fields: {_fmt_list(evidence.get('changed_yield_fields'))}; "
                    f"Changed yield weeks: {_fmt_list(evidence.get('changed_yield_weeks'))}."
                ),
                (
                    f"- CT simulated shift weeks: SOIC={_fmt_num(evidence.get('ct_shift_weeks_soic', float('nan')))}, "
                    f"Interposer={_fmt_num(evidence.get('ct_shift_weeks_interposer', float('nan')))}."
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
                (
                    f"- Top impacted output quarter: SOIC={evidence.get('soic_top_impact_output_quarter')}, "
                    f"Interposer={evidence.get('cowos_top_impact_output_quarter')}."
                ),
                (
                    f"- CT simulation formulas: {_fmt_formula_trace(evidence.get('ct_formula_trace_json'))}."
                ),
            ]
        )

    if bool(evidence.get("pure_demand_override_applied", False)):
        lines.append(
            "- Pure demand override applied: CT and weekly yields are unchanged; "
            "small residual differences are treated as round-up artifacts."
        )
        if is_soic_focus:
            lines.append(
                f"- Demand impact by SOIC output month: {evidence.get('demand_soic_output_month_impact_map')}."
            )
            lines.append(
                f"- Demand impact by SOIC output quarter: {evidence.get('demand_soic_output_quarter_impact_map')}."
            )
        elif is_cowos_focus:
            lines.append(
                f"- Demand impact by COWOS output month: {evidence.get('demand_cowos_output_month_impact_map')}."
            )
            lines.append(
                f"- Demand impact by COWOS output quarter: {evidence.get('demand_cowos_output_quarter_impact_map')}."
            )
        else:
            lines.append(
                f"- Demand impact by SOIC output month: {evidence.get('demand_soic_output_month_impact_map')}."
            )
            lines.append(
                f"- Demand impact by SOIC output quarter: {evidence.get('demand_soic_output_quarter_impact_map')}."
            )
            lines.append(
                f"- Demand impact by COWOS output month: {evidence.get('demand_cowos_output_month_impact_map')}."
            )
            lines.append(
                f"- Demand impact by COWOS output quarter: {evidence.get('demand_cowos_output_quarter_impact_map')}."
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
