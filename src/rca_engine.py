"""Top-level orchestration for rule-based Phase 2 RCA."""

from __future__ import annotations

import json
import math
from typing import Any

import pandas as pd

from .rca_config import RCAConfig
from .rca_contribution import apply_pure_demand_override, quantify_total_contributions
from .rca_ct import compare_ct_fields, detect_ct_shift
from .rca_explain import build_explanation
from .rca_extract import (
    extract_case_detail,
    get_flagged_cases,
    resolve_report_pair,
    validate_rca_inputs,
)
from .rca_rules import (
    assign_primary_secondary_by_contribution,
    classify_driver_family,
    detect_ct_driver,
    detect_demand_driver,
    detect_yield_driver,
)
from .rca_signals import compute_all_signals
from .rca_types import RCACaseKey, RCAResult
from .rca_yield import compare_weekly_yields


def _serialize_distribution(dist: dict[int, float]) -> str:
    return json.dumps({str(k): v for k, v in sorted(dist.items())}, sort_keys=True)


def _serialize_json(value: Any) -> str:
    """Serialize arbitrary evidence payload into JSON string."""

    return json.dumps(value, default=str, sort_keys=False)


def _round_half_away_from_zero(value: float) -> int:
    """Round to nearest integer using half-away-from-zero behavior."""

    v = float(value)
    if v >= 0:
        return int(math.floor(v + 0.5))
    return int(math.ceil(v - 0.5))


def _serialize_whole_number_map(dist: dict[int, float]) -> str:
    """Serialize map values as whole numbers (no decimals)."""

    rounded = {str(k): _round_half_away_from_zero(v) for k, v in sorted(dist.items())}
    return json.dumps(rounded, sort_keys=True)


def _build_output_month_delta_map(
    old_df: pd.DataFrame,
    new_df: pd.DataFrame,
    month_col: str,
    qty_col: str,
) -> dict[int, float]:
    """Build new-old delta map by output month for one qty column."""

    if month_col not in old_df.columns or month_col not in new_df.columns:
        return {}
    if qty_col not in old_df.columns or qty_col not in new_df.columns:
        return {}

    old_work = old_df.loc[:, [month_col, qty_col]].copy()
    new_work = new_df.loc[:, [month_col, qty_col]].copy()
    old_work[month_col] = pd.to_numeric(old_work[month_col], errors="coerce")
    new_work[month_col] = pd.to_numeric(new_work[month_col], errors="coerce")
    old_work[qty_col] = pd.to_numeric(old_work[qty_col], errors="coerce")
    new_work[qty_col] = pd.to_numeric(new_work[qty_col], errors="coerce")
    old_work = old_work.dropna(subset=[month_col, qty_col])
    new_work = new_work.dropna(subset=[month_col, qty_col])

    old_grp = old_work.groupby(month_col, dropna=False)[qty_col].sum(min_count=1).rename("old")
    new_grp = new_work.groupby(month_col, dropna=False)[qty_col].sum(min_count=1).rename("new")
    merged = pd.concat([old_grp, new_grp], axis=1).fillna(0.0)
    delta = merged["new"] - merged["old"]

    out: dict[int, float] = {}
    for month_code, value in delta.sort_index().items():
        month_num = pd.to_numeric(pd.Series([month_code]), errors="coerce").iloc[0]
        if pd.isna(month_num):
            continue
        out[int(month_num)] = float(value)
    return out


def _month_to_quarter_code(month_code: int) -> int:
    year = int(month_code) // 100
    month = int(month_code) % 100
    quarter = (month - 1) // 3 + 1
    return year * 100 + quarter


def _rollup_output_month_to_quarter(month_map: dict[int, float]) -> dict[int, float]:
    """Roll up month delta map into YYYYQQ quarter delta map."""

    out: dict[int, float] = {}
    for month_code, value in month_map.items():
        quarter_code = _month_to_quarter_code(int(month_code))
        out[quarter_code] = out.get(quarter_code, 0.0) + float(value)
    return dict(sorted(out.items()))


def _top_impact_quarter(quarter_map: dict[int, float]) -> int | None:
    if not quarter_map:
        return None
    return int(max(quarter_map, key=lambda k: abs(float(quarter_map[k]))))


def _build_conclusion(evidence: dict[str, Any]) -> str:
    family = str(evidence.get("final_driver_family"))
    primary = str(evidence.get("primary_driver_family"))
    stage = str(evidence.get("primary_driver_stage"))
    secondary = evidence.get("secondary_driver_family")
    shift_from = evidence.get("shift_from_quarter")
    shift_to = evidence.get("shift_to_quarter")

    if family == "Demand":
        if bool(evidence.get("pure_demand_override_applied", False)):
            return (
                "The quarter variance is pure demand-driven. CT fields are unchanged and weekly "
                "yield fields are unchanged; small residual differences are treated as round-up artifacts. "
                f"SOIC impact is reflected in output quarter {evidence.get('soic_top_impact_output_quarter')} "
                f"and Interposer impact in output quarter {evidence.get('cowos_top_impact_output_quarter')}."
            )
        return (
            "The quarter variance is demand-driven: demand, SOIC wafer qty, and "
            "interposer qty moved in-line within tolerance, with no material CT/yield change."
        )
    if family == "Yield":
        weeks = evidence.get("changed_yield_weeks", [])
        return (
            f"The quarter variance is primarily yield-driven at {stage}. "
            f"Detected weekly yield change(s) at week(s): {weeks}."
        )
    if family == "CycleTime":
        return (
            f"The quarter variance is primarily CT-driven at {stage}, with quantity re-bucketing "
            f"from {shift_from} to {shift_to}."
        )
    return (
        f"The case is mixed: primary={primary}({stage})"
        f"{f', secondary={secondary}' if secondary else ''}. "
        "Driver ranking is based on contribution magnitude on SOIC wafer and interposer quantities."
    )


def run_rca_for_case(
    detail_df: pd.DataFrame,
    comparison_row: pd.Series,
    old_report_name: str,
    new_report_name: str,
    config: RCAConfig,
) -> RCAResult:
    """Run deterministic rule-based RCA for one flagged case."""

    psf = str(comparison_row["psf"])
    quarter_code = int(comparison_row["quarter_code"])

    case_data = extract_case_detail(
        detail_df=detail_df,
        old_report_name=old_report_name,
        new_report_name=new_report_name,
        psf=psf,
        quarter_code=quarter_code,
    )

    signals = compute_all_signals(case_data["old_metrics"], case_data["new_metrics"], config=config)

    ct_compare = compare_ct_fields(case_data["old_metrics"], case_data["new_metrics"], config)
    ct_shift = detect_ct_shift(case_data, ct_compare, config)
    yield_info = compare_weekly_yields(case_data["old_current"], case_data["new_current"], config)

    demand_rule = detect_demand_driver(signals, ct_compare, yield_info, config)
    ct_rule = detect_ct_driver(ct_compare)
    yield_rule = detect_yield_driver(yield_info)
    classification = classify_driver_family(demand_rule, yield_rule, ct_rule)

    contribution = quantify_total_contributions(signals, ct_shift, config)
    pure_demand_override_applied = bool(demand_rule.get("is_pure_demand", False))
    if pure_demand_override_applied:
        contribution = apply_pure_demand_override(signals, contribution)
        # Hard override for pure demand cases.
        classification = {"detected_families": ["Demand"], "final_driver_family": "Demand"}
        ct_shift["timing_shift_detected"] = False
        ct_shift["shift_direction"] = "none"
        ct_shift["shift_from_quarter"] = None
        ct_shift["shift_to_quarter"] = None

    stage_hints = {
        "Demand": "demand",
        "Yield": yield_info.get("top_yield_stage") or "unknown",
        "CycleTime": ct_compare.get("top_ct_stage") or "unknown",
    }
    primary_secondary = assign_primary_secondary_by_contribution(
        classification=classification,
        contribution=contribution,
        stage_hints=stage_hints,
        config=config,
    )

    events: list[dict[str, Any]] = []
    events.extend(ct_compare.get("events", []))
    events.extend(yield_info.get("events", []))

    evidence: dict[str, Any] = {
        "report_old": old_report_name,
        "report_new": new_report_name,
        "psf": psf,
        "quarter_code": quarter_code,
    }
    evidence.update(signals)
    evidence.update(contribution)
    evidence.update(ct_shift)
    for key, default in [
        ("ct_stage_snapshot", []),
        ("ct_sim_rows_sample", []),
        ("ct_soic_month_table", []),
        ("ct_cowos_month_table", []),
        ("ct_soic_quarter_table", []),
        ("ct_cowos_quarter_table", []),
        ("ct_formula_trace", []),
        ("ct_stage_delta_weeks", {}),
    ]:
        evidence[f"{key}_json"] = _serialize_json(ct_shift.get(key, default))
        evidence.pop(key, None)

    evidence["ct_changed"] = bool(ct_compare.get("ct_changed", False))
    evidence["ct_unchanged_all"] = bool(demand_rule.get("no_ct_change", not evidence["ct_changed"]))
    evidence["yield_unchanged_all"] = bool(demand_rule.get("no_yield_change", not yield_info.get("yield_changed", False)))
    evidence["pure_demand_override_applied"] = pure_demand_override_applied
    evidence["changed_ct_fields"] = ct_compare.get("changed_ct_fields", [])
    evidence["changed_ct_stages"] = ct_compare.get("changed_ct_stages", [])
    evidence["changed_yield_fields"] = yield_info.get("changed_yield_fields", [])
    evidence["changed_yield_weeks"] = yield_info.get("changed_yield_weeks", [])
    evidence["top_ct_stage"] = ct_compare.get("top_ct_stage")
    evidence["top_yield_stage"] = yield_info.get("top_yield_stage")

    evidence["demand_rule_triggered"] = bool(demand_rule.get("is_demand", False))
    evidence["yield_rule_triggered"] = bool(yield_rule.get("is_yield", False))
    evidence["ct_rule_triggered"] = bool(ct_rule.get("is_ct", False))
    evidence["demand_alignment_match"] = bool(demand_rule.get("demand_alignment_match", False))
    evidence["demand_alignment_gap_soic"] = demand_rule.get("demand_alignment_gap_soic")
    evidence["demand_alignment_gap_interposer"] = demand_rule.get("demand_alignment_gap_interposer")
    evidence["detected_families"] = classification.get("detected_families", [])

    evidence["old_soic_out_month_distribution"] = _serialize_distribution(
        case_data["old_soic_out_month_distribution"]
    )
    evidence["new_soic_out_month_distribution"] = _serialize_distribution(
        case_data["new_soic_out_month_distribution"]
    )
    evidence["old_cowos_out_month_distribution"] = _serialize_distribution(
        case_data["old_cowos_out_month_distribution"]
    )
    evidence["new_cowos_out_month_distribution"] = _serialize_distribution(
        case_data["new_cowos_out_month_distribution"]
    )

    soic_output_month_delta_map = _build_output_month_delta_map(
        case_data["old_current"], case_data["new_current"], "soic_out_month", "soic_wafer_qty"
    )
    cowos_output_month_delta_map = _build_output_month_delta_map(
        case_data["old_current"], case_data["new_current"], "cowos_out_month", "interposer_qty"
    )
    soic_output_quarter_delta_map = _rollup_output_month_to_quarter(soic_output_month_delta_map)
    cowos_output_quarter_delta_map = _rollup_output_month_to_quarter(cowos_output_month_delta_map)

    evidence["soic_output_month_delta_map"] = _serialize_distribution(soic_output_month_delta_map)
    evidence["cowos_output_month_delta_map"] = _serialize_distribution(cowos_output_month_delta_map)
    evidence["soic_output_quarter_delta_map"] = _serialize_distribution(soic_output_quarter_delta_map)
    evidence["cowos_output_quarter_delta_map"] = _serialize_distribution(cowos_output_quarter_delta_map)

    if pure_demand_override_applied:
        # In pure-demand cases, output-month deltas directly represent demand impact landing.
        evidence["demand_soic_output_month_impact_map"] = _serialize_whole_number_map(soic_output_month_delta_map)
        evidence["demand_cowos_output_month_impact_map"] = _serialize_whole_number_map(cowos_output_month_delta_map)
        evidence["demand_soic_output_quarter_impact_map"] = _serialize_whole_number_map(soic_output_quarter_delta_map)
        evidence["demand_cowos_output_quarter_impact_map"] = _serialize_whole_number_map(cowos_output_quarter_delta_map)
    else:
        evidence["demand_soic_output_month_impact_map"] = _serialize_distribution({})
        evidence["demand_cowos_output_month_impact_map"] = _serialize_distribution({})
        evidence["demand_soic_output_quarter_impact_map"] = _serialize_distribution({})
        evidence["demand_cowos_output_quarter_impact_map"] = _serialize_distribution({})

    evidence["soic_top_impact_output_quarter"] = _top_impact_quarter(soic_output_quarter_delta_map)
    evidence["cowos_top_impact_output_quarter"] = _top_impact_quarter(cowos_output_quarter_delta_map)

    evidence["final_driver_family"] = classification["final_driver_family"]
    evidence["primary_driver_family"] = primary_secondary["primary_driver_family"]
    evidence["primary_driver_stage"] = primary_secondary["primary_driver_stage"]
    evidence["secondary_driver_family"] = primary_secondary["secondary_driver_family"]
    evidence["secondary_driver_stage"] = primary_secondary["secondary_driver_stage"]
    evidence["confidence"] = primary_secondary["confidence"]
    evidence["contribution_rank"] = primary_secondary["contribution_rank"]
    evidence.update(primary_secondary["family_contribution_magnitude"])

    evidence["conclusion"] = _build_conclusion(evidence)
    evidence["events_json"] = json.dumps(events, default=str)

    explanation = build_explanation(psf=psf, quarter_code=quarter_code, evidence=evidence)
    evidence["explanation"] = explanation

    case_key = RCACaseKey(psf=psf, quarter_code=quarter_code)
    return RCAResult(
        case_key=case_key,
        evidence=evidence,
        primary_driver_family=evidence["primary_driver_family"],
        primary_driver_stage=evidence["primary_driver_stage"],
        secondary_driver_family=evidence["secondary_driver_family"],
        secondary_driver_stage=evidence["secondary_driver_stage"],
        confidence=evidence["confidence"],
        explanation=explanation,
        scores=None,
        events=events,
        contribution=contribution,
    )


def run_rca_tables_for_all_flagged_cases(
    detail_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    old_report_name: str | None = None,
    new_report_name: str | None = None,
    config: RCAConfig | None = None,
) -> dict[str, pd.DataFrame]:
    """Run RCA and return summary/event/contribution/evidence tables."""

    cfg = config or RCAConfig()
    validate_rca_inputs(detail_df, comparison_df)
    resolved_old, resolved_new = resolve_report_pair(detail_df, old_report_name, new_report_name)

    cases = get_flagged_cases(comparison_df, cfg)
    summary_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    contribution_rows: list[dict[str, Any]] = []
    evidence_rows: list[dict[str, Any]] = []

    for _, case_row in cases.iterrows():
        result = run_rca_for_case(
            detail_df=detail_df,
            comparison_row=case_row,
            old_report_name=resolved_old,
            new_report_name=resolved_new,
            config=cfg,
        )
        evidence = result.evidence
        evidence_rows.append(evidence)
        summary_rows.append(
            {
                "report_old": evidence["report_old"],
                "report_new": evidence["report_new"],
                "psf": evidence["psf"],
                "quarter_code": evidence["quarter_code"],
                "final_driver_family": evidence["final_driver_family"],
                "primary_driver_family": evidence["primary_driver_family"],
                "primary_driver_stage": evidence["primary_driver_stage"],
                "secondary_driver_family": evidence["secondary_driver_family"],
                "secondary_driver_stage": evidence["secondary_driver_stage"],
                "conclusion": evidence["conclusion"],
            }
        )
        contribution_rows.append(
            {
                "psf": evidence["psf"],
                "quarter_code": evidence["quarter_code"],
                "demand_contribution_soic_qty": evidence["demand_contribution_soic_qty"],
                "demand_contribution_interposer_qty": evidence["demand_contribution_interposer_qty"],
                "yield_contribution_soic_qty": evidence["yield_contribution_soic_qty"],
                "yield_contribution_interposer_qty": evidence["yield_contribution_interposer_qty"],
                "ct_shift_soic_qty": evidence["ct_shift_soic_qty"],
                "ct_shift_interposer_qty": evidence["ct_shift_interposer_qty"],
                "shift_start_week": evidence["shift_start_week"],
                "soic_shift_from_month": evidence["soic_shift_from_month"],
                "soic_shift_to_month": evidence["soic_shift_to_month"],
                "cowos_shift_from_month": evidence["cowos_shift_from_month"],
                "cowos_shift_to_month": evidence["cowos_shift_to_month"],
                "shift_from_quarter": evidence["shift_from_quarter"],
                "shift_to_quarter": evidence["shift_to_quarter"],
                "shift_direction": evidence["shift_direction"],
                "demand_soic_output_month_impact_map": evidence["demand_soic_output_month_impact_map"],
                "demand_cowos_output_month_impact_map": evidence["demand_cowos_output_month_impact_map"],
                "demand_soic_output_quarter_impact_map": evidence["demand_soic_output_quarter_impact_map"],
                "demand_cowos_output_quarter_impact_map": evidence["demand_cowos_output_quarter_impact_map"],
                "soic_top_impact_output_quarter": evidence["soic_top_impact_output_quarter"],
                "cowos_top_impact_output_quarter": evidence["cowos_top_impact_output_quarter"],
            }
        )
        for event in result.events or []:
            event_rows.append(
                {
                    "psf": evidence["psf"],
                    "quarter_code": evidence["quarter_code"],
                    **event,
                }
            )

    return {
        "summary": pd.DataFrame(summary_rows),
        "events": pd.DataFrame(event_rows),
        "contribution": pd.DataFrame(contribution_rows),
        "evidence": pd.DataFrame(evidence_rows),
    }


def run_rca_for_all_flagged_cases(
    detail_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    old_report_name: str | None = None,
    new_report_name: str | None = None,
    config: RCAConfig | None = None,
) -> pd.DataFrame:
    """Run RCA and return the evidence table (compatibility entrypoint)."""

    tables = run_rca_tables_for_all_flagged_cases(
        detail_df=detail_df,
        comparison_df=comparison_df,
        old_report_name=old_report_name,
        new_report_name=new_report_name,
        config=config,
    )
    out = tables["evidence"]
    if out.empty:
        return out

    preferred_cols = [
        "report_old",
        "report_new",
        "psf",
        "quarter_code",
        "old_demand",
        "new_demand",
        "demand_delta_pct",
        "old_soic_wafer_qty",
        "new_soic_wafer_qty",
        "soic_qty_delta_pct",
        "old_interposer_qty",
        "new_interposer_qty",
        "interposer_qty_delta_pct",
        "old_soic_egu",
        "new_soic_egu",
        "soic_egu_delta_pct",
        "old_cowos_egu",
        "new_cowos_egu",
        "cowos_egu_delta_pct",
        "changed_ct_fields",
        "ct_changed_stages",
        "ct_stage_delta_weeks_json",
        "ct_impacts_soic",
        "ct_impacts_interposer",
        "ct_shift_weeks_soic",
        "ct_shift_weeks_interposer",
        "changed_yield_fields",
        "changed_yield_weeks",
        "timing_shift_detected",
        "shift_direction",
        "soic_shift_from_month",
        "soic_shift_to_month",
        "cowos_shift_from_month",
        "cowos_shift_to_month",
        "demand_soic_output_month_impact_map",
        "demand_cowos_output_month_impact_map",
        "demand_soic_output_quarter_impact_map",
        "demand_cowos_output_quarter_impact_map",
        "soic_top_impact_output_quarter",
        "cowos_top_impact_output_quarter",
        "ct_stage_snapshot_json",
        "ct_sim_rows_sample_json",
        "ct_soic_month_table_json",
        "ct_cowos_month_table_json",
        "ct_soic_quarter_table_json",
        "ct_cowos_quarter_table_json",
        "ct_formula_trace_json",
        "shift_start_week",
        "shift_from_quarter",
        "shift_to_quarter",
        "ct_unchanged_all",
        "yield_unchanged_all",
        "pure_demand_override_applied",
        "demand_contribution_soic_qty",
        "demand_contribution_interposer_qty",
        "yield_contribution_soic_qty",
        "yield_contribution_interposer_qty",
        "ct_shift_soic_qty",
        "ct_shift_interposer_qty",
        "final_driver_family",
        "primary_driver_family",
        "primary_driver_stage",
        "secondary_driver_family",
        "secondary_driver_stage",
        "confidence",
        "conclusion",
        "explanation",
    ]
    existing_first = [c for c in preferred_cols if c in out.columns]
    remaining = [c for c in out.columns if c not in existing_first]
    return out.loc[:, existing_first + remaining]
