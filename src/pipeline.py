"""Reusable orchestration for Phase 1 pipeline execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from .compare import compare_quarterly_demand
from .config import DEFAULT_DELTA_THRESHOLD
from .io_utils import build_ingestion_summary
from .summaries import (
    build_cowos_monthly_summary,
    build_demand_monthly_summary,
    build_ivr_monthly_summary,
    build_quarterly_demand_summary,
    build_quarterly_pivot_display,
    build_soic_monthly_summary,
)
from .transforms import build_canonical_detail, standardize_report


@dataclass(frozen=True)
class Phase1PipelineResult:
    """Structured output bundle for Phase 1 processing."""

    canonical_detail: pd.DataFrame
    ingestion_summaries: list[dict[str, Any]]
    soic_grouped: pd.DataFrame
    soic_pivot: pd.DataFrame
    cowos_grouped: pd.DataFrame
    cowos_pivot: pd.DataFrame
    ivr_grouped: pd.DataFrame
    ivr_pivot: pd.DataFrame
    demand_monthly_grouped: pd.DataFrame
    demand_monthly_pivot: pd.DataFrame
    quarterly_grouped: pd.DataFrame
    quarterly_pivot_display: pd.DataFrame
    comparison: pd.DataFrame


def run_phase1_pipeline(
    old_raw_df: pd.DataFrame,
    new_raw_df: pd.DataFrame,
    *,
    old_report_name: str = "old_report",
    new_report_name: str = "new_report",
    old_source_file: str = "old_report.xlsx",
    new_source_file: str = "new_report.xlsx",
    threshold: float = DEFAULT_DELTA_THRESHOLD,
    load_timestamp: pd.Timestamp | None = None,
) -> Phase1PipelineResult:
    """Run full Phase 1 standardize + summarize + compare workflow.

    This function intentionally does not perform root-cause reasoning and does
    not recompute business formulas. It treats uploaded numeric values as
    source-of-truth.
    """

    old_std = standardize_report(
        old_raw_df,
        report_name=old_report_name,
        source_file=old_source_file,
        load_timestamp=load_timestamp,
    )
    new_std = standardize_report(
        new_raw_df,
        report_name=new_report_name,
        source_file=new_source_file,
        load_timestamp=load_timestamp,
    )

    detail = build_canonical_detail([old_std, new_std])

    soic_grouped, soic_pivot = build_soic_monthly_summary(detail)
    cowos_grouped, cowos_pivot = build_cowos_monthly_summary(detail)
    ivr_grouped, ivr_pivot = build_ivr_monthly_summary(detail)
    demand_monthly_grouped, demand_monthly_pivot = build_demand_monthly_summary(detail)
    quarterly_grouped, _ = build_quarterly_demand_summary(detail)
    quarterly_pivot_display = build_quarterly_pivot_display(quarterly_grouped)

    old_quarterly = quarterly_grouped.loc[
        quarterly_grouped["report_name"] == old_report_name,
        ["psf", "quarter_code", "product_demand"],
    ]
    new_quarterly = quarterly_grouped.loc[
        quarterly_grouped["report_name"] == new_report_name,
        ["psf", "quarter_code", "product_demand"],
    ]

    comparison = compare_quarterly_demand(
        old_quarterly_df=old_quarterly,
        new_quarterly_df=new_quarterly,
        threshold=threshold,
    )

    return Phase1PipelineResult(
        canonical_detail=detail,
        ingestion_summaries=[build_ingestion_summary(old_std), build_ingestion_summary(new_std)],
        soic_grouped=soic_grouped,
        soic_pivot=soic_pivot,
        cowos_grouped=cowos_grouped,
        cowos_pivot=cowos_pivot,
        ivr_grouped=ivr_grouped,
        ivr_pivot=ivr_pivot,
        demand_monthly_grouped=demand_monthly_grouped,
        demand_monthly_pivot=demand_monthly_pivot,
        quarterly_grouped=quarterly_grouped,
        quarterly_pivot_display=quarterly_pivot_display,
        comparison=comparison,
    )
