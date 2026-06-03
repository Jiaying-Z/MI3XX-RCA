"""In-memory demonstration for Phase 1 pipeline.

Run:
    python3 -m src.demo
"""

from __future__ import annotations

import pandas as pd

from .compare import compare_quarterly_demand
from .io_utils import build_ingestion_summary, print_ingestion_summary
from .summaries import (
    build_cowos_monthly_summary,
    build_quarterly_demand_summary,
    build_quarterly_pivot_display,
    build_soic_monthly_summary,
)
from .transforms import build_canonical_detail, standardize_report


def _sample_old_report() -> pd.DataFrame:
    """Create a small old-report sample with representative header variants."""

    return pd.DataFrame(
        [
            {
                "Qtr": 202601,
                "Mnth": 202601,
                "WK": 20260101,
                "WKSeq": 1,
                "Date": "2026-01-07",
                "Scenario": "Base",
                "PSF": "M1",
                "Product": "GPU-A",
                "GPU Demand": 100,
                "SoIC Wafer": 10,
                "SOIC Out Month": 202602,
                "Interposer Qty": 50,
                "CoWoS Out Month": 202603,
                "oS": 0.97,
                "CoW": 0.95,
            },
            {
                "Qtr": 202602,
                "Mnth": 202604,
                "WK": 20260401,
                "WKSeq": 14,
                "Date": "2026-04-02",
                "Scenario": "Base",
                "PSF": "M1",
                "Product": "GPU-A",
                "GPU Demand": 120,
                "SoIC Wafer": 12,
                "SOIC Out Month": 202604,
                "Interposer Qty": 60,
                "CoWoS Out Month": 202604,
                "oS": 0.97,
                "CoW": 0.95,
            },
            {
                "Qtr": 202601,
                "Mnth": 202602,
                "WK": 20260202,
                "WKSeq": 6,
                "Date": "2026-02-10",
                "Scenario": "Base",
                "PSF": "M2",
                "Product": "GPU-B",
                "GPU Demand": 200,
                "SoIC Wafer": 20,
                "SOIC Out Month": 202603,
                "Interposer Qty": 100,
                "CoWoS Out Month": 202603,
                "oS": 0.96,
                "CoW": 0.94,
            },
        ]
    )


def _sample_new_report() -> pd.DataFrame:
    """Create a small new-report sample with header variants and deltas."""

    return pd.DataFrame(
        [
            {
                " Qtr ": 202601,
                "Mnth": 202601,
                "WK": 20260101,
                "WKSeq": 1,
                "Date": "2026-01-07",
                "Scenario": "Base",
                "PSF": "M1",
                "Product": "GPU-A",
                "GPU Demand": 106,
                "SOIC Wafer": 11,
                "SoIC out Month": 202602,
                "Interposer Qty": 53,
                "CoWoS Out Month": 202603,
                "OS": 0.97,
                "CoW": 0.95,
            },
            {
                "Qtr": 202602,
                "Mnth": 202604,
                "WK": 20260401,
                "WKSeq": 14,
                "Date": "2026-04-02",
                "Scenario": "Base",
                "PSF": "M1",
                "Product": "GPU-A",
                "GPU Demand": 110,
                "SOIC Wafer": 10,
                "SoIC out Month": 202604,
                "Interposer Qty": 56,
                "CoWoS Out Month": 202604,
                "OS": 0.97,
                "CoW": 0.95,
            },
            {
                "Qtr": 202601,
                "Mnth": 202602,
                "WK": 20260202,
                "WKSeq": 6,
                "Date": "2026-02-10",
                "Scenario": "Base",
                "PSF": "M2",
                "Product": "GPU-B",
                "GPU Demand": 0,
                "SOIC Wafer": 0,
                "SoIC out Month": 202603,
                "Interposer Qty": 0,
                "CoWoS Out Month": 202603,
                "OS": 0.96,
                "CoW": 0.94,
            },
            {
                "Qtr": 202601,
                "Mnth": 202603,
                "WK": 20260303,
                "WKSeq": 9,
                "Date": "2026-03-17",
                "Scenario": "Base",
                "PSF": "M3",
                "Product": "GPU-C",
                "GPU Demand": 80,
                "SOIC Wafer": 8,
                "SoIC out Month": 202604,
                "Interposer Qty": 40,
                "CoWoS Out Month": 202604,
                "OS": 0.95,
                "CoW": 0.93,
            },
        ]
    )


def run_demo() -> None:
    """Execute an end-to-end in-memory Phase 1 pipeline demo."""

    old_raw = _sample_old_report()
    new_raw = _sample_new_report()

    old_std = standardize_report(old_raw, report_name="old_report", source_file="old_report.xlsx")
    new_std = standardize_report(new_raw, report_name="new_report", source_file="new_report.xlsx")

    print_ingestion_summary(build_ingestion_summary(old_std))
    print_ingestion_summary(build_ingestion_summary(new_std))

    detail = build_canonical_detail([old_std, new_std])

    soic_grouped, soic_pivot = build_soic_monthly_summary(detail)
    cowos_grouped, cowos_pivot = build_cowos_monthly_summary(detail)
    quarterly_grouped, _ = build_quarterly_demand_summary(detail)
    quarterly_pivot = build_quarterly_pivot_display(quarterly_grouped)

    old_quarterly = quarterly_grouped.loc[
        quarterly_grouped["report_name"] == "old_report",
        ["psf", "quarter_code", "product_demand"],
    ]
    new_quarterly = quarterly_grouped.loc[
        quarterly_grouped["report_name"] == "new_report",
        ["psf", "quarter_code", "product_demand"],
    ]
    comparison = compare_quarterly_demand(old_quarterly, new_quarterly, threshold=0.05)

    print("\nCanonical detail (head):")
    print(detail.head().to_string(index=False))

    print("\nSOIC monthly grouped:")
    print(soic_grouped.to_string(index=False))

    print("\nSOIC monthly pivot:")
    print(soic_pivot.to_string(index=False))

    print("\nCOWOS monthly grouped:")
    print(cowos_grouped.to_string(index=False))

    print("\nCOWOS monthly pivot:")
    print(cowos_pivot.to_string(index=False))

    print("\nQuarterly demand grouped:")
    print(quarterly_grouped.to_string(index=False))

    print("\nQuarterly demand pivot (with 2H'25 and CY26):")
    print(quarterly_pivot.to_string(index=False))

    print("\nQuarterly demand comparison:")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    run_demo()
