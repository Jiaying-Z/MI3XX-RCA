"""In-memory demo for Phase 2 RCA engine.

Run:
    python3 -m src.demo_rca
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .compare import compare_quarterly_demand
from .rca_config import RCAConfig
from .rca_engine import run_rca_for_all_flagged_cases


def _record(
    report_name: str,
    psf: str,
    quarter_code: int,
    product_demand: float,
    soic_wafer_qty: float,
    interposer_qty: float,
    soic_out_month: int,
    cowos_out_month: int,
    yield_board: float = 0.98,
    yield_tmp: float = 0.97,
    yield_ast: float = 0.96,
    yield_os: float = 0.95,
    yield_cow: float = 0.94,
    yield_interposer_bump: float = 0.93,
    yield_soic_aggregated: float = 0.92,
    yield_ubi: float = 0.99,
    yield_ft: float = 0.99,
    yield_slt: float = 0.99,
    yield_fuse_pack: float = 0.99,
    ct_board_weeks: float = 1.0,
    ct_tmp_weeks: float = 1.0,
    ct_cowos_weeks: float = 1.0,
    ct_cps_ubump_weeks: float = 1.0,
) -> dict[str, Any]:
    """Build one canonical detail row for RCA demo data."""

    soic_egu = product_demand / soic_wafer_qty if soic_wafer_qty else float("nan")
    cowos_egu = product_demand / interposer_qty if interposer_qty else float("nan")

    return {
        "report_name": report_name,
        "source_file": f"{report_name}.xlsx",
        "load_timestamp": "2026-03-18 00:00:00" if report_name == "old_report" else "2026-03-18 00:05:00",
        "quarter_code": quarter_code,
        "month_code": soic_out_month,
        "week_code": quarter_code * 100 + 1,
        "week_seq": 1,
        "demand_date": "2026-01-01",
        "scenario": "Base",
        "psf": psf,
        "product_name": psf,
        "product_demand": product_demand,
        "soic_wafer_qty": soic_wafer_qty,
        "soic_out_month": soic_out_month,
        "interposer_qty": interposer_qty,
        "cowos_out_month": cowos_out_month,
        "yield_interposer_bump": yield_interposer_bump,
        "yield_board": yield_board,
        "yield_tmp": yield_tmp,
        "yield_ast": yield_ast,
        "yield_os": yield_os,
        "yield_cow": yield_cow,
        "yield_soic_aggregated": yield_soic_aggregated,
        "yield_ubi": yield_ubi,
        "yield_ft": yield_ft,
        "yield_slt": yield_slt,
        "yield_fuse_pack": yield_fuse_pack,
        "ct_board_weeks": ct_board_weeks,
        "ct_tmp_weeks": ct_tmp_weeks,
        "ct_cowos_weeks": ct_cowos_weeks,
        "ct_cps_ubump_weeks": ct_cps_ubump_weeks,
        "soic_egu": soic_egu,
        "cowos_egu": cowos_egu,
        "asic_required_qty": product_demand * 1.02,
        "tmp_required_qty": product_demand * 1.03,
        "cowos_required_qty": product_demand * 1.04,
        "soic_required_qty": product_demand * 1.05,
        "slice_per_wafer": 1.0,
        "soic_ndpw": 1.0,
        "interposer_ndpw": 1.0,
    }


def _build_demo_detail() -> pd.DataFrame:
    """Create canonical-detail demo data covering all RCA families."""

    rows: list[dict[str, Any]] = []

    # 1) Demand-driven case (DEMAND_A).
    rows.append(_record("old_report", "DEMAND_A", 202602, 100, 10, 5, 202604, 202604))
    rows.append(_record("new_report", "DEMAND_A", 202602, 120, 12, 6, 202604, 202604))

    # 2) Yield-SOIC case (YIELD_SOIC_B).
    rows.append(_record("old_report", "YIELD_SOIC_B", 202602, 100, 10.0, 5.0, 202604, 202604, yield_soic_aggregated=0.92))
    rows.append(_record("new_report", "YIELD_SOIC_B", 202602, 110, 14.0, 5.5, 202604, 202604, yield_soic_aggregated=0.86))

    # 3) Yield-Interposer case (YIELD_INTERPOSER_C).
    rows.append(_record("old_report", "YIELD_INTERPOSER_C", 202602, 100, 10.0, 5.0, 202604, 202604, yield_interposer_bump=0.93))
    rows.append(_record("new_report", "YIELD_INTERPOSER_C", 202602, 110, 11.0, 8.0, 202604, 202604, yield_interposer_bump=0.82))

    # 4) CycleTime case (CYCLE_D) with adjacent-quarter offset and month shift.
    rows.append(_record("old_report", "CYCLE_D", 202601, 40, 4, 2, 202603, 202603, ct_board_weeks=1))
    rows.append(_record("new_report", "CYCLE_D", 202601, 60, 6, 3, 202603, 202603, ct_board_weeks=2))
    rows.append(_record("old_report", "CYCLE_D", 202602, 100, 10, 5, 202604, 202604, ct_board_weeks=1))
    rows.append(_record("new_report", "CYCLE_D", 202602, 80, 8, 4, 202603, 202603, ct_board_weeks=2))

    # 5) Mixed case (MIXED_E): demand + yield influence.
    rows.append(_record("old_report", "MIXED_E", 202602, 100, 10, 5, 202604, 202604, yield_board=0.98, yield_soic_aggregated=0.92))
    rows.append(_record("new_report", "MIXED_E", 202602, 112, 14, 6, 202604, 202604, yield_board=0.96, yield_soic_aggregated=0.88))

    return pd.DataFrame(rows)


def _build_comparison_from_detail(detail_df: pd.DataFrame) -> pd.DataFrame:
    """Build Phase 1-style comparison output from demo detail."""

    grouped = (
        detail_df.groupby(["report_name", "psf", "quarter_code"], as_index=False)
        .agg(product_demand=("product_demand", "sum"))
    )

    old_quarterly = grouped[grouped["report_name"] == "old_report"][
        ["psf", "quarter_code", "product_demand"]
    ]
    new_quarterly = grouped[grouped["report_name"] == "new_report"][
        ["psf", "quarter_code", "product_demand"]
    ]

    comparison = compare_quarterly_demand(old_quarterly, new_quarterly, threshold=0.05)

    focus_psf = {"DEMAND_A", "YIELD_SOIC_B", "YIELD_INTERPOSER_C", "CYCLE_D", "MIXED_E"}
    comparison = comparison[
        (comparison["psf"].isin(focus_psf))
        & (comparison["quarter_code"] == 202602)
        & (comparison["flag_gt_5pct"])
    ].copy()

    return comparison.reset_index(drop=True)


def run_demo_rca() -> None:
    """Run end-to-end Phase 2 RCA demo and print key outputs."""

    detail_df = _build_demo_detail()
    comparison_df = _build_comparison_from_detail(detail_df)

    config = RCAConfig(run_flagged_only=True)
    rca_df = run_rca_for_all_flagged_cases(
        detail_df=detail_df,
        comparison_df=comparison_df,
        old_report_name="old_report",
        new_report_name="new_report",
        config=config,
    )

    print("Flagged cases used for RCA:")
    print(comparison_df.to_string(index=False))

    print("\nRCA summary:")
    summary_cols = [
        "psf",
        "quarter_code",
        "final_driver_family",
        "primary_driver_family",
        "primary_driver_stage",
        "secondary_driver_family",
        "confidence",
        "demand_contribution_soic_qty",
        "yield_contribution_soic_qty",
        "ct_shift_soic_qty",
        "demand_contribution_interposer_qty",
        "yield_contribution_interposer_qty",
        "ct_shift_interposer_qty",
    ]
    print(rca_df[summary_cols].to_string(index=False))

    for _, row in rca_df.iterrows():
        print("\n" + "=" * 80)
        print(f"Case: {row['psf']} | Quarter: {row['quarter_code']}")
        print("-" * 80)
        print("Key Evidence:")
        print(
            f"Demand delta={row['demand_delta_pct']:.2%} | "
            f"SOIC qty delta={row['soic_qty_delta_pct']:.2%} | "
            f"Interposer qty delta={row['interposer_qty_delta_pct']:.2%}"
        )
        print(
            f"SOIC EGU delta={row['soic_egu_delta_pct']:.2%} | "
            f"COWOS EGU delta={row['cowos_egu_delta_pct']:.2%}"
        )
        print(
            f"Timing shift={row['timing_shift_detected']} | "
            f"Direction={row['shift_direction']} | "
            f"Quarter shift={row['shift_from_quarter']}->{row['shift_to_quarter']}"
        )

        print("Contributions:")
        print(
            f"SOIC -> Demand={row['demand_contribution_soic_qty']:.2f}, "
            f"Yield={row['yield_contribution_soic_qty']:.2f}, "
            f"CT-shift={row['ct_shift_soic_qty']:.2f}"
        )
        print(
            f"Interposer -> Demand={row['demand_contribution_interposer_qty']:.2f}, "
            f"Yield={row['yield_contribution_interposer_qty']:.2f}, "
            f"CT-shift={row['ct_shift_interposer_qty']:.2f}"
        )

        print("Selected Drivers:")
        print(
            f"Primary={row['primary_driver_family']} ({row['primary_driver_stage']}), "
            f"Secondary={row['secondary_driver_family']} ({row['secondary_driver_stage']}), "
            f"Confidence={row['confidence']}"
        )

        print("Explanation:")
        print(row["explanation"])


if __name__ == "__main__":
    run_demo_rca()
