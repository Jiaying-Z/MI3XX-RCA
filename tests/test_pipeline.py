"""Unit tests for Phase 1 pipeline behavior."""

from __future__ import annotations

import unittest

import pandas as pd

from src.compare import (
    compare_quarterly_demand,
    compare_quarterly_interposer_qty,
    compare_quarterly_soic_wafer,
)
from src.config import REQUIRED_PHASE1_COLUMNS
from src.pipeline import run_phase1_pipeline
from src.schema import SchemaValidationError
from src.summaries import (
    build_cowos_monthly_summary,
    build_demand_monthly_summary,
    build_quarterly_demand_summary,
    build_quarterly_pivot_display,
    build_soic_monthly_summary,
)
from src.transforms import standardize_report, validate_required_columns


class TestPhase1Pipeline(unittest.TestCase):
    def test_quarterly_summary_rounds_to_nearest_no_decimal(self) -> None:
        detail = pd.DataFrame(
            {
                "report_name": ["r1", "r1"],
                "psf": ["M1", "M1"],
                "quarter_code": [202601, 202601],
                "product_demand": [77.58, 0.31],
            }
        )

        grouped, pivot = build_quarterly_demand_summary(detail)

        self.assertEqual(int(grouped.loc[0, "product_demand"]), 78)
        self.assertEqual(int(pivot.loc[0, 202601]), 78)

    def test_monthly_demand_summary_rounds_to_nearest_no_decimal(self) -> None:
        detail = pd.DataFrame(
            {
                "report_name": ["r1", "r1"],
                "psf": ["M1", "M1"],
                "month_code": [202601, 202601],
                "product_demand": [77.58, 0.31],
            }
        )

        grouped, pivot = build_demand_monthly_summary(detail)

        self.assertEqual(int(grouped.loc[0, "product_demand"]), 78)
        self.assertEqual(int(pivot.loc[0, 202601]), 78)

    def test_comparison_rounds_to_nearest_no_decimal(self) -> None:
        old = pd.DataFrame(
            {
                "psf": ["M1"],
                "quarter_code": [202601],
                "product_demand": [100.4],
            }
        )
        new = pd.DataFrame(
            {
                "psf": ["M1"],
                "quarter_code": [202601],
                "product_demand": [106.6],
            }
        )

        out = compare_quarterly_demand(old, new, threshold=0.05)
        row = out.iloc[0]

        self.assertEqual(int(row["old_demand"]), 100)
        self.assertEqual(int(row["new_demand"]), 107)
        self.assertEqual(int(row["delta_abs"]), 7)
        self.assertEqual(row["change_type"], "increase")
        self.assertTrue(bool(row["flag_gt_5pct"]))

    def test_qty_summaries_round_to_nearest_no_decimal(self) -> None:
        detail = pd.DataFrame(
            {
                "report_name": ["r1", "r1"],
                "psf": ["M1", "M1"],
                "soic_out_month": [202602, 202602],
                "soic_wafer_qty": [10.2, 0.3],
                "cowos_out_month": [202603, 202603],
                "interposer_qty": [5.6, 3.1],
            }
        )

        soic_grouped, soic_pivot = build_soic_monthly_summary(detail)
        cowos_grouped, cowos_pivot = build_cowos_monthly_summary(detail)

        self.assertEqual(int(soic_grouped.loc[0, "soic_wafer_qty"]), 11)
        self.assertEqual(int(soic_pivot.loc[0, 202602]), 11)
        self.assertEqual(int(cowos_grouped.loc[0, "interposer_qty"]), 9)
        self.assertEqual(int(cowos_pivot.loc[0, 202603]), 9)

    def test_run_phase1_pipeline_end_to_end(self) -> None:
        old_raw = pd.DataFrame(
            {
                "Qtr": [202601, 202601],
                "Mnth": [202601, 202602],
                "WK": [20260101, 20260202],
                "Date": ["2026-01-07", "2026-02-10"],
                "PSF": ["M1", "M2"],
                "GPU Demand": [100, 200],
                "SOIC Wafer": [10, 20],
                "SOIC Out Month": [202602, 202603],
                "Interposer Qty": [50, 100],
                "CoWoS Out Month": [202603, 202603],
            }
        )
        new_raw = pd.DataFrame(
            {
                "Qtr": [202601, 202601],
                "Mnth": [202601, 202602],
                "WK": [20260101, 20260202],
                "Date": ["2026-01-07", "2026-02-10"],
                "PSF": ["M1", "M2"],
                "GPU Demand": [106, 0],
                "SOIC Wafer": [11, 0],
                "SOIC Out Month": [202602, 202603],
                "Interposer Qty": [53, 0],
                "CoWoS Out Month": [202603, 202603],
            }
        )

        out = run_phase1_pipeline(
            old_raw_df=old_raw,
            new_raw_df=new_raw,
            old_report_name="old_report",
            new_report_name="new_report",
            threshold=0.05,
        )

        self.assertEqual(len(out.ingestion_summaries), 2)
        self.assertIn("2H'25", out.quarterly_pivot_display.columns)
        self.assertIn("CY26", out.quarterly_pivot_display.columns)
        self.assertIn("month_code", out.demand_monthly_grouped.columns)
        self.assertIn("product_demand", out.demand_monthly_grouped.columns)
        self.assertIn(202601, out.demand_monthly_pivot.columns)
        self.assertIn("flag_gt_5pct", out.comparison.columns)
        self.assertGreater(len(out.canonical_detail), 0)

    def test_missing_required_columns_fail_fast(self) -> None:
        df = pd.DataFrame({"quarter_code": [202601]})
        with self.assertRaises(SchemaValidationError):
            validate_required_columns(df, REQUIRED_PHASE1_COLUMNS)

    def test_header_normalization_and_rename_variants(self) -> None:
        raw = pd.DataFrame(
            {
                " Qtr ": [202601],
                "Mnth": [202601],
                "WK": [20260101],
                "Date": ["2026-01-07"],
                "PSF": ["M1"],
                "GPU Demand": [100],
                "SOIC Wafer": [10],
                "SoIC out Month": [202602],
                "Interposer Qty": [50],
                "CoWoS Out Month": [202603],
            }
        )

        std = standardize_report(raw, report_name="r1", source_file="r1.xlsx")
        self.assertIn("quarter_code", std.columns)
        self.assertEqual(int(std.loc[0, "quarter_code"]), 202601)
        self.assertEqual(int(std.loc[0, "soic_out_month"]), 202602)

    def test_quarterly_display_adds_derived_columns(self) -> None:
        detail = pd.DataFrame(
            {
                "report_name": ["r1", "r1", "r1"],
                "psf": ["M1", "M1", "M1"],
                "quarter_code": [202503, 202504, 202601],
                "product_demand": [10, 20, 30],
            }
        )

        grouped, _ = build_quarterly_demand_summary(detail)
        display = build_quarterly_pivot_display(grouped)

        self.assertIn("2H'25", display.columns)
        self.assertIn("CY26", display.columns)
        self.assertEqual(float(display.loc[0, "2H'25"]), 30.0)
        self.assertEqual(float(display.loc[0, "CY26"]), 30.0)

    def test_compare_handles_zero_baselines(self) -> None:
        old = pd.DataFrame(
            {
                "psf": ["M1", "M2", "M4"],
                "quarter_code": [202601, 202601, 202601],
                "product_demand": [100, 200, 0],
            }
        )
        new = pd.DataFrame(
            {
                "psf": ["M1", "M2", "M3", "M4"],
                "quarter_code": [202601, 202601, 202601, 202601],
                "product_demand": [106, 0, 50, 0],
            }
        )

        out = compare_quarterly_demand(old, new, threshold=0.05)

        m1 = out[out["psf"] == "M1"].iloc[0]
        m2 = out[out["psf"] == "M2"].iloc[0]
        m3 = out[out["psf"] == "M3"].iloc[0]
        m4 = out[out["psf"] == "M4"].iloc[0]

        self.assertEqual(m1["change_type"], "increase")
        self.assertTrue(bool(m1["flag_gt_5pct"]))

        self.assertEqual(m2["change_type"], "dropped")
        self.assertTrue(bool(m2["flag_gt_5pct"]))

        self.assertEqual(m3["change_type"], "new")
        self.assertTrue(bool(m3["flag_gt_5pct"]))

        self.assertEqual(m4["change_type"], "no_change")
        self.assertFalse(bool(m4["flag_gt_5pct"]))

    def test_compare_quarterly_soic_wafer_from_output_month(self) -> None:
        old = pd.DataFrame(
            {
                "psf": ["M1", "M1", "M2"],
                "soic_out_month": [202604, 202605, 202604],
                "soic_wafer_qty": [100.4, 20.4, 0.0],
            }
        )
        new = pd.DataFrame(
            {
                "psf": ["M1", "M1", "M3"],
                "soic_out_month": [202604, 202605, 202604],
                "soic_wafer_qty": [110.6, 20.4, 50.0],
            }
        )

        out = compare_quarterly_soic_wafer(old, new, threshold=0.05)

        m1 = out[out["psf"] == "M1"].iloc[0]
        m2 = out[out["psf"] == "M2"].iloc[0]
        m3 = out[out["psf"] == "M3"].iloc[0]

        # 202604 and 202605 both roll into 202602.
        self.assertEqual(int(m1["quarter_code"]), 202602)
        self.assertEqual(int(m1["old_soic_wafer_qty"]), 121)
        self.assertEqual(int(m1["new_soic_wafer_qty"]), 131)
        self.assertEqual(int(m1["delta_abs"]), 10)
        self.assertEqual(m1["change_type"], "increase")
        self.assertTrue(bool(m1["flag_gt_5pct"]))

        self.assertEqual(m2["change_type"], "no_change")
        self.assertFalse(bool(m2["flag_gt_5pct"]))

        self.assertEqual(m3["change_type"], "new")
        self.assertTrue(bool(m3["flag_gt_5pct"]))

    def test_compare_quarterly_interposer_from_output_month(self) -> None:
        old = pd.DataFrame(
            {
                "psf": ["M1", "M1", "M2"],
                "cowos_out_month": [202604, 202605, 202604],
                "interposer_qty": [200.4, 10.4, 0.0],
            }
        )
        new = pd.DataFrame(
            {
                "psf": ["M1", "M1", "M3"],
                "cowos_out_month": [202604, 202605, 202604],
                "interposer_qty": [190.6, 9.4, 50.0],
            }
        )

        out = compare_quarterly_interposer_qty(old, new, threshold=0.05)

        m1 = out[out["psf"] == "M1"].iloc[0]
        m2 = out[out["psf"] == "M2"].iloc[0]
        m3 = out[out["psf"] == "M3"].iloc[0]

        self.assertEqual(int(m1["quarter_code"]), 202602)
        self.assertEqual(int(m1["old_interposer_qty"]), 211)
        self.assertEqual(int(m1["new_interposer_qty"]), 200)
        self.assertEqual(int(m1["delta_abs"]), -11)
        self.assertEqual(m1["change_type"], "decrease")
        self.assertTrue(bool(m1["flag_gt_5pct"]))

        self.assertEqual(m2["change_type"], "no_change")
        self.assertFalse(bool(m2["flag_gt_5pct"]))

        self.assertEqual(m3["change_type"], "new")
        self.assertTrue(bool(m3["flag_gt_5pct"]))

    def test_compare_quarterly_soic_structural_zero_rows_are_no_change(self) -> None:
        old = pd.DataFrame(
            {
                "psf": ["M2", "M5"],
                "soic_out_month": [202604, 202604],
                "soic_wafer_qty": [0.0, 10.0],
            }
        )
        new = pd.DataFrame(
            {
                "psf": ["M4", "M6"],
                "soic_out_month": [202604, 202604],
                "soic_wafer_qty": [0.0, 10.0],
            }
        )

        out = compare_quarterly_soic_wafer(old, new, threshold=0.05)

        m2 = out[out["psf"] == "M2"].iloc[0]  # old-only zero
        m4 = out[out["psf"] == "M4"].iloc[0]  # new-only zero
        m5 = out[out["psf"] == "M5"].iloc[0]  # old-only non-zero
        m6 = out[out["psf"] == "M6"].iloc[0]  # new-only non-zero

        self.assertEqual(m2["change_type"], "no_change")
        self.assertFalse(bool(m2["flag_gt_5pct"]))
        self.assertEqual(m4["change_type"], "no_change")
        self.assertFalse(bool(m4["flag_gt_5pct"]))
        self.assertEqual(m5["change_type"], "dropped")
        self.assertTrue(bool(m5["flag_gt_5pct"]))
        self.assertEqual(m6["change_type"], "new")
        self.assertTrue(bool(m6["flag_gt_5pct"]))

    def test_compare_quarterly_interposer_structural_zero_rows_are_no_change(self) -> None:
        old = pd.DataFrame(
            {
                "psf": ["M2", "M5"],
                "cowos_out_month": [202604, 202604],
                "interposer_qty": [0.0, 10.0],
            }
        )
        new = pd.DataFrame(
            {
                "psf": ["M4", "M6"],
                "cowos_out_month": [202604, 202604],
                "interposer_qty": [0.0, 10.0],
            }
        )

        out = compare_quarterly_interposer_qty(old, new, threshold=0.05)

        m2 = out[out["psf"] == "M2"].iloc[0]  # old-only zero
        m4 = out[out["psf"] == "M4"].iloc[0]  # new-only zero
        m5 = out[out["psf"] == "M5"].iloc[0]  # old-only non-zero
        m6 = out[out["psf"] == "M6"].iloc[0]  # new-only non-zero

        self.assertEqual(m2["change_type"], "no_change")
        self.assertFalse(bool(m2["flag_gt_5pct"]))
        self.assertEqual(m4["change_type"], "no_change")
        self.assertFalse(bool(m4["flag_gt_5pct"]))
        self.assertEqual(m5["change_type"], "dropped")
        self.assertTrue(bool(m5["flag_gt_5pct"]))
        self.assertEqual(m6["change_type"], "new")
        self.assertTrue(bool(m6["flag_gt_5pct"]))

    def test_compare_quarterly_soic_zero_baseline_transitions_match_ivr_logic(self) -> None:
        old = pd.DataFrame(
            {
                "psf": ["A", "B", "C"],
                "soic_out_month": [202604, 202604, 202604],
                "soic_wafer_qty": [0.0, 10.0, 0.0],
            }
        )
        new = pd.DataFrame(
            {
                "psf": ["A", "B", "C"],
                "soic_out_month": [202604, 202604, 202604],
                "soic_wafer_qty": [8.0, 0.0, 0.0],
            }
        )

        out = compare_quarterly_soic_wafer(old, new, threshold=0.05)
        a = out[out["psf"] == "A"].iloc[0]
        b = out[out["psf"] == "B"].iloc[0]
        c = out[out["psf"] == "C"].iloc[0]

        self.assertEqual(a["change_type"], "new")
        self.assertTrue(bool(a["flag_gt_5pct"]))
        self.assertEqual(b["change_type"], "dropped")
        self.assertTrue(bool(b["flag_gt_5pct"]))
        self.assertEqual(c["change_type"], "no_change")
        self.assertFalse(bool(c["flag_gt_5pct"]))

    def test_compare_quarterly_interposer_zero_baseline_transitions_match_ivr_logic(self) -> None:
        old = pd.DataFrame(
            {
                "psf": ["A", "B", "C"],
                "cowos_out_month": [202604, 202604, 202604],
                "interposer_qty": [0.0, 10.0, 0.0],
            }
        )
        new = pd.DataFrame(
            {
                "psf": ["A", "B", "C"],
                "cowos_out_month": [202604, 202604, 202604],
                "interposer_qty": [8.0, 0.0, 0.0],
            }
        )

        out = compare_quarterly_interposer_qty(old, new, threshold=0.05)
        a = out[out["psf"] == "A"].iloc[0]
        b = out[out["psf"] == "B"].iloc[0]
        c = out[out["psf"] == "C"].iloc[0]

        self.assertEqual(a["change_type"], "new")
        self.assertTrue(bool(a["flag_gt_5pct"]))
        self.assertEqual(b["change_type"], "dropped")
        self.assertTrue(bool(b["flag_gt_5pct"]))
        self.assertEqual(c["change_type"], "no_change")
        self.assertFalse(bool(c["flag_gt_5pct"]))


if __name__ == "__main__":
    unittest.main()
