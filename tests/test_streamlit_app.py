"""Unit tests for Streamlit display helpers."""

from __future__ import annotations

import math
import unittest

import pandas as pd

from src.streamlit_app import (
    _build_demand_month_delta_pivot,
    _build_demand_month_report_pivot,
    _build_demand_quarter_delta_pivot,
    _build_demand_quarter_report_pivot,
    _build_yield_change_pivots_for_output_quarter,
    _format_yield_display_df,
    _normalize_display_float,
)


class TestStreamlitDisplayHelpers(unittest.TestCase):
    def test_normalize_display_float_clamps_tiny_noise(self) -> None:
        self.assertEqual(_normalize_display_float(1.1102230246251565e-16), 0.0)
        self.assertEqual(_normalize_display_float(-9.5e-11), 0.0)

    def test_normalize_display_float_rounds_to_four_decimals(self) -> None:
        self.assertEqual(_normalize_display_float(0.94724), 0.9472)
        self.assertEqual(_normalize_display_float(0.94726), 0.9473)

    def test_format_yield_display_df_formats_selected_columns(self) -> None:
        df = pd.DataFrame(
            {
                "psf": ["A"],
                "yield_soic_aggregated": [0.947234],
                "yield_tmp": [1.1102230246251565e-16],
                "other_value": [1.234567],
            }
        )

        out = _format_yield_display_df(
            df,
            numeric_cols=["yield_soic_aggregated", "yield_tmp"],
        )

        self.assertEqual(float(out.loc[0, "yield_soic_aggregated"]), 0.9472)
        self.assertEqual(float(out.loc[0, "yield_tmp"]), 0.0)
        self.assertEqual(float(out.loc[0, "other_value"]), 1.234567)

    def test_normalize_display_float_keeps_nan(self) -> None:
        out = _normalize_display_float(float("nan"))
        self.assertTrue(math.isnan(out))

    def test_build_yield_change_pivots_includes_interposer_ndpw_for_cowos_basis(self) -> None:
        detail_df = pd.DataFrame(
            {
                "report_name": ["old_report", "new_report"],
                "psf": ["A", "A"],
                "cowos_out_month": [202604, 202604],
                "yield_interposer_bump": [0.95, 0.96],
                "interposer_ndpw": [20.0, 22.0],
                "ivr_dpw": [30.0, 33.0],
            }
        )

        old_pivot, new_pivot, delta_pivot, cols = _build_yield_change_pivots_for_output_quarter(
            detail_df=detail_df,
            old_report_name="old_report",
            new_report_name="new_report",
            output_quarter=202602,
            case_quarter_basis="cowos_output_quarter",
        )

        self.assertIn("interposer_ndpw", cols)
        self.assertNotIn("ivr_dpw", cols)
        self.assertAlmostEqual(float(old_pivot.loc["A", "interposer_ndpw"]), 20.0, places=9)
        self.assertAlmostEqual(float(new_pivot.loc["A", "interposer_ndpw"]), 22.0, places=9)
        self.assertAlmostEqual(float(delta_pivot.loc["A", "interposer_ndpw"]), 2.0, places=9)

    def test_build_yield_change_pivots_includes_ivr_dpw_for_ivr_basis(self) -> None:
        detail_df = pd.DataFrame(
            {
                "report_name": ["old_report", "new_report"],
                "psf": ["A", "A"],
                "ivr_out_month": [202604, 202604],
                "yield_ivr": [0.97, 0.98],
                "ivr_dpw": [30.0, 33.0],
                "interposer_ndpw": [20.0, 22.0],
            }
        )

        old_pivot, new_pivot, delta_pivot, cols = _build_yield_change_pivots_for_output_quarter(
            detail_df=detail_df,
            old_report_name="old_report",
            new_report_name="new_report",
            output_quarter=202602,
            case_quarter_basis="ivr_output_quarter",
        )

        self.assertIn("ivr_dpw", cols)
        self.assertNotIn("interposer_ndpw", cols)
        self.assertAlmostEqual(float(old_pivot.loc["A", "ivr_dpw"]), 30.0, places=9)
        self.assertAlmostEqual(float(new_pivot.loc["A", "ivr_dpw"]), 33.0, places=9)
        self.assertAlmostEqual(float(delta_pivot.loc["A", "ivr_dpw"]), 3.0, places=9)

    def test_build_demand_quarter_report_pivot_groups_and_sorts(self) -> None:
        grouped = pd.DataFrame(
            {
                "report_name": ["old_report", "old_report", "old_report"],
                "psf": ["A", "A", "B"],
                "quarter_code": [202602, 202601, 202601],
                "product_demand": [10.2, 19.8, 5.0],
            }
        )

        pivot = _build_demand_quarter_report_pivot(grouped, "old_report")

        self.assertEqual(list(pivot.columns), ["psf", 202601, 202602])
        self.assertEqual(int(pivot[pivot["psf"] == "A"].iloc[0][202601]), 20)
        self.assertEqual(int(pivot[pivot["psf"] == "A"].iloc[0][202602]), 10)
        self.assertEqual(int(pivot[pivot["psf"] == "B"].iloc[0][202601]), 5)

    def test_build_demand_quarter_delta_pivot_aligns_outer(self) -> None:
        old_pivot = pd.DataFrame({"psf": ["A", "B"], 202601: [10, 3], 202602: [1, 0]})
        new_pivot = pd.DataFrame({"psf": ["A", "C"], 202601: [12, 2], 202603: [4, 9]})

        delta = _build_demand_quarter_delta_pivot(old_pivot, new_pivot)
        self.assertEqual(list(delta.columns), ["psf", 202601, 202602, 202603])

        row_a = delta[delta["psf"] == "A"].iloc[0]
        row_b = delta[delta["psf"] == "B"].iloc[0]
        row_c = delta[delta["psf"] == "C"].iloc[0]
        self.assertEqual(int(row_a[202601]), 2)
        self.assertEqual(int(row_a[202602]), -1)
        self.assertEqual(int(row_a[202603]), 4)
        self.assertEqual(int(row_b[202601]), -3)
        self.assertEqual(int(row_c[202603]), 9)

    def test_build_demand_month_report_pivot_groups_and_sorts(self) -> None:
        grouped = pd.DataFrame(
            {
                "report_name": ["old_report", "old_report", "old_report"],
                "psf": ["A", "A", "B"],
                "month_code": [202602, 202601, 202601],
                "product_demand": [10.2, 19.8, 5.0],
            }
        )

        pivot = _build_demand_month_report_pivot(grouped, "old_report")

        self.assertEqual(list(pivot.columns), ["psf", 202601, 202602])
        self.assertEqual(int(pivot[pivot["psf"] == "A"].iloc[0][202601]), 20)
        self.assertEqual(int(pivot[pivot["psf"] == "A"].iloc[0][202602]), 10)
        self.assertEqual(int(pivot[pivot["psf"] == "B"].iloc[0][202601]), 5)

    def test_build_demand_month_delta_pivot_aligns_outer(self) -> None:
        old_pivot = pd.DataFrame({"psf": ["A", "B"], 202601: [10, 3], 202602: [1, 0]})
        new_pivot = pd.DataFrame({"psf": ["A", "C"], 202601: [12, 2], 202603: [4, 9]})

        delta = _build_demand_month_delta_pivot(old_pivot, new_pivot)
        self.assertEqual(list(delta.columns), ["psf", 202601, 202602, 202603])

        row_a = delta[delta["psf"] == "A"].iloc[0]
        row_b = delta[delta["psf"] == "B"].iloc[0]
        row_c = delta[delta["psf"] == "C"].iloc[0]
        self.assertEqual(int(row_a[202601]), 2)
        self.assertEqual(int(row_a[202602]), -1)
        self.assertEqual(int(row_a[202603]), 4)
        self.assertEqual(int(row_b[202601]), -3)
        self.assertEqual(int(row_c[202603]), 9)


if __name__ == "__main__":
    unittest.main()
