"""Unit tests for rule-based Phase 2 RCA engine."""

from __future__ import annotations

import json
import math
import unittest

import pandas as pd

from src.rca_config import RCAConfig
from src.rca_engine import (
    _apply_zero_demand_gate_to_classification,
    _build_decomposition_payload,
    _classify_family_from_contribution_for_basis,
    run_rca_for_all_flagged_cases,
)
from src.rca_rules import assign_primary_secondary_by_contribution


class TestRCAEngine(unittest.TestCase):
    def _row(
        self,
        report_name: str,
        psf: str,
        quarter_code: int,
        week_code: int,
        product_demand: float,
        soic_wafer_qty: float,
        interposer_qty: float,
        soic_out_month: int,
        cowos_out_month: int,
        soic_out_week: str | None = None,
        cowos_out_week: str | None = None,
        soic_out_date: str | None = None,
        cowos_out_date: str | None = None,
        *,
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
    ) -> dict[str, object]:
        soic_egu = product_demand / soic_wafer_qty if soic_wafer_qty else float("nan")
        cowos_egu = product_demand / interposer_qty if interposer_qty else float("nan")

        def _default_mid_month(month_code: int) -> str:
            year = int(month_code) // 100
            month = int(month_code) % 100
            return f"{year:04d}-{month:02d}-15"

        soic_out_date_value = soic_out_date or _default_mid_month(soic_out_month)
        cowos_out_date_value = cowos_out_date or _default_mid_month(cowos_out_month)
        soic_out_week_value = soic_out_week or soic_out_date_value
        cowos_out_week_value = cowos_out_week or cowos_out_date_value

        return {
            "report_name": report_name,
            "source_file": f"{report_name}.xlsx",
            "load_timestamp": "2026-03-19 00:00:00",
            "quarter_code": quarter_code,
            "month_code": soic_out_month,
            "week_code": week_code,
            "week_seq": 1,
            "demand_date": "2026-04-01",
            "scenario": "Base",
            "psf": psf,
            "product_name": psf,
            "product_demand": product_demand,
            "soic_wafer_qty": soic_wafer_qty,
            "soic_out_month": soic_out_month,
            "soic_out_week": soic_out_week_value,
            "soic_out_date": soic_out_date_value,
            "interposer_qty": interposer_qty,
            "cowos_out_month": cowos_out_month,
            "cowos_out_week": cowos_out_week_value,
            "cowos_out_date": cowos_out_date_value,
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

    def _comparison(self, psf: str, quarter_code: int, old_demand: float, new_demand: float) -> pd.DataFrame:
        delta_abs = new_demand - old_demand
        delta_pct = (delta_abs / old_demand) if old_demand != 0 else 0.0
        return pd.DataFrame(
            {
                "psf": [psf],
                "quarter_code": [quarter_code],
                "old_demand": [old_demand],
                "new_demand": [new_demand],
                "delta_abs": [delta_abs],
                "delta_pct": [delta_pct],
                "change_type": ["increase" if delta_abs >= 0 else "decrease"],
                "flag_gt_5pct": [True],
            }
        )

    def test_output_has_rule_based_columns_and_no_score_columns(self) -> None:
        detail_df = pd.DataFrame(
            [
                self._row("old_report", "P1", 202603, 20260301, 100.0, 10.0, 5.0, 202607, 202607),
                self._row("new_report", "P1", 202603, 20260301, 132.29, 13.253, 6.627, 202607, 202607),
            ]
        )
        comparison_df = self._comparison("P1", 202603, 100.0, 132.29)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
        )

        self.assertEqual(len(out), 1)
        self.assertIn("final_driver_family", out.columns)
        self.assertIn("demand_contribution_soic_qty", out.columns)
        self.assertIn("yield_contribution_soic_qty", out.columns)
        self.assertIn("ct_shift_soic_qty", out.columns)
        self.assertIn("contribution_source_mode_requested", out.columns)
        self.assertIn("contribution_source_mode_effective", out.columns)
        self.assertIn("contribution_source_quarter", out.columns)
        self.assertIn("contribution_source_fallback_used", out.columns)
        self.assertIn("contribution_source_fallback_reason", out.columns)
        self.assertIn("changed_yield_weeks", out.columns)
        self.assertIn("ct_changed_stages", out.columns)
        self.assertIn("ct_stage_delta_weeks_json", out.columns)
        self.assertIn("ct_impacts_soic", out.columns)
        self.assertIn("ct_impacts_interposer", out.columns)
        self.assertIn("ct_shift_weeks_soic", out.columns)
        self.assertIn("ct_shift_weeks_interposer", out.columns)
        self.assertIn("ct_stage_snapshot_json", out.columns)
        self.assertIn("ct_sim_rows_sample_json", out.columns)
        self.assertIn("ct_soic_month_table_json", out.columns)
        self.assertIn("ct_cowos_month_table_json", out.columns)
        self.assertIn("ct_soic_quarter_table_json", out.columns)
        self.assertIn("ct_cowos_quarter_table_json", out.columns)
        self.assertIn("ct_formula_trace_json", out.columns)
        self.assertIn("yield_sim_enabled", out.columns)
        self.assertIn("yield_sim_reason", out.columns)
        self.assertIn("yield_sim_window_basis", out.columns)
        self.assertIn("yield_sim_detection_scope", out.columns)
        self.assertIn("yield_sim_scope_invariant_by_psf", out.columns)
        self.assertIn("yield_sim_rows_sample_json", out.columns)
        self.assertIn("yield_soic_month_table_json", out.columns)
        self.assertIn("yield_cowos_month_table_json", out.columns)
        self.assertIn("yield_soic_quarter_table_json", out.columns)
        self.assertIn("yield_cowos_quarter_table_json", out.columns)
        self.assertIn("yield_soic_month_table_ct_aligned_json", out.columns)
        self.assertIn("yield_cowos_month_table_ct_aligned_json", out.columns)
        self.assertIn("yield_soic_quarter_table_ct_aligned_json", out.columns)
        self.assertIn("yield_cowos_quarter_table_ct_aligned_json", out.columns)
        self.assertIn("yield_sim_formula_trace_json", out.columns)
        self.assertIn("yield_sim_warnings_json", out.columns)
        self.assertIn("decomp_soic_month_table_json", out.columns)
        self.assertIn("decomp_cowos_month_table_json", out.columns)
        self.assertIn("decomp_soic_quarter_table_json", out.columns)
        self.assertIn("decomp_cowos_quarter_table_json", out.columns)
        self.assertIn("decomp_formula_trace_json", out.columns)
        self.assertIn("decomp_warnings_json", out.columns)
        self.assertIn("decomp_soic_top_contributor_by_quarter", out.columns)
        self.assertIn("decomp_cowos_top_contributor_by_quarter", out.columns)
        self.assertIn("decomp_compute_scope", out.columns)
        self.assertIn("decomp_scope_invariant_by_psf", out.columns)
        self.assertIn("decomp_selected_case_quarter", out.columns)
        self.assertIn("soic_shift_from_month", out.columns)
        self.assertIn("soic_shift_to_month", out.columns)
        self.assertIn("cowos_shift_from_month", out.columns)
        self.assertIn("cowos_shift_to_month", out.columns)
        self.assertIn("demand_soic_output_month_impact_map", out.columns)
        self.assertIn("demand_cowos_output_month_impact_map", out.columns)
        self.assertIn("demand_soic_output_quarter_impact_map", out.columns)
        self.assertIn("demand_cowos_output_quarter_impact_map", out.columns)
        self.assertIn("soic_top_impact_output_quarter", out.columns)
        self.assertIn("cowos_top_impact_output_quarter", out.columns)
        self.assertNotIn("demand_score", out.columns)
        self.assertNotIn("yield_score", out.columns)
        self.assertNotIn("ct_score", out.columns)

    def test_cowos_output_quarter_basis_slice(self) -> None:
        detail_df = pd.DataFrame(
            [
                self._row("old_report", "P1C", 202601, 20260101, 100.0, 10.0, 5.0, 202607, 202604),
                self._row("new_report", "P1C", 202601, 20260101, 120.0, 12.0, 6.0, 202607, 202604),
            ]
        )
        comparison_df = self._comparison("P1C", 202602, 5.0, 6.0)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
            case_quarter_basis="cowos_output_quarter",
        )

        self.assertEqual(len(out), 1)
        row = out.iloc[0]
        self.assertEqual(str(row["case_quarter_basis"]), "cowos_output_quarter")
        self.assertEqual(str(row["case_quarter_field"]), "cowos_output_quarter")
        self.assertGreaterEqual(int(row["old_current_row_count"]), 1)
        self.assertGreaterEqual(int(row["new_current_row_count"]), 1)

    def test_cowos_explanation_is_cowos_focused(self) -> None:
        detail_df = pd.DataFrame(
            [
                self._row("old_report", "P1CX", 202601, 20260101, 100.0, 10.0, 5.0, 202607, 202604),
                self._row("new_report", "P1CX", 202601, 20260101, 110.0, 11.0, 5.5, 202607, 202604),
            ]
        )
        comparison_df = self._comparison("P1CX", 202602, 5.0, 5.5)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
            case_quarter_basis="cowos_output_quarter",
        )

        row = out.iloc[0]
        explanation = str(row["explanation"])
        conclusion = str(row["conclusion"])

        self.assertIn("Contribution (Interposer)", explanation)
        self.assertNotIn("Contribution (SOIC)", explanation)
        self.assertIn("demand-driven=", explanation)
        self.assertIn("yield-driven=", explanation)
        self.assertIn("CT-driven=", explanation)
        self.assertNotIn("Contribution (Interposer): demand=", explanation)
        self.assertNotIn("Contribution (Interposer): yield=", explanation)
        self.assertNotIn("Contribution (Interposer): CT-shift=", explanation)
        self.assertNotIn("Top impacted output quarter", explanation)
        self.assertNotIn("CT simulation formulas", explanation)
        self.assertIn("Demand impact by COWOS output month", explanation)
        self.assertIn("Demand impact by COWOS output quarter", explanation)
        self.assertNotIn("Demand impact by SOIC output month", explanation)
        self.assertNotIn("Demand impact by SOIC output quarter", explanation)
        self.assertNotIn("SOIC impact is reflected", conclusion)

    def test_soic_explanation_is_soic_focused(self) -> None:
        detail_df = pd.DataFrame(
            [
                self._row("old_report", "P1SX", 202601, 20260101, 100.0, 10.0, 5.0, 202604, 202607),
                self._row("new_report", "P1SX", 202601, 20260101, 110.0, 11.0, 5.5, 202604, 202607),
            ]
        )
        comparison_df = self._comparison("P1SX", 202602, 10.0, 11.0)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
            case_quarter_basis="soic_output_quarter",
        )

        row = out.iloc[0]
        explanation = str(row["explanation"])
        conclusion = str(row["conclusion"])

        self.assertIn("Contribution (SOIC)", explanation)
        self.assertNotIn("Contribution (Interposer)", explanation)
        self.assertIn("demand-driven=", explanation)
        self.assertIn("yield-driven=", explanation)
        self.assertIn("CT-driven=", explanation)
        self.assertNotIn("demand=", explanation)
        self.assertNotIn("yield=", explanation)
        self.assertNotIn("CT-shift-driven=", explanation)
        self.assertNotIn("Top impacted output quarter", explanation)
        self.assertNotIn("CT simulation formulas", explanation)
        self.assertIn("Demand impact by SOIC output month", explanation)
        self.assertIn("Demand impact by SOIC output quarter", explanation)
        self.assertNotIn("Demand impact by COWOS output month", explanation)
        self.assertNotIn("Demand impact by COWOS output quarter", explanation)
        self.assertNotIn("and Interposer impact in output quarter", conclusion)

    def test_soic_trigger_full_history_simulation_window(self) -> None:
        detail_df = pd.DataFrame(
            [
                # Current quarter on SOIC output-quarter basis (202602).
                self._row(
                    "old_report",
                    "P1SF",
                    202602,
                    20260215,
                    100.0,
                    10.0,
                    5.0,
                    202604,
                    202604,
                    ct_cowos_weeks=1.0,
                ),
                self._row(
                    "new_report",
                    "P1SF",
                    202602,
                    20260215,
                    120.0,
                    12.0,
                    6.0,
                    202605,
                    202605,
                    ct_cowos_weeks=2.0,
                ),
                # Extra history outside prev/current/next output-quarter window.
                self._row(
                    "old_report",
                    "P1SF",
                    202604,
                    20261015,
                    90.0,
                    9.0,
                    4.5,
                    202612,
                    202612,
                    ct_cowos_weeks=1.0,
                ),
                self._row(
                    "new_report",
                    "P1SF",
                    202604,
                    20261015,
                    100.0,
                    10.0,
                    5.0,
                    202612,
                    202612,
                    ct_cowos_weeks=2.0,
                ),
            ]
        )
        comparison_df = self._comparison("P1SF", 202602, 10.0, 12.0)

        out_adjacent = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
            case_quarter_basis="soic_output_quarter",
        )
        out_full = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(ct_simulation_window_mode="full_history"),
            case_quarter_basis="soic_output_quarter",
        )

        row_adjacent = out_adjacent.iloc[0]
        row_full = out_full.iloc[0]

        soic_month_adjacent = json.loads(str(row_adjacent["ct_soic_month_table_json"]))
        soic_month_full = json.loads(str(row_full["ct_soic_month_table_json"]))
        months_adjacent = {int(x["output_month"]) for x in soic_month_adjacent}
        months_full = {int(x["output_month"]) for x in soic_month_full}

        self.assertNotIn(202612, months_adjacent)
        self.assertIn(202612, months_full)
        self.assertEqual(str(row_adjacent["simulation_window_mode"]), "adjacent")
        self.assertEqual(str(row_full["simulation_window_mode"]), "full_history")
        self.assertEqual(str(row_full["simulation_window_basis"]), "soic_output_quarter_full_history")
        self.assertEqual(str(row_adjacent["yield_sim_detection_scope"]), "current_case_quarter")
        self.assertEqual(str(row_full["yield_sim_detection_scope"]), "full_history_psf")
        self.assertFalse(bool(row_adjacent["yield_sim_scope_invariant_by_psf"]))
        self.assertTrue(bool(row_full["yield_sim_scope_invariant_by_psf"]))
        self.assertEqual(str(row_adjacent["decomp_compute_scope"]), "adjacent")
        self.assertEqual(str(row_full["decomp_compute_scope"]), "full_history")
        self.assertFalse(bool(row_adjacent["decomp_scope_invariant_by_psf"]))
        self.assertTrue(bool(row_full["decomp_scope_invariant_by_psf"]))
        self.assertEqual(int(row_full["decomp_selected_case_quarter"]), 202602)
        self.assertGreater(
            int(row_full["simulation_new_window_rows"]),
            int(row_adjacent["simulation_new_window_rows"]),
        )

    def test_decomp_soic_quarter_source_uses_matching_quarter_values(self) -> None:
        detail_df = pd.DataFrame(
            [
                self._row(
                    "old_report",
                    "P1SC",
                    202602,
                    20260215,
                    100.0,
                    10.0,
                    5.0,
                    202604,
                    202604,
                    ct_cowos_weeks=1.0,
                ),
                self._row(
                    "new_report",
                    "P1SC",
                    202602,
                    20260215,
                    120.0,
                    12.0,
                    6.0,
                    202605,
                    202605,
                    ct_cowos_weeks=2.0,
                ),
                self._row(
                    "old_report",
                    "P1SC",
                    202604,
                    20261015,
                    90.0,
                    9.0,
                    4.5,
                    202612,
                    202612,
                    ct_cowos_weeks=1.0,
                ),
                self._row(
                    "new_report",
                    "P1SC",
                    202604,
                    20261015,
                    100.0,
                    10.0,
                    5.0,
                    202612,
                    202612,
                    ct_cowos_weeks=2.0,
                ),
            ]
        )
        comparison_df = self._comparison("P1SC", 202602, 10.0, 12.0)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(
                ct_simulation_window_mode="full_history",
                contribution_source_mode="decomp_soic_quarter",
            ),
            case_quarter_basis="soic_output_quarter",
        )

        row = out.iloc[0]
        soic_quarter_table = json.loads(str(row["decomp_soic_quarter_table_json"]))
        target = next(
            item
            for item in soic_quarter_table
            if int(item.get("output_quarter", 0)) == int(row["quarter_code"])
        )

        self.assertAlmostEqual(
            float(row["demand_contribution_soic_qty"]),
            float(target.get("demand_driven_qty", 0.0)),
            places=9,
        )
        self.assertAlmostEqual(
            float(row["ct_shift_soic_qty"]),
            float(target.get("ct_driven_qty", 0.0)),
            places=9,
        )
        self.assertAlmostEqual(
            float(row["yield_contribution_soic_qty"]),
            float(target.get("yield_driven_qty", 0.0)),
            places=9,
        )
        self.assertEqual(str(row["contribution_source_mode_requested"]), "decomp_soic_quarter")
        self.assertEqual(str(row["contribution_source_mode_effective"]), "decomp_soic_quarter")
        self.assertFalse(bool(row["contribution_source_fallback_used"]))
        self.assertEqual(int(row["contribution_source_quarter"]), 202602)
        self.assertTrue(bool(row["ct_rule_triggered"]))
        self.assertFalse(pd.isna(pd.to_numeric(pd.Series([row["ct_shift_weeks_soic"]]), errors="coerce").iloc[0]))

    def test_decomp_soic_quarter_source_works_in_adjacent_mode(self) -> None:
        detail_df = pd.DataFrame(
            [
                self._row(
                    "old_report",
                    "P1SB",
                    202602,
                    20260215,
                    100.0,
                    10.0,
                    5.0,
                    202604,
                    202604,
                    ct_cowos_weeks=1.0,
                ),
                self._row(
                    "new_report",
                    "P1SB",
                    202602,
                    20260215,
                    120.0,
                    12.0,
                    6.0,
                    202605,
                    202605,
                    ct_cowos_weeks=2.0,
                ),
            ]
        )
        comparison_df = self._comparison("P1SB", 202602, 10.0, 12.0)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(contribution_source_mode="decomp_soic_quarter"),
            case_quarter_basis="soic_output_quarter",
        )

        row = out.iloc[0]
        soic_quarter_table = json.loads(str(row["decomp_soic_quarter_table_json"]))
        target = next(
            item
            for item in soic_quarter_table
            if int(item.get("output_quarter", 0)) == int(row["quarter_code"])
        )
        self.assertEqual(str(row["simulation_window_mode"]), "adjacent")
        self.assertEqual(str(row["contribution_source_mode_requested"]), "decomp_soic_quarter")
        self.assertEqual(str(row["contribution_source_mode_effective"]), "decomp_soic_quarter")
        self.assertFalse(bool(row["contribution_source_fallback_used"]))
        self.assertAlmostEqual(
            float(row["demand_contribution_soic_qty"]),
            float(target.get("demand_driven_qty", 0.0)),
            places=9,
        )
        self.assertAlmostEqual(
            float(row["ct_shift_soic_qty"]),
            float(target.get("ct_driven_qty", 0.0)),
            places=9,
        )
        self.assertAlmostEqual(
            float(row["yield_contribution_soic_qty"]),
            float(target.get("yield_driven_qty", 0.0)),
            places=9,
        )
        self.assertEqual(int(row["contribution_source_quarter"]), 202602)

    def test_cowos_trigger_full_history_simulation_window(self) -> None:
        detail_df = pd.DataFrame(
            [
                # Current quarter on COWOS output-quarter basis (202602).
                self._row(
                    "old_report",
                    "P1CF",
                    202602,
                    20260215,
                    100.0,
                    10.0,
                    5.0,
                    202604,
                    202604,
                    ct_cowos_weeks=1.0,
                ),
                self._row(
                    "new_report",
                    "P1CF",
                    202602,
                    20260215,
                    120.0,
                    12.0,
                    6.0,
                    202605,
                    202605,
                    ct_cowos_weeks=2.0,
                ),
                # Extra history outside prev/current/next output-quarter window.
                self._row(
                    "old_report",
                    "P1CF",
                    202604,
                    20261015,
                    90.0,
                    9.0,
                    4.5,
                    202612,
                    202612,
                    ct_cowos_weeks=1.0,
                ),
                self._row(
                    "new_report",
                    "P1CF",
                    202604,
                    20261015,
                    100.0,
                    10.0,
                    5.0,
                    202612,
                    202612,
                    ct_cowos_weeks=2.0,
                ),
            ]
        )
        comparison_df = self._comparison("P1CF", 202602, 5.0, 6.0)

        out_adjacent = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
            case_quarter_basis="cowos_output_quarter",
        )
        out_full = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(ct_simulation_window_mode="full_history"),
            case_quarter_basis="cowos_output_quarter",
        )

        row_adjacent = out_adjacent.iloc[0]
        row_full = out_full.iloc[0]

        cowos_month_adjacent = json.loads(str(row_adjacent["ct_cowos_month_table_json"]))
        cowos_month_full = json.loads(str(row_full["ct_cowos_month_table_json"]))
        months_adjacent = {int(x["output_month"]) for x in cowos_month_adjacent}
        months_full = {int(x["output_month"]) for x in cowos_month_full}

        self.assertNotIn(202612, months_adjacent)
        self.assertIn(202612, months_full)
        self.assertEqual(str(row_adjacent["simulation_window_mode"]), "adjacent")
        self.assertEqual(str(row_full["simulation_window_mode"]), "full_history")
        self.assertEqual(str(row_full["simulation_window_basis"]), "cowos_output_quarter_full_history")
        self.assertEqual(str(row_adjacent["yield_sim_detection_scope"]), "current_case_quarter")
        self.assertEqual(str(row_full["yield_sim_detection_scope"]), "full_history_psf")
        self.assertFalse(bool(row_adjacent["yield_sim_scope_invariant_by_psf"]))
        self.assertTrue(bool(row_full["yield_sim_scope_invariant_by_psf"]))
        self.assertEqual(str(row_adjacent["decomp_compute_scope"]), "adjacent")
        self.assertEqual(str(row_full["decomp_compute_scope"]), "full_history")
        self.assertFalse(bool(row_adjacent["decomp_scope_invariant_by_psf"]))
        self.assertTrue(bool(row_full["decomp_scope_invariant_by_psf"]))
        self.assertEqual(int(row_full["decomp_selected_case_quarter"]), 202602)
        self.assertGreater(
            int(row_full["simulation_new_window_rows"]),
            int(row_adjacent["simulation_new_window_rows"]),
        )

    def test_cowos_full_history_decomposition_sources_interposer_contributions(self) -> None:
        detail_df = pd.DataFrame(
            [
                self._row(
                    "old_report",
                    "P1CI",
                    202602,
                    20260215,
                    100.0,
                    10.0,
                    5.0,
                    202604,
                    202604,
                    ct_cowos_weeks=1.0,
                    yield_board=0.96,
                ),
                self._row(
                    "new_report",
                    "P1CI",
                    202602,
                    20260215,
                    120.0,
                    12.0,
                    6.0,
                    202605,
                    202605,
                    ct_cowos_weeks=2.0,
                    yield_board=0.99,
                ),
                self._row(
                    "old_report",
                    "P1CI",
                    202604,
                    20261015,
                    90.0,
                    9.0,
                    4.5,
                    202612,
                    202612,
                    ct_cowos_weeks=1.0,
                    yield_board=0.95,
                ),
                self._row(
                    "new_report",
                    "P1CI",
                    202604,
                    20261015,
                    100.0,
                    10.0,
                    5.0,
                    202612,
                    202612,
                    ct_cowos_weeks=2.0,
                    yield_board=0.98,
                ),
            ]
        )
        comparison_df = self._comparison("P1CI", 202602, 5.0, 6.0)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(
                ct_simulation_window_mode="full_history",
                contribution_source_mode="decomp_soic_quarter",
            ),
            case_quarter_basis="cowos_output_quarter",
        )

        row = out.iloc[0]
        self.assertEqual(str(row["simulation_window_mode"]), "full_history")
        self.assertEqual(str(row["contribution_source_mode_requested"]), "decomp_soic_quarter")
        self.assertEqual(str(row["contribution_source_mode_effective"]), "decomp_soic_quarter")

        cowos_quarter_table = json.loads(str(row["decomp_cowos_quarter_table_json"]))
        target = next(
            item
            for item in cowos_quarter_table
            if int(item.get("output_quarter", 0)) == int(row["quarter_code"])
        )

        self.assertAlmostEqual(
            float(row["demand_contribution_interposer_qty"]),
            float(target.get("demand_driven_qty", 0.0)),
            places=9,
        )
        self.assertAlmostEqual(
            float(row["ct_shift_interposer_qty"]),
            float(target.get("ct_driven_qty", 0.0)),
            places=9,
        )
        self.assertAlmostEqual(
            float(row["yield_contribution_interposer_qty"]),
            float(target.get("yield_driven_qty", 0.0)),
            places=9,
        )

    def test_cowos_adjacent_decomposition_sources_interposer_contributions(self) -> None:
        detail_df = pd.DataFrame(
            [
                self._row(
                    "old_report",
                    "P1CJ",
                    202602,
                    20260215,
                    100.0,
                    10.0,
                    5.0,
                    202604,
                    202604,
                    ct_cowos_weeks=1.0,
                    yield_board=0.96,
                ),
                self._row(
                    "new_report",
                    "P1CJ",
                    202602,
                    20260215,
                    120.0,
                    12.0,
                    6.0,
                    202605,
                    202605,
                    ct_cowos_weeks=2.0,
                    yield_board=0.99,
                ),
            ]
        )
        comparison_df = self._comparison("P1CJ", 202602, 5.0, 6.0)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(contribution_source_mode="decomp_soic_quarter"),
            case_quarter_basis="cowos_output_quarter",
        )

        row = out.iloc[0]
        self.assertEqual(str(row["simulation_window_mode"]), "adjacent")
        self.assertEqual(str(row["contribution_source_mode_requested"]), "decomp_soic_quarter")
        self.assertEqual(str(row["contribution_source_mode_effective"]), "decomp_soic_quarter")

        cowos_quarter_table = json.loads(str(row["decomp_cowos_quarter_table_json"]))
        target = next(
            item
            for item in cowos_quarter_table
            if int(item.get("output_quarter", 0)) == int(row["quarter_code"])
        )

        self.assertAlmostEqual(
            float(row["demand_contribution_interposer_qty"]),
            float(target.get("demand_driven_qty", 0.0)),
            places=9,
        )
        self.assertAlmostEqual(
            float(row["ct_shift_interposer_qty"]),
            float(target.get("ct_driven_qty", 0.0)),
            places=9,
        )
        self.assertAlmostEqual(
            float(row["yield_contribution_interposer_qty"]),
            float(target.get("yield_driven_qty", 0.0)),
            places=9,
        )

    def test_full_history_yield_sim_uses_psf_history_even_when_selected_quarter_has_no_yield_change(self) -> None:
        detail_df = pd.DataFrame(
            [
                # Selected case quarter (Q1): no local yield change.
                self._row(
                    "old_report",
                    "P1YH",
                    202601,
                    20260110,
                    100.0,
                    10.0,
                    5.0,
                    202601,
                    202601,
                    yield_soic_aggregated=0.90,
                ),
                self._row(
                    "new_report",
                    "P1YH",
                    202601,
                    20260110,
                    120.0,
                    12.0,
                    6.0,
                    202601,
                    202601,
                    yield_soic_aggregated=0.90,
                ),
                # Later quarter/months: material yield change exists in PSF full history.
                self._row(
                    "old_report",
                    "P1YH",
                    202602,
                    20260410,
                    100.0,
                    130.0,
                    65.0,
                    202604,
                    202604,
                    yield_soic_aggregated=0.80,
                ),
                self._row(
                    "new_report",
                    "P1YH",
                    202602,
                    20260410,
                    100.0,
                    110.0,
                    55.0,
                    202604,
                    202604,
                    yield_soic_aggregated=0.95,
                ),
            ]
        )
        comparison_df = self._comparison("P1YH", 202601, 10.0, 12.0)

        out_full = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(ct_simulation_window_mode="full_history"),
            case_quarter_basis="soic_output_quarter",
        )

        row = out_full.iloc[0]
        # Classification evidence remains case-quarter scoped.
        self.assertEqual(list(row["changed_yield_fields"]), [])
        self.assertEqual(str(row["yield_sim_detection_scope"]), "full_history_psf")
        self.assertTrue(bool(row["yield_sim_scope_invariant_by_psf"]))
        # Simulation evidence uses PSF full history yield changes.
        self.assertTrue(bool(row["yield_sim_enabled"]))
        self.assertIn("yield_soic_aggregated", list(row["yield_sim_changed_fields"]))

        soic_decomp_month = json.loads(str(row["decomp_soic_month_table_json"]))
        month_map = {int(x["output_month"]): x for x in soic_decomp_month}
        self.assertIn(202604, month_map)
        self.assertNotEqual(float(month_map[202604]["yield_driven_qty"]), 0.0)

    def test_soic_yield_no_change_simulation_uses_full_window(self) -> None:
        detail_df = pd.DataFrame(
            [
                self._row(
                    "old_report",
                    "P1YS",
                    202602,
                    20260215,
                    100.0,
                    100.0,
                    50.0,
                    202604,
                    202604,
                    yield_soic_aggregated=0.80,
                ),
                self._row(
                    "new_report",
                    "P1YS",
                    202602,
                    20260215,
                    100.0,
                    140.0,
                    70.0,
                    202604,
                    202604,
                    yield_soic_aggregated=0.90,
                ),
                self._row(
                    "old_report",
                    "P1YS",
                    202604,
                    20261015,
                    120.0,
                    120.0,
                    60.0,
                    202610,
                    202610,
                    yield_soic_aggregated=0.85,
                ),
                self._row(
                    "new_report",
                    "P1YS",
                    202604,
                    20261015,
                    120.0,
                    170.0,
                    85.0,
                    202610,
                    202610,
                    yield_soic_aggregated=0.95,
                ),
            ]
        )
        comparison_df = self._comparison("P1YS", 202602, 10.0, 11.0)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
            case_quarter_basis="soic_output_quarter",
        )

        row = out.iloc[0]
        self.assertTrue(bool(row["yield_sim_enabled"]))
        self.assertEqual(str(row["yield_sim_window_basis"]), "soic_out_month_full_history")
        self.assertIn("yield_soic_aggregated", list(row["yield_sim_changed_fields"]))

        soic_month_table = json.loads(str(row["yield_soic_month_table_json"]))
        month_map = {int(x["output_month"]): x for x in soic_month_table}
        self.assertIn(202604, month_map)
        self.assertIn(202610, month_map)
        self.assertAlmostEqual(float(month_map[202604]["new_sim_no_yield_qty"]), 130.0, places=6)
        self.assertAlmostEqual(float(month_map[202610]["new_sim_no_yield_qty"]), 147.0, places=6)

    def test_soic_slice_per_wafer_change_uses_old_baseline_in_yield_simulation(self) -> None:
        detail_df = pd.DataFrame(
            [
                self._row(
                    "old_report",
                    "P1YSL",
                    202602,
                    20260215,
                    100.0,
                    112.0,
                    50.0,
                    202604,
                    202604,
                    yield_soic_aggregated=0.90,
                ),
                self._row(
                    "new_report",
                    "P1YSL",
                    202602,
                    20260215,
                    100.0,
                    224.0,
                    55.0,
                    202604,
                    202604,
                    yield_soic_aggregated=0.90,
                ),
            ]
        )
        detail_df.loc[detail_df["report_name"] == "old_report", "slice_per_wafer"] = [1.0]
        detail_df.loc[detail_df["report_name"] == "new_report", "slice_per_wafer"] = [2.0]
        detail_df.loc[detail_df["report_name"] == "old_report", "soic_ndpw"] = [1.0]
        detail_df.loc[detail_df["report_name"] == "new_report", "soic_ndpw"] = [1.0]
        detail_df.loc[detail_df["report_name"] == "new_report", "cowos_required_qty"] = [100.0]
        detail_df.loc[detail_df["report_name"] == "new_report", "soic_required_qty"] = [112.0]

        comparison_df = self._comparison("P1YSL", 202602, 10.0, 11.0)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
            case_quarter_basis="soic_output_quarter",
        )

        row = out.iloc[0]
        self.assertTrue(bool(row["yield_sim_enabled"]))
        self.assertIn("slice_per_wafer", list(row["yield_sim_changed_fields"]))

        soic_month_table = json.loads(str(row["yield_soic_month_table_json"]))
        month_map = {int(x["output_month"]): x for x in soic_month_table}
        self.assertIn(202604, month_map)
        self.assertAlmostEqual(float(month_map[202604]["new_sim_no_yield_qty"]), 112.0, places=6)

    def test_soic_slice_per_wafer_below_threshold_does_not_trigger_yield_simulation(self) -> None:
        detail_df = pd.DataFrame(
            [
                self._row("old_report", "P1YSLT", 202602, 20260215, 100.0, 110.0, 55.0, 202604, 202604),
                self._row("new_report", "P1YSLT", 202602, 20260215, 100.0, 111.0, 55.5, 202604, 202604),
            ]
        )
        detail_df.loc[detail_df["report_name"] == "old_report", "slice_per_wafer"] = [1.0000]
        detail_df.loc[detail_df["report_name"] == "new_report", "slice_per_wafer"] = [1.0040]

        comparison_df = self._comparison("P1YSLT", 202602, 10.0, 11.0)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
            case_quarter_basis="soic_output_quarter",
        )

        row = out.iloc[0]
        self.assertFalse(bool(row["yield_sim_enabled"]))
        self.assertNotIn("slice_per_wafer", list(row["yield_sim_changed_fields"]))

    def test_cowos_yield_board_simulation_recomputes_full_chain(self) -> None:
        detail_df = pd.DataFrame(
            [
                self._row(
                    "old_report",
                    "P1YB",
                    202602,
                    20260215,
                    100.0,
                    407.0,
                    430.588235,
                    202604,
                    202604,
                    yield_board=0.50,
                    yield_tmp=0.80,
                    yield_ast=0.90,
                    yield_os=0.95,
                    yield_cow=0.80,
                    yield_soic_aggregated=0.90,
                    yield_interposer_bump=0.85,
                ),
                self._row(
                    "new_report",
                    "P1YB",
                    202602,
                    20260215,
                    100.0,
                    1200.0,
                    900.0,
                    202604,
                    202604,
                    yield_board=0.25,
                    yield_tmp=0.80,
                    yield_ast=0.90,
                    yield_os=0.95,
                    yield_cow=0.80,
                    yield_soic_aggregated=0.90,
                    yield_interposer_bump=0.85,
                ),
                self._row(
                    "old_report",
                    "P1YB",
                    202604,
                    20261015,
                    110.0,
                    350.0,
                    300.0,
                    202610,
                    202610,
                    yield_board=0.60,
                    yield_tmp=0.80,
                    yield_ast=0.90,
                    yield_os=0.95,
                    yield_cow=0.80,
                    yield_soic_aggregated=0.90,
                    yield_interposer_bump=0.85,
                ),
                self._row(
                    "new_report",
                    "P1YB",
                    202604,
                    20261015,
                    110.0,
                    700.0,
                    600.0,
                    202610,
                    202610,
                    yield_board=0.30,
                    yield_tmp=0.80,
                    yield_ast=0.90,
                    yield_os=0.95,
                    yield_cow=0.80,
                    yield_soic_aggregated=0.90,
                    yield_interposer_bump=0.85,
                ),
            ]
        )
        detail_df.loc[detail_df["report_name"] == "new_report", "asic_required_qty"] = [400.0, 600.0]
        detail_df.loc[detail_df["report_name"] == "new_report", "tmp_required_qty"] = [500.0, 750.0]
        detail_df.loc[detail_df["report_name"] == "new_report", "cowos_required_qty"] = [1000.0, 1200.0]
        detail_df.loc[detail_df["report_name"] == "new_report", "soic_required_qty"] = [1112.0, 1334.0]
        detail_df.loc[detail_df["report_name"] == "new_report", "slice_per_wafer"] = [1.0, 1.0]
        detail_df.loc[detail_df["report_name"] == "new_report", "soic_ndpw"] = [1.0, 1.0]
        detail_df.loc[detail_df["report_name"] == "new_report", "interposer_ndpw"] = [1.0, 1.0]

        comparison_df = self._comparison("P1YB", 202602, 5.0, 6.0)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
            case_quarter_basis="cowos_output_quarter",
        )

        row = out.iloc[0]
        self.assertTrue(bool(row["yield_sim_enabled"]))
        self.assertEqual(str(row["yield_sim_window_basis"]), "cowos_out_month_full_history")
        self.assertIn("yield_board", list(row["yield_sim_changed_fields"]))

        soic_month_table = json.loads(str(row["yield_soic_month_table_json"]))
        cowos_month_table = json.loads(str(row["yield_cowos_month_table_json"]))
        soic_map = {int(x["output_month"]): x for x in soic_month_table}
        cowos_map = {int(x["output_month"]): x for x in cowos_month_table}

        self.assertIn(202604, soic_map)
        self.assertIn(202610, soic_map)
        self.assertAlmostEqual(float(soic_map[202604]["new_sim_no_yield_qty"]), 407.0, places=6)
        self.assertAlmostEqual(float(cowos_map[202604]["new_sim_no_yield_qty"]), 366.0 / 0.85, places=6)

    def test_pure_demand_override_sets_residual_to_zero(self) -> None:
        detail_df = pd.DataFrame(
            [
                # CT unchanged, yields unchanged; small qty residual from stage rounding.
                self._row("old_report", "P1B", 202603, 20260301, 1000.0, 155.0, 481.0, 202601, 202604),
                self._row("new_report", "P1B", 202603, 20260301, 5.5, 2.0, 0.0, 202601, 202604),
            ]
        )
        comparison_df = self._comparison("P1B", 202603, 1000.0, 5.5)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
        )

        row = out.iloc[0]
        self.assertEqual(str(row["final_driver_family"]), "Demand")
        self.assertTrue(bool(row["pure_demand_override_applied"]))
        self.assertTrue(bool(row["ct_unchanged_all"]))
        self.assertTrue(bool(row["yield_unchanged_all"]))
        self.assertEqual(float(row["yield_contribution_soic_qty"]), 0.0)
        self.assertEqual(float(row["yield_contribution_interposer_qty"]), 0.0)
        self.assertEqual(float(row["ct_shift_soic_qty"]), 0.0)
        self.assertEqual(float(row["ct_shift_interposer_qty"]), 0.0)
        soic_month_map = json.loads(str(row["demand_soic_output_month_impact_map"]))
        cowos_month_map = json.loads(str(row["demand_cowos_output_month_impact_map"]))
        soic_quarter_map = json.loads(str(row["demand_soic_output_quarter_impact_map"]))
        cowos_quarter_map = json.loads(str(row["demand_cowos_output_quarter_impact_map"]))
        self.assertAlmostEqual(float(soic_month_map["202601"]), -153.0)
        self.assertAlmostEqual(float(cowos_month_map["202604"]), -481.0)
        self.assertAlmostEqual(float(soic_quarter_map["202601"]), -153.0)
        self.assertAlmostEqual(float(cowos_quarter_map["202602"]), -481.0)
        self.assertEqual(int(row["soic_top_impact_output_quarter"]), 202601)
        self.assertEqual(int(row["cowos_top_impact_output_quarter"]), 202602)
        self.assertTrue(all(isinstance(v, int) for v in soic_month_map.values()))
        self.assertTrue(all(isinstance(v, int) for v in cowos_month_map.values()))
        self.assertTrue(all(isinstance(v, int) for v in soic_quarter_map.values()))
        self.assertTrue(all(isinstance(v, int) for v in cowos_quarter_map.values()))

    def test_no_false_ct_driver_when_ct_fields_unchanged(self) -> None:
        detail_df = pd.DataFrame(
            [
                self._row("old_report", "P2", 202603, 20260301, 100.0, 10.0, 5.0, 202607, 202607),
                self._row("new_report", "P2", 202603, 20260301, 100.0, 10.0, 5.0, 202608, 202608),
            ]
        )
        comparison_df = self._comparison("P2", 202603, 100.0, 100.0)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
        )

        row = out.iloc[0]
        self.assertFalse(bool(row["ct_rule_triggered"]))
        self.assertFalse(bool(row["timing_shift_detected"]))
        self.assertNotEqual(str(row["final_driver_family"]), "CycleTime")

    def test_ct_float_noise_is_not_treated_as_ct_change(self) -> None:
        detail_df = pd.DataFrame(
            [
                self._row(
                    "old_report",
                    "P2N",
                    202603,
                    20260301,
                    100.0,
                    10.0,
                    5.0,
                    202607,
                    202607,
                    ct_cowos_weeks=6.000000000000001,
                ),
                self._row(
                    "new_report",
                    "P2N",
                    202603,
                    20260301,
                    100.0,
                    10.0,
                    5.0,
                    202607,
                    202607,
                    ct_cowos_weeks=6.0,
                ),
            ]
        )
        comparison_df = self._comparison("P2N", 202603, 100.0, 100.0)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
        )

        row = out.iloc[0]
        self.assertFalse(bool(row["ct_rule_triggered"]))
        self.assertFalse(bool(row["timing_shift_detected"]))
        stage_snapshot = json.loads(str(row["ct_stage_snapshot_json"]))
        cowos_row = [x for x in stage_snapshot if str(x.get("stage")) == "CoWoS"][0]
        self.assertEqual(float(cowos_row.get("old_ct_weeks", float("nan"))), 6.0)
        self.assertEqual(float(cowos_row.get("new_ct_weeks", float("nan"))), 6.0)
        self.assertEqual(float(cowos_row.get("delta_weeks", float("nan"))), 0.0)

    def test_ct_discrepancy_skips_case_only_with_clear_message(self) -> None:
        detail_df = pd.DataFrame(
            [
                self._row(
                    "old_report",
                    "P2D",
                    202603,
                    20260301,
                    100.0,
                    10.0,
                    5.0,
                    202607,
                    202607,
                    ct_cowos_weeks=6.0,
                ),
                self._row(
                    "old_report",
                    "P2D",
                    202603,
                    20260302,
                    100.0,
                    10.0,
                    5.0,
                    202607,
                    202607,
                    ct_cowos_weeks=7.0,
                ),
                self._row(
                    "new_report",
                    "P2D",
                    202603,
                    20260301,
                    100.0,
                    10.0,
                    5.0,
                    202607,
                    202607,
                    ct_cowos_weeks=6.0,
                ),
            ]
        )
        comparison_df = self._comparison("P2D", 202603, 100.0, 100.0)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
        )

        self.assertEqual(len(out), 1)
        row = out.iloc[0]
        self.assertEqual(str(row["final_driver_family"]), "DataIssue")
        self.assertTrue(bool(row["ct_discrepancy_detected"]))
        self.assertIn("ct value discrepancy in CoWoS stage", str(row["conclusion"]))
        self.assertEqual(float(row["ct_shift_soic_qty"]), 0.0)
        self.assertEqual(float(row["ct_shift_interposer_qty"]), 0.0)

    def test_cowos_sim_identity_when_no_ct_change(self) -> None:
        detail_df = pd.DataFrame(
            [
                self._row(
                    "old_report",
                    "P2C",
                    202602,
                    20260210,
                    100.0,
                    10.0,
                    5.0,
                    202604,
                    202604,
                    cowos_out_week="2026-04-30",
                    cowos_out_date="2026-04-30",
                    ct_board_weeks=1.0,
                    ct_tmp_weeks=1.0,
                    ct_cowos_weeks=6.0,
                    ct_cps_ubump_weeks=2.0,
                ),
                self._row(
                    "new_report",
                    "P2C",
                    202602,
                    20260210,
                    120.0,
                    12.0,
                    6.0,
                    202604,
                    202604,
                    cowos_out_week="2026-04-30",
                    cowos_out_date="2026-04-30",
                    ct_board_weeks=1.0,
                    ct_tmp_weeks=1.0,
                    ct_cowos_weeks=6.0,
                    ct_cps_ubump_weeks=2.0,
                ),
            ]
        )
        comparison_df = self._comparison("P2C", 202602, 100.0, 120.0)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
        )

        row = out.iloc[0]
        self.assertFalse(bool(row["ct_rule_triggered"]))
        cowos_month_table = json.loads(str(row["ct_cowos_month_table_json"]))
        self.assertTrue(isinstance(cowos_month_table, list))
        self.assertTrue(len(cowos_month_table) > 0)
        for item in cowos_month_table:
            self.assertAlmostEqual(
                float(item.get("new_actual_qty", 0.0)),
                float(item.get("new_sim_no_ct_qty", 0.0)),
                places=9,
            )
            self.assertAlmostEqual(float(item.get("ct_driven_qty", 0.0)), 0.0, places=9)

    def test_formula_trace_uses_direct_cowos_week_shift_text(self) -> None:
        detail_df = pd.DataFrame(
            [
                self._row(
                    "old_report",
                    "P2W",
                    202602,
                    20260210,
                    100.0,
                    10.0,
                    5.0,
                    202604,
                    202604,
                    cowos_out_week="2026-04-30",
                    cowos_out_date="2026-04-30",
                    ct_board_weeks=1.0,
                ),
                self._row(
                    "new_report",
                    "P2W",
                    202602,
                    20260210,
                    120.0,
                    12.0,
                    6.0,
                    202605,
                    202605,
                    cowos_out_week="2026-05-07",
                    cowos_out_date="2026-05-07",
                    ct_board_weeks=2.0,
                ),
            ]
        )
        comparison_df = self._comparison("P2W", 202602, 100.0, 120.0)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
        )
        row = out.iloc[0]
        formula_trace = json.loads(str(row["ct_formula_trace_json"]))
        text = " ".join(str(x) for x in formula_trace)
        self.assertIn("sim_cowos_out_week = cowos_out_week", text)
        self.assertNotIn("interposer path keeps Sunday-normalized", text)

    def test_yield_tmp_decomposition_detected(self) -> None:
        detail_df = pd.DataFrame(
            [
                self._row(
                    "old_report",
                    "P3",
                    202603,
                    202615,
                    100.0,
                    10.0,
                    5.0,
                    202607,
                    202607,
                    yield_tmp=0.90,
                    yield_ft=0.90,
                ),
                self._row(
                    "new_report",
                    "P3",
                    202603,
                    202615,
                    110.0,
                    12.0,
                    5.8,
                    202607,
                    202607,
                    yield_tmp=0.99,
                    yield_ft=0.99,
                ),
            ]
        )
        comparison_df = self._comparison("P3", 202603, 100.0, 110.0)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
        )

        row = out.iloc[0]
        self.assertEqual(str(row["final_driver_family"]), "Yield")
        self.assertEqual(str(row["primary_driver_stage"]), "TMP")
        self.assertIn("yield_tmp", row["changed_yield_fields"])
        self.assertIn("yield_ft", row["changed_yield_fields"])
        self.assertIn(202615, row["changed_yield_weeks"])

    def test_ndpw_dpw_changes_are_treated_as_yield_events(self) -> None:
        old_row = self._row(
            "old_report",
            "PNDPW",
            202603,
            20260301,
            100.0,
            10.0,
            5.0,
            202607,
            202607,
        )
        new_row = self._row(
            "new_report",
            "PNDPW",
            202603,
            20260301,
            100.0,
            10.0,
            5.0,
            202607,
            202607,
        )
        old_row.update({"soic_ndpw": 30.0, "interposer_ndpw": 10.0, "ivr_out_month": 202607, "ivr_dpw": 22.0})
        new_row.update({"soic_ndpw": 33.0, "interposer_ndpw": 12.0, "ivr_out_month": 202607, "ivr_dpw": 24.0})

        detail_df = pd.DataFrame([old_row, new_row])
        comparison_df = self._comparison("PNDPW", 202603, 100.0, 100.0)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
        )

        row = out.iloc[0]
        self.assertTrue(bool(row["yield_rule_triggered"]))
        self.assertIn("soic_ndpw", row["changed_yield_fields"])
        self.assertIn("interposer_ndpw", row["changed_yield_fields"])
        self.assertIn("ivr_dpw", row["changed_yield_fields"])

    def test_mixed_demand_yield_ranks_demand_primary_when_yield_minor(self) -> None:
        detail_df = pd.DataFrame(
            [
                self._row(
                    "old_report",
                    "P4",
                    202603,
                    20260301,
                    100.0,
                    10.0,
                    5.0,
                    202607,
                    202607,
                    yield_board=0.98,
                ),
                self._row(
                    "new_report",
                    "P4",
                    202603,
                    20260301,
                    120.0,
                    12.0,
                    6.0,
                    202607,
                    202607,
                    yield_board=0.97,
                ),
            ]
        )
        comparison_df = self._comparison("P4", 202603, 100.0, 120.0)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
        )

        row = out.iloc[0]
        self.assertEqual(str(row["final_driver_family"]), "Mixed")
        self.assertEqual(str(row["primary_driver_family"]), "Demand")
        self.assertEqual(str(row["secondary_driver_family"]), "Yield")

    def test_mixed_ct_demand_detected_and_ranked(self) -> None:
        detail_df = pd.DataFrame(
            [
                self._row(
                    "old_report",
                    "P5",
                    202602,
                    20260215,
                    100.0,
                    10.0,
                    5.0,
                    202604,
                    202604,
                    soic_out_week="2026-04-27",
                    soic_out_date="2026-04-27",
                    cowos_out_week="2026-04-27",
                    cowos_out_date="2026-04-27",
                    ct_board_weeks=1.0,
                ),
                self._row(
                    "new_report",
                    "P5",
                    202602,
                    20260215,
                    120.0,
                    12.0,
                    6.0,
                    202605,
                    202605,
                    soic_out_week="2026-05-31",
                    soic_out_date="2026-05-31",
                    cowos_out_week="2026-05-31",
                    cowos_out_date="2026-05-31",
                    ct_board_weeks=2.0,
                ),
            ]
        )
        comparison_df = self._comparison("P5", 202602, 100.0, 120.0)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
        )

        row = out.iloc[0]
        self.assertEqual(str(row["final_driver_family"]), "Mixed")
        self.assertTrue(bool(row["ct_rule_triggered"]))
        self.assertTrue(bool(row["timing_shift_detected"]))
        self.assertIn(str(row["primary_driver_family"]), {"CycleTime", "Demand"})
        self.assertIn(str(row["secondary_driver_family"]), {"CycleTime", "Demand"})

    def test_mixed_ct_yield_decomposition_formulas_and_top_contributor(self) -> None:
        detail_df = pd.DataFrame(
            [
                self._row(
                    "old_report",
                    "P5Y",
                    202602,
                    20260215,
                    100.0,
                    10.0,
                    5.0,
                    202604,
                    202604,
                    soic_out_week="2026-04-27",
                    soic_out_date="2026-04-27",
                    cowos_out_week="2026-04-27",
                    cowos_out_date="2026-04-27",
                    yield_board=0.94,
                    ct_board_weeks=2.0,
                ),
                self._row(
                    "new_report",
                    "P5Y",
                    202602,
                    20260215,
                    120.0,
                    12.0,
                    6.0,
                    202605,
                    202605,
                    soic_out_week="2026-05-31",
                    soic_out_date="2026-05-31",
                    cowos_out_week="2026-05-31",
                    cowos_out_date="2026-05-31",
                    yield_board=1.00,
                    ct_board_weeks=3.0,
                ),
            ]
        )
        comparison_df = self._comparison("P5Y", 202602, 10.0, 12.0)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
            case_quarter_basis="soic_output_quarter",
        )

        row = out.iloc[0]
        self.assertTrue(bool(row["ct_rule_triggered"]))
        self.assertTrue(bool(row["yield_rule_triggered"]))

        month_table = json.loads(str(row["decomp_soic_month_table_json"]))
        self.assertTrue(isinstance(month_table, list))
        self.assertTrue(len(month_table) > 0)
        for item in month_table:
            ct_driven = float(item.get("ct_driven_qty", 0.0))
            yield_driven = float(item.get("yield_driven_qty", 0.0))
            demand_driven = float(item.get("demand_driven_qty", 0.0))
            old_qty = float(item.get("old_qty", 0.0))
            new_actual = float(item.get("new_actual_qty", 0.0))
            new_sim_no_ct = float(item.get("new_sim_no_ct_qty", 0.0))
            new_sim_no_yield = float(item.get("new_sim_no_yield_qty", 0.0))

            self.assertAlmostEqual(ct_driven, new_actual - new_sim_no_ct, places=9)
            self.assertAlmostEqual(yield_driven, new_sim_no_ct - new_sim_no_yield, places=9)
            self.assertAlmostEqual(demand_driven, new_actual - old_qty - ct_driven - yield_driven, places=9)

        quarter_table = json.loads(str(row["decomp_soic_quarter_table_json"]))
        self.assertTrue(isinstance(quarter_table, list))
        self.assertTrue(len(quarter_table) > 0)
        for item in quarter_table:
            demand_abs = abs(float(item.get("demand_driven_qty", 0.0)))
            ct_abs = abs(float(item.get("ct_driven_qty", 0.0)))
            yield_abs = abs(float(item.get("yield_driven_qty", 0.0)))
            top = str(item.get("top_contributor_family", ""))

            max_abs = max(demand_abs, ct_abs, yield_abs)
            if max_abs <= 1e-9:
                expected = "None"
            elif abs(demand_abs - max_abs) <= 1e-9:
                expected = "Demand"
            elif abs(ct_abs - max_abs) <= 1e-9:
                expected = "CycleTime"
            else:
                expected = "Yield"
            self.assertEqual(top, expected)

    def test_decomposition_top_contributor_is_none_when_all_drivers_are_zero(self) -> None:
        ct_shift = {
            "ct_soic_month_table": [
                {
                    "output_month": 202604,
                    "old_qty": 100.0,
                    "new_actual_qty": 100.0,
                    "new_sim_no_ct_qty": 100.0,
                    "ct_driven_qty": 0.0,
                }
            ],
            "ct_cowos_month_table": [],
            "ct_ivr_month_table": [],
            "simulation_window_mode": "adjacent",
        }
        yield_sim = {
            "yield_sim_enabled": True,
            "yield_soic_month_table_ct_aligned": [
                {"output_month": 202604, "new_sim_no_yield_qty": 100.0}
            ],
            "yield_cowos_month_table_ct_aligned": [],
            "yield_ivr_month_table_ct_aligned": [],
        }
        payload = _build_decomposition_payload(
            ct_shift,
            yield_sim,
            selected_case_quarter=202602,
            demand_delta_pct=0.0,
            minor_demand_threshold=0.01,
        )

        quarter_table = payload.get("decomp_soic_quarter_table", [])
        self.assertTrue(isinstance(quarter_table, list))
        self.assertEqual(len(quarter_table), 1)
        item = quarter_table[0]
        self.assertAlmostEqual(float(item.get("demand_driven_qty", 0.0)), 0.0, places=9)
        self.assertAlmostEqual(float(item.get("ct_driven_qty", 0.0)), 0.0, places=9)
        self.assertAlmostEqual(float(item.get("yield_driven_qty", 0.0)), 0.0, places=9)
        self.assertEqual(str(item.get("top_contributor_family")), "None")

        top_map = payload.get("decomp_soic_top_contributor_by_quarter", {})
        self.assertEqual(top_map.get("202602"), "None")
        ignored_map = payload.get("decomp_soic_demand_residual_ignored_by_quarter", {})
        self.assertEqual(ignored_map, {})

    def test_decomposition_reallocates_all_demand_residual_to_yield_when_zero_demand_and_zero_ct(self) -> None:
        ct_shift = {
            "ct_soic_month_table": [
                {
                    "output_month": 202604,
                    "old_qty": 100.0,
                    "new_actual_qty": 100.0,
                    "new_sim_no_ct_qty": 100.0,
                    "ct_driven_qty": 0.0,
                }
            ],
            "ct_cowos_month_table": [],
            "ct_ivr_month_table": [],
            "simulation_window_mode": "adjacent",
        }
        yield_sim = {
            "yield_sim_enabled": True,
            "yield_soic_month_table_ct_aligned": [
                {"output_month": 202604, "new_sim_no_yield_qty": 99.76811594202899}
            ],
            "yield_cowos_month_table_ct_aligned": [],
            "yield_ivr_month_table_ct_aligned": [],
        }
        payload = _build_decomposition_payload(
            ct_shift,
            yield_sim,
            selected_case_quarter=202602,
            demand_delta_pct=0.0,
            minor_demand_threshold=0.01,
        )

        quarter_table = payload.get("decomp_soic_quarter_table", [])
        self.assertEqual(len(quarter_table), 1)
        item = quarter_table[0]
        # Full residual is reallocated from demand to yield at month level.
        self.assertAlmostEqual(float(item.get("demand_driven_qty", 0.0)), 0.0, places=9)
        self.assertAlmostEqual(float(item.get("ct_driven_qty", 0.0)), 0.0, places=9)
        self.assertAlmostEqual(float(item.get("yield_driven_qty", 0.0)), 0.0, places=9)
        self.assertEqual(str(item.get("top_contributor_family")), "None")

        ignored_map = payload.get("decomp_soic_demand_residual_ignored_by_quarter", {})
        self.assertEqual(ignored_map, {})

    def test_decomposition_does_not_reallocate_when_yield_sim_row_missing(self) -> None:
        ct_shift = {
            "ct_soic_month_table": [
                {
                    "output_month": 202604,
                    "old_qty": 100.0,
                    "new_actual_qty": 120.0,
                    "new_sim_no_ct_qty": 120.0,
                    "ct_driven_qty": 0.0,
                }
            ],
            "ct_cowos_month_table": [],
            "ct_ivr_month_table": [],
            "simulation_window_mode": "adjacent",
        }
        yield_sim = {
            "yield_sim_enabled": True,
            "yield_soic_month_table_ct_aligned": [],
            "yield_cowos_month_table_ct_aligned": [],
            "yield_ivr_month_table_ct_aligned": [],
        }
        payload = _build_decomposition_payload(
            ct_shift,
            yield_sim,
            selected_case_quarter=202602,
            demand_delta_pct=0.0,
            minor_demand_threshold=0.01,
        )

        quarter_table = payload.get("decomp_soic_quarter_table", [])
        self.assertEqual(len(quarter_table), 1)
        item = quarter_table[0]
        self.assertAlmostEqual(float(item.get("demand_driven_qty", 0.0)), 20.0, places=9)
        self.assertAlmostEqual(float(item.get("ct_driven_qty", 0.0)), 0.0, places=9)
        self.assertAlmostEqual(float(item.get("yield_driven_qty", 0.0)), 0.0, places=9)

    def test_decomposition_does_not_reallocate_tiny_residual_when_ct_nonzero(self) -> None:
        ct_shift = {
            "ct_soic_month_table": [
                {
                    "output_month": 202604,
                    "old_qty": 100.0,
                    "new_actual_qty": 100.0,
                    "new_sim_no_ct_qty": 99.995,
                    "ct_driven_qty": 0.005,
                }
            ],
            "ct_cowos_month_table": [],
            "ct_ivr_month_table": [],
            "simulation_window_mode": "adjacent",
        }
        yield_sim = {
            "yield_sim_enabled": True,
            "yield_soic_month_table_ct_aligned": [
                {"output_month": 202604, "new_sim_no_yield_qty": 99.99}
            ],
            "yield_cowos_month_table_ct_aligned": [],
            "yield_ivr_month_table_ct_aligned": [],
        }
        payload = _build_decomposition_payload(
            ct_shift,
            yield_sim,
            selected_case_quarter=202602,
            demand_delta_pct=0.0,
            minor_demand_threshold=0.01,
        )

        quarter_table = payload.get("decomp_soic_quarter_table", [])
        self.assertEqual(len(quarter_table), 1)
        item = quarter_table[0]
        self.assertAlmostEqual(float(item.get("demand_driven_qty", 0.0)), -0.01, places=9)
        self.assertAlmostEqual(float(item.get("ct_driven_qty", 0.0)), 0.005, places=9)
        self.assertAlmostEqual(float(item.get("yield_driven_qty", 0.0)), 0.005, places=9)

    def test_decomposition_does_not_ignore_tiny_demand_residual_when_demand_delta_nonzero(self) -> None:
        ct_shift = {
            "ct_soic_month_table": [
                {
                    "output_month": 202604,
                    "old_qty": 100.0,
                    "new_actual_qty": 100.0,
                    "new_sim_no_ct_qty": 100.0,
                    "ct_driven_qty": 0.0,
                }
            ],
            "ct_cowos_month_table": [],
            "ct_ivr_month_table": [],
            "simulation_window_mode": "adjacent",
        }
        yield_sim = {
            "yield_sim_enabled": True,
            "yield_soic_month_table_ct_aligned": [
                {"output_month": 202604, "new_sim_no_yield_qty": 99.995}
            ],
            "yield_cowos_month_table_ct_aligned": [],
            "yield_ivr_month_table_ct_aligned": [],
        }
        payload = _build_decomposition_payload(
            ct_shift,
            yield_sim,
            selected_case_quarter=202602,
            demand_delta_pct=0.01,
            minor_demand_threshold=0.01,
        )

        quarter_table = payload.get("decomp_soic_quarter_table", [])
        self.assertEqual(len(quarter_table), 1)
        item = quarter_table[0]
        self.assertEqual(str(item.get("top_contributor_family")), "Demand")
        ignored_map = payload.get("decomp_soic_demand_residual_ignored_by_quarter", {})
        self.assertEqual(ignored_map, {})

    def test_decomposition_excludes_demand_top_family_when_demand_delta_is_zero(self) -> None:
        ct_shift = {
            "ct_soic_month_table": [
                {
                    "output_month": 202604,
                    "old_qty": 100.0,
                    "new_actual_qty": 120.0,
                    "new_sim_no_ct_qty": 120.0,
                    "ct_driven_qty": 0.0,
                }
            ],
            "ct_cowos_month_table": [],
            "ct_ivr_month_table": [],
            "simulation_window_mode": "adjacent",
        }
        yield_sim = {
            "yield_sim_enabled": True,
            "yield_soic_month_table_ct_aligned": [
                {"output_month": 202604, "new_sim_no_yield_qty": 120.0}
            ],
            "yield_cowos_month_table_ct_aligned": [],
            "yield_ivr_month_table_ct_aligned": [],
        }
        payload = _build_decomposition_payload(
            ct_shift,
            yield_sim,
            selected_case_quarter=202602,
            demand_delta_pct=0.0,
            minor_demand_threshold=0.01,
        )

        quarter_table = payload.get("decomp_soic_quarter_table", [])
        self.assertEqual(len(quarter_table), 1)
        item = quarter_table[0]
        self.assertAlmostEqual(float(item.get("demand_driven_qty", 0.0)), 20.0, places=9)
        self.assertEqual(str(item.get("top_contributor_family")), "None")

        ignored_map = payload.get("decomp_soic_demand_residual_ignored_by_quarter", {})
        self.assertEqual(ignored_map.get("202602"), True)

    def test_cps_ubump_ct_change_impacts_soic_only(self) -> None:
        detail_df = pd.DataFrame(
            [
                self._row(
                    "old_report",
                    "P6",
                    202602,
                    20260215,
                    100.0,
                    10.0,
                    5.0,
                    202604,
                    202604,
                    soic_out_week="2026-04-27",
                    soic_out_date="2026-04-27",
                    cowos_out_week="2026-04-27",
                    cowos_out_date="2026-04-27",
                    ct_cps_ubump_weeks=2.0,
                ),
                self._row(
                    "new_report",
                    "P6",
                    202602,
                    20260215,
                    120.0,
                    12.0,
                    6.0,
                    202605,
                    202604,
                    soic_out_week="2026-05-31",
                    soic_out_date="2026-05-31",
                    cowos_out_week="2026-04-27",
                    cowos_out_date="2026-04-27",
                    ct_cps_ubump_weeks=3.0,
                ),
            ]
        )
        comparison_df = self._comparison("P6", 202602, 100.0, 120.0)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
        )

        row = out.iloc[0]
        self.assertTrue(bool(row["ct_rule_triggered"]))
        self.assertIn("CPS_Ubump", list(row["ct_changed_stages"]))
        self.assertTrue(bool(row["ct_impacts_soic"]))
        self.assertFalse(bool(row["ct_impacts_interposer"]))
        self.assertGreater(float(row["ct_shift_soic_qty"]), 0.0)
        self.assertEqual(float(row["ct_shift_interposer_qty"]), 0.0)
        soic_month_table = json.loads(str(row["ct_soic_month_table_json"]))
        cowos_month_table = json.loads(str(row["ct_cowos_month_table_json"]))
        formula_trace = json.loads(str(row["ct_formula_trace_json"]))
        self.assertTrue(isinstance(soic_month_table, list))
        self.assertTrue(isinstance(cowos_month_table, list))
        self.assertTrue(isinstance(formula_trace, list))
        self.assertTrue(any("ct_driven_qty(month)" in str(x) for x in formula_trace))

    def test_cowos_explanation_hides_ct_timing_shift_when_ct_impacts_soic_only(self) -> None:
        detail_df = pd.DataFrame(
            [
                self._row(
                    "old_report",
                    "P6CX",
                    202602,
                    20260215,
                    100.0,
                    10.0,
                    5.0,
                    202604,
                    202604,
                    soic_out_week="2026-04-27",
                    soic_out_date="2026-04-27",
                    cowos_out_week="2026-04-27",
                    cowos_out_date="2026-04-27",
                    ct_cps_ubump_weeks=2.0,
                ),
                self._row(
                    "new_report",
                    "P6CX",
                    202602,
                    20260215,
                    120.0,
                    12.0,
                    6.0,
                    202605,
                    202604,
                    soic_out_week="2026-05-31",
                    soic_out_date="2026-05-31",
                    cowos_out_week="2026-04-27",
                    cowos_out_date="2026-04-27",
                    ct_cps_ubump_weeks=3.0,
                ),
            ]
        )
        comparison_df = self._comparison("P6CX", 202602, 100.0, 120.0)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
            case_quarter_basis="cowos_output_quarter",
        )

        row = out.iloc[0]
        explanation = str(row["explanation"])
        self.assertTrue(bool(row["ct_impacts_soic"]))
        self.assertFalse(bool(row["ct_impacts_interposer"]))
        self.assertGreater(float(row["ct_shift_soic_qty"]), 0.0)
        self.assertEqual(float(row["ct_shift_interposer_qty"]), 0.0)
        self.assertNotIn("CT timing shift detected:", explanation)
        self.assertNotIn("No CT timing-shift root-cause evidence detected.", explanation)

    def test_cowos_family_none_when_interposer_contributions_all_zero(self) -> None:
        detail_df = pd.DataFrame(
            [
                self._row(
                    "old_report",
                    "P6CN",
                    202602,
                    20260215,
                    100.0,
                    10.0,
                    5.0,
                    202604,
                    202604,
                    soic_out_week="2026-04-27",
                    soic_out_date="2026-04-27",
                    cowos_out_week="2026-04-27",
                    cowos_out_date="2026-04-27",
                    ct_cps_ubump_weeks=2.0,
                ),
                self._row(
                    "new_report",
                    "P6CN",
                    202602,
                    20260215,
                    100.0,
                    10.0,
                    5.0,
                    202605,
                    202604,
                    soic_out_week="2026-05-31",
                    soic_out_date="2026-05-31",
                    cowos_out_week="2026-04-27",
                    cowos_out_date="2026-04-27",
                    ct_cps_ubump_weeks=3.0,
                ),
            ]
        )
        comparison_df = self._comparison("P6CN", 202602, 100.0, 100.0)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
            case_quarter_basis="cowos_output_quarter",
        )

        row = out.iloc[0]
        self.assertTrue(bool(row["ct_rule_triggered"]))
        self.assertIn("CPS_Ubump", list(row["ct_changed_stages"]))
        self.assertFalse(bool(row["ct_impacts_interposer"]))
        self.assertEqual(float(row["ct_shift_interposer_qty"]), 0.0)
        self.assertEqual(str(row["final_driver_family"]), "None")
        self.assertEqual(str(row["primary_driver_family"]), "None")
        self.assertEqual(str(row["secondary_driver_family"]), "None")

    def test_cowos_family_uses_interposer_contribution_even_when_ct_rule_triggers(self) -> None:
        detail_df = pd.DataFrame(
            [
                self._row(
                    "old_report",
                    "P6CD",
                    202602,
                    20260215,
                    100.0,
                    10.0,
                    5.0,
                    202604,
                    202604,
                    soic_out_week="2026-04-27",
                    soic_out_date="2026-04-27",
                    cowos_out_week="2026-04-27",
                    cowos_out_date="2026-04-27",
                    ct_cps_ubump_weeks=2.0,
                ),
                self._row(
                    "new_report",
                    "P6CD",
                    202602,
                    20260215,
                    120.0,
                    12.0,
                    6.0,
                    202605,
                    202604,
                    soic_out_week="2026-05-31",
                    soic_out_date="2026-05-31",
                    cowos_out_week="2026-04-27",
                    cowos_out_date="2026-04-27",
                    ct_cps_ubump_weeks=3.0,
                ),
            ]
        )
        comparison_df = self._comparison("P6CD", 202602, 100.0, 120.0)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
            case_quarter_basis="cowos_output_quarter",
        )

        row = out.iloc[0]
        self.assertTrue(bool(row["ct_rule_triggered"]))
        self.assertFalse(bool(row["ct_impacts_interposer"]))
        self.assertEqual(float(row["ct_shift_interposer_qty"]), 0.0)
        self.assertGreater(abs(float(row["demand_contribution_interposer_qty"])), 0.0)
        self.assertEqual(str(row["final_driver_family"]), "Demand")
        self.assertEqual(str(row["primary_driver_family"]), "Demand")
        self.assertEqual(str(row["secondary_driver_family"]), "None")

    def test_soic_explanation_shows_ct_timing_shift_when_ct_impacts_soic(self) -> None:
        detail_df = pd.DataFrame(
            [
                self._row(
                    "old_report",
                    "P6SX",
                    202602,
                    20260215,
                    100.0,
                    10.0,
                    5.0,
                    202604,
                    202604,
                    soic_out_week="2026-04-27",
                    soic_out_date="2026-04-27",
                    cowos_out_week="2026-04-27",
                    cowos_out_date="2026-04-27",
                    ct_cps_ubump_weeks=2.0,
                ),
                self._row(
                    "new_report",
                    "P6SX",
                    202602,
                    20260215,
                    120.0,
                    12.0,
                    6.0,
                    202605,
                    202604,
                    soic_out_week="2026-05-31",
                    soic_out_date="2026-05-31",
                    cowos_out_week="2026-04-27",
                    cowos_out_date="2026-04-27",
                    ct_cps_ubump_weeks=3.0,
                ),
            ]
        )
        comparison_df = self._comparison("P6SX", 202602, 100.0, 120.0)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
            case_quarter_basis="soic_output_quarter",
        )

        row = out.iloc[0]
        explanation = str(row["explanation"])
        self.assertTrue(bool(row["ct_impacts_soic"]))
        self.assertGreater(float(row["ct_shift_soic_qty"]), 0.0)
        self.assertIn("CT timing shift detected:", explanation)
        self.assertNotIn("No CT timing-shift root-cause evidence detected.", explanation)

    def test_egu_signals_use_selected_output_quarter_average(self) -> None:
        detail_df = pd.DataFrame(
            [
                # Old selected SOIC output quarter rows (202602).
                self._row("old_report", "P7E", 202601, 20260101, 100.0, 10.0, 5.0, 202604, 202604),
                self._row("old_report", "P7E", 202601, 20260102, 300.0, 10.0, 10.0, 202604, 202604),
                # New selected SOIC output quarter rows (202602).
                self._row("new_report", "P7E", 202601, 20260101, 100.0, 8.0, 4.0, 202604, 202604),
                self._row("new_report", "P7E", 202601, 20260102, 300.0, 12.0, 12.0, 202604, 202604),
            ]
        )
        comparison_df = self._comparison("P7E", 202602, 10.0, 12.0)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
            case_quarter_basis="soic_output_quarter",
        )

        row = out.iloc[0]
        self.assertAlmostEqual(float(row["old_soic_egu"]), 20.0, places=9)
        self.assertAlmostEqual(float(row["new_soic_egu"]), 18.75, places=9)
        self.assertAlmostEqual(float(row["soic_egu_delta_abs"]), -1.25, places=9)
        self.assertAlmostEqual(float(row["soic_egu_delta_pct"]), -0.0625, places=9)
        self.assertAlmostEqual(float(row["old_cowos_egu"]), 25.0, places=9)
        self.assertAlmostEqual(float(row["new_cowos_egu"]), 25.0, places=9)
        self.assertAlmostEqual(float(row["cowos_egu_delta_abs"]), 0.0, places=9)

    def test_egu_abs_delta_is_numeric_when_old_baseline_is_zero(self) -> None:
        detail_df = pd.DataFrame(
            [
                self._row("old_report", "P7EZ", 202601, 20260101, 0.0, 10.0, 10.0, 202604, 202604),
                self._row("new_report", "P7EZ", 202601, 20260101, 100.0, 10.0, 10.0, 202604, 202604),
            ]
        )
        comparison_df = self._comparison("P7EZ", 202602, 0.0, 10.0)

        out = run_rca_for_all_flagged_cases(
            detail_df=detail_df,
            comparison_df=comparison_df,
            old_report_name="old_report",
            new_report_name="new_report",
            config=RCAConfig(),
            case_quarter_basis="soic_output_quarter",
        )

        row = out.iloc[0]
        self.assertAlmostEqual(float(row["old_soic_egu"]), 0.0, places=9)
        self.assertAlmostEqual(float(row["new_soic_egu"]), 10.0, places=9)
        self.assertAlmostEqual(float(row["soic_egu_delta_abs"]), 10.0, places=9)
        self.assertTrue(math.isnan(float(row["soic_egu_delta_pct"])))

    def test_ivr_basis_scoped_family_override_returns_mixed_for_multiple_non_zero(self) -> None:
        out = _classify_family_from_contribution_for_basis(
            {
                "demand_contribution_ivr_wafer": 24.72,
                "yield_contribution_ivr_wafer": -12.1,
                "ct_shift_ivr_qty": 19.3,
            },
            case_quarter_basis="ivr_output_quarter",
        )

        self.assertIsNotNone(out)
        assert out is not None
        self.assertEqual(str(out["final_driver_family"]), "Mixed")
        self.assertEqual(set(out["detected_families"]), {"Demand", "Yield", "CycleTime"})

    def test_ivr_basis_scoped_family_override_returns_none_when_all_zero(self) -> None:
        out = _classify_family_from_contribution_for_basis(
            {
                "demand_contribution_ivr_wafer": 0.0,
                "yield_contribution_ivr_wafer": 0.0,
                "ct_shift_ivr_qty": 0.0,
            },
            case_quarter_basis="ivr_output_quarter",
        )

        self.assertIsNotNone(out)
        assert out is not None
        self.assertEqual(str(out["final_driver_family"]), "None")
        self.assertEqual(list(out["detected_families"]), [])

    def test_zero_demand_gate_rebuilds_classification_without_demand(self) -> None:
        out = _apply_zero_demand_gate_to_classification(
            {"detected_families": ["Demand", "Yield", "CycleTime"], "final_driver_family": "Mixed"}
        )

        self.assertEqual(str(out["final_driver_family"]), "Mixed")
        self.assertEqual(list(out["detected_families"]), ["Yield", "CycleTime"])

    def test_zero_demand_gate_returns_none_when_demand_only_detected(self) -> None:
        out = _apply_zero_demand_gate_to_classification(
            {"detected_families": ["Demand"], "final_driver_family": "Demand"}
        )

        self.assertEqual(str(out["final_driver_family"]), "None")
        self.assertEqual(list(out["detected_families"]), [])

    def test_ivr_mixed_ranking_uses_abs_ivr_contribution_for_primary_secondary(self) -> None:
        classification = _classify_family_from_contribution_for_basis(
            {
                "demand_contribution_ivr_wafer": 24.72,
                "yield_contribution_ivr_wafer": -12.1,
                "ct_shift_ivr_qty": 19.3,
            },
            case_quarter_basis="ivr_output_quarter",
        )

        self.assertIsNotNone(classification)
        assert classification is not None

        ranked = assign_primary_secondary_by_contribution(
            classification=classification,
            contribution={
                "demand_contribution_ivr_wafer": 24.72,
                "yield_contribution_ivr_wafer": -12.1,
                "ct_shift_ivr_qty": 19.3,
            },
            stage_hints={"Demand": "demand", "Yield": "IVR", "CycleTime": "IVR_Out"},
            config=RCAConfig(),
            case_quarter_basis="ivr_output_quarter",
        )

        self.assertEqual(str(ranked["primary_driver_family"]), "Demand")
        self.assertEqual(str(ranked["secondary_driver_family"]), "CycleTime")
        self.assertEqual(str(ranked["primary_driver_stage"]), "demand")
        self.assertEqual(str(ranked["secondary_driver_stage"]), "IVR_Out")


if __name__ == "__main__":
    unittest.main()
