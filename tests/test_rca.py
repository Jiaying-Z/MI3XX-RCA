"""Unit tests for rule-based Phase 2 RCA engine."""

from __future__ import annotations

import json
import unittest

import pandas as pd

from src.rca_config import RCAConfig
from src.rca_engine import run_rca_for_all_flagged_cases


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
        self.assertNotIn("Top impacted output quarter", explanation)
        self.assertNotIn("CT simulation formulas", explanation)
        self.assertIn("Demand impact by SOIC output month", explanation)
        self.assertIn("Demand impact by SOIC output quarter", explanation)
        self.assertNotIn("Demand impact by COWOS output month", explanation)
        self.assertNotIn("Demand impact by COWOS output quarter", explanation)
        self.assertNotIn("and Interposer impact in output quarter", conclusion)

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


if __name__ == "__main__":
    unittest.main()
