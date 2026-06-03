"""Unit tests for RCA explanation text formatting."""

from __future__ import annotations

import unittest

from src.rca_explain import build_explanation


class TestRCAExplainFormatting(unittest.TestCase):
    def _evidence(self, case_quarter_basis: str) -> dict[str, object]:
        return {
            "case_quarter_basis": case_quarter_basis,
            "primary_driver_family": "Mixed",
            "primary_driver_stage": "TMP",
            "secondary_driver_family": "Yield",
            "secondary_driver_stage": "OS",
            "demand_delta_pct": 0.1,
            "soic_qty_delta_pct": 0.1,
            "interposer_qty_delta_pct": 0.1,
            "ivr_wafer_delta_pct": 0.1,
            "soic_egu_delta_pct": 0.05,
            "cowos_egu_delta_pct": 0.04,
            "changed_ct_fields": ["ct_tmp_weeks"],
            "ct_changed_stages": ["TMP"],
            "ct_stage_delta_weeks_json": '{"TMP": 1.0}',
            "ct_impacts_soic": True,
            "ct_impacts_interposer": True,
            "ct_impacts_ivr": True,
            "changed_yield_fields": ["yield_tmp"],
            "changed_yield_weeks": [20260101],
            "ct_shift_weeks_soic": 1.0,
            "ct_shift_weeks_interposer": 1.0,
            "ct_shift_weeks_ivr": 1.0,
            "soic_shift_from_month": 202601,
            "soic_shift_to_month": 202602,
            "soic_shift_direction": "later",
            "cowos_shift_from_month": 202601,
            "cowos_shift_to_month": 202602,
            "cowos_shift_direction": "later",
            "ivr_shift_from_month": 202601,
            "ivr_shift_to_month": 202602,
            "ivr_shift_direction": "later",
            "demand_contribution_soic_qty": 10.0,
            "yield_contribution_soic_qty": 1.0,
            "ct_shift_soic_qty": 2.0,
            "demand_contribution_interposer_qty": 10.0,
            "yield_contribution_interposer_qty": 1.0,
            "ct_shift_interposer_qty": 2.0,
            "demand_contribution_ivr_wafer": 10.0,
            "yield_contribution_ivr_wafer": 1.0,
            "ct_shift_ivr_qty": 2.0,
            "decomp_soic_top_contributor_by_quarter": {"202601": "Demand"},
            "decomp_cowos_top_contributor_by_quarter": {"202601": "Demand"},
            "decomp_ivr_top_contributor_by_quarter": {"202601": "Demand"},
            "decomp_compute_scope": "full_history",
            "decomp_scope_invariant_by_psf": True,
            "yield_sim_detection_scope": "full_history_psf",
            "yield_sim_scope_invariant_by_psf": True,
            "decomp_formula_trace_json": '["dummy"]',
            "conclusion": "ok",
        }

    def test_hides_scope_and_decomposition_lines_and_splits_ct_stage_line(self) -> None:
        bases = [
            "soic_output_quarter",
            "cowos_output_quarter",
            "ivr_output_quarter",
            "demand_quarter",
        ]

        for basis in bases:
            with self.subTest(case_quarter_basis=basis):
                explanation = build_explanation(
                    psf="P1",
                    quarter_code=202601,
                    evidence=self._evidence(basis),
                )
                lines = explanation.splitlines()

                self.assertNotIn("Decomposition compute scope:", explanation)
                self.assertNotIn("Yield simulation detection scope:", explanation)
                self.assertNotIn("Decomposition formulas:", explanation)
                self.assertTrue(any(line.startswith("- CT stage delta weeks:") for line in lines))
                self.assertTrue(any(line.startswith("- Changed yield fields:") for line in lines))
                self.assertTrue(any(line.startswith("- Changed yield weeks:") for line in lines))
                self.assertFalse(
                    any(
                        ("Changed CT fields:" in line and "CT stage delta weeks:" in line)
                        for line in lines
                    )
                )
                self.assertFalse(
                    any(
                        ("Changed yield fields:" in line and "Changed yield weeks:" in line)
                        for line in lines
                    )
                )

    def test_shows_demand_residual_note_when_decomp_labeling_ignores_tiny_demand(self) -> None:
        evidence = self._evidence("soic_output_quarter")
        evidence["demand_delta_pct"] = 0.0
        evidence["decomp_soic_demand_residual_ignored_by_quarter"] = {"202601": True}

        explanation = build_explanation(psf="P1", quarter_code=202601, evidence=evidence)

        self.assertIn("simulation residual", explanation)
        self.assertIn("SOIC output quarter(s): 202601", explanation)


if __name__ == "__main__":
    unittest.main()
