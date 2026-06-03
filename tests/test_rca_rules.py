"""Unit tests for primary/secondary assignment rules."""

from __future__ import annotations

import unittest

from src.rca_config import RCAConfig
from src.rca_rules import assign_primary_secondary_by_contribution


class TestRCARules(unittest.TestCase):
    def test_assign_primary_secondary_uses_soic_contribution_for_soic_trigger(self) -> None:
        out = assign_primary_secondary_by_contribution(
            classification={"detected_families": ["Demand"], "final_driver_family": "Demand"},
            contribution={
                "demand_contribution_soic_qty": -10.0,
                "yield_contribution_soic_qty": 40.0,
                "ct_shift_soic_qty": 20.0,
                "demand_contribution_interposer_qty": -200.0,
                "yield_contribution_interposer_qty": 5.0,
                "ct_shift_interposer_qty": 1.0,
            },
            stage_hints={"Demand": "demand", "Yield": "TMP", "CycleTime": "Board"},
            config=RCAConfig(),
            case_quarter_basis="soic_output_quarter",
        )

        self.assertEqual(str(out["primary_driver_family"]), "Yield")
        self.assertEqual(str(out["primary_driver_stage"]), "TMP")
        self.assertEqual(str(out["secondary_driver_family"]), "CycleTime")
        self.assertEqual(str(out["secondary_driver_stage"]), "Board")

    def test_assign_primary_secondary_uses_interposer_contribution_for_cowos_trigger(self) -> None:
        out = assign_primary_secondary_by_contribution(
            classification={"detected_families": ["Demand"], "final_driver_family": "Demand"},
            contribution={
                "demand_contribution_soic_qty": -5.0,
                "yield_contribution_soic_qty": 100.0,
                "ct_shift_soic_qty": 80.0,
                "demand_contribution_interposer_qty": -50.0,
                "yield_contribution_interposer_qty": 20.0,
                "ct_shift_interposer_qty": 60.0,
            },
            stage_hints={"Demand": "demand", "Yield": "TMP", "CycleTime": "CoWoS"},
            config=RCAConfig(),
            case_quarter_basis="cowos_output_quarter",
        )

        self.assertEqual(str(out["primary_driver_family"]), "CycleTime")
        self.assertEqual(str(out["primary_driver_stage"]), "CoWoS")
        self.assertEqual(str(out["secondary_driver_family"]), "Demand")
        self.assertEqual(str(out["secondary_driver_stage"]), "demand")

    def test_assign_primary_secondary_independent_from_final_driver_family(self) -> None:
        out = assign_primary_secondary_by_contribution(
            classification={"detected_families": ["Yield"], "final_driver_family": "Yield"},
            contribution={
                "demand_contribution_soic_qty": -90.0,
                "yield_contribution_soic_qty": 10.0,
                "ct_shift_soic_qty": 5.0,
                "demand_contribution_interposer_qty": 0.0,
                "yield_contribution_interposer_qty": 0.0,
                "ct_shift_interposer_qty": 0.0,
            },
            stage_hints={"Demand": "demand", "Yield": "TMP", "CycleTime": "Board"},
            config=RCAConfig(),
            case_quarter_basis="soic_output_quarter",
        )

        self.assertEqual(str(out["primary_driver_family"]), "Demand")
        self.assertEqual(str(out["primary_driver_stage"]), "demand")
        self.assertEqual(str(out["secondary_driver_family"]), "Yield")
        self.assertEqual(str(out["secondary_driver_stage"]), "TMP")

    def test_assign_primary_secondary_sets_none_when_all_zero_for_soic_trigger(self) -> None:
        out = assign_primary_secondary_by_contribution(
            classification={"detected_families": [], "final_driver_family": "Demand"},
            contribution={
                "demand_contribution_soic_qty": 0.0,
                "yield_contribution_soic_qty": 0.0,
                "ct_shift_soic_qty": 0.0,
                "demand_contribution_interposer_qty": 99.0,
                "yield_contribution_interposer_qty": 88.0,
                "ct_shift_interposer_qty": 77.0,
            },
            stage_hints={"Demand": "demand", "Yield": "TMP", "CycleTime": "Board"},
            config=RCAConfig(),
            case_quarter_basis="soic_output_quarter",
        )

        self.assertEqual(str(out["primary_driver_family"]), "None")
        self.assertEqual(str(out["primary_driver_stage"]), "None")
        self.assertEqual(str(out["secondary_driver_family"]), "None")
        self.assertEqual(str(out["secondary_driver_stage"]), "None")
        self.assertEqual(list(out["contribution_rank"]), [])

    def test_assign_primary_secondary_excludes_zero_for_cowos_secondary(self) -> None:
        out = assign_primary_secondary_by_contribution(
            classification={"detected_families": ["Demand"], "final_driver_family": "Demand"},
            contribution={
                "demand_contribution_soic_qty": 10.0,
                "yield_contribution_soic_qty": 10.0,
                "ct_shift_soic_qty": 10.0,
                "demand_contribution_interposer_qty": -25.0,
                "yield_contribution_interposer_qty": 0.0,
                "ct_shift_interposer_qty": 0.0,
            },
            stage_hints={"Demand": "demand", "Yield": "TMP", "CycleTime": "CoWoS"},
            config=RCAConfig(),
            case_quarter_basis="cowos_output_quarter",
        )

        self.assertEqual(str(out["primary_driver_family"]), "Demand")
        self.assertEqual(str(out["primary_driver_stage"]), "demand")
        self.assertEqual(str(out["secondary_driver_family"]), "None")
        self.assertEqual(str(out["secondary_driver_stage"]), "None")
        self.assertEqual(list(out["contribution_rank"]), ["Demand"])

    def test_soic_mixed_ranking_ignores_detected_family_filter(self) -> None:
        out = assign_primary_secondary_by_contribution(
            classification={"detected_families": ["Yield", "CycleTime"], "final_driver_family": "Mixed"},
            contribution={
                "demand_contribution_soic_qty": 24.72,
                "yield_contribution_soic_qty": -12.1,
                "ct_shift_soic_qty": 19.3,
            },
            stage_hints={"Demand": "demand", "Yield": "SOIC", "CycleTime": "Board"},
            config=RCAConfig(),
            case_quarter_basis="soic_output_quarter",
        )

        self.assertEqual(str(out["primary_driver_family"]), "Demand")
        self.assertEqual(str(out["secondary_driver_family"]), "CycleTime")
        self.assertEqual(str(out["primary_driver_stage"]), "demand")
        self.assertEqual(str(out["secondary_driver_stage"]), "Board")

    def test_soic_mixed_secondary_not_synthesized_from_detected_when_zero(self) -> None:
        out = assign_primary_secondary_by_contribution(
            classification={"detected_families": ["Yield", "CycleTime"], "final_driver_family": "Mixed"},
            contribution={
                "demand_contribution_soic_qty": 20.0,
                "yield_contribution_soic_qty": 0.0,
                "ct_shift_soic_qty": 0.0,
            },
            stage_hints={"Demand": "demand", "Yield": "SOIC", "CycleTime": "Board"},
            config=RCAConfig(),
            case_quarter_basis="soic_output_quarter",
        )

        self.assertEqual(str(out["primary_driver_family"]), "Demand")
        self.assertEqual(str(out["secondary_driver_family"]), "None")
        self.assertEqual(str(out["secondary_driver_stage"]), "None")
        self.assertEqual(list(out["contribution_rank"]), ["Demand"])

    def test_demand_is_ineligible_when_demand_delta_is_zero(self) -> None:
        out = assign_primary_secondary_by_contribution(
            classification={"detected_families": ["Demand", "Yield", "CycleTime"], "final_driver_family": "Mixed"},
            contribution={
                "demand_contribution_interposer_qty": 200.0,
                "yield_contribution_interposer_qty": 6.0,
                "ct_shift_interposer_qty": 4.0,
            },
            stage_hints={"Demand": "demand", "Yield": "TMP", "CycleTime": "CoWoS"},
            config=RCAConfig(),
            case_quarter_basis="cowos_output_quarter",
            demand_delta_pct=0.0,
        )

        self.assertEqual(str(out["primary_driver_family"]), "Yield")
        self.assertEqual(str(out["secondary_driver_family"]), "CycleTime")
        self.assertEqual(str(out["primary_driver_stage"]), "TMP")
        self.assertEqual(str(out["secondary_driver_stage"]), "CoWoS")

    def test_zero_demand_gate_blocks_detected_demand_secondary_synthesis(self) -> None:
        out = assign_primary_secondary_by_contribution(
            classification={"detected_families": ["Demand", "Yield"], "final_driver_family": "Mixed"},
            contribution={
                "demand_contribution_interposer_qty": 12.0,
                "yield_contribution_interposer_qty": 5.0,
                "ct_shift_interposer_qty": 0.0,
            },
            stage_hints={"Demand": "demand", "Yield": "TMP", "CycleTime": "CoWoS"},
            config=RCAConfig(),
            case_quarter_basis="cowos_output_quarter",
            demand_delta_pct=0.0,
        )

        self.assertEqual(str(out["primary_driver_family"]), "Yield")
        self.assertEqual(str(out["secondary_driver_family"]), "None")
        self.assertEqual(str(out["secondary_driver_stage"]), "None")
        self.assertEqual(list(out["contribution_rank"]), ["Yield"])


if __name__ == "__main__":
    unittest.main()
