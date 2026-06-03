"""Configuration for deterministic, rule-based Phase 2 RCA."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RCAConfig:
    """Tunable thresholds for rule-based RCA classification.

    Notes:
    - Family classification is rule-driven (no score model).
    - Primary/secondary driver ranking uses contribution magnitudes.
    """

    flag_threshold_pct: float = 0.05
    demand_match_tolerance_pct: float = 0.01
    demand_stable_threshold_pct: float = 0.03
    qty_material_change_threshold_pct: float = 0.05
    yield_change_threshold_pct: float = 0.005
    egu_change_threshold_pct: float = 0.03
    egu_stable_threshold_pct: float = 0.02
    # Backward-compatible alias from prior model.
    stage_yield_change_threshold_pct: float = 0.005
    pattern_tolerance_pct: float = 0.03
    ct_change_threshold_weeks: float = 1.0
    timing_shift_match_threshold_pct: float = 0.05
    minor_contribution_threshold_qty: float = 0.01
    # Treat demand as unchanged when absolute demand delta pct is within this epsilon.
    demand_zero_epsilon_pct: float = 1e-9
    mixed_tie_tolerance: float = 0.01
    # Deprecated score-era thresholds retained for backward compatibility.
    mixed_driver_min_score: float = 0.55
    dominant_driver_gap: float = 0.15

    # Month-shift heuristic controls.
    month_shift_center_threshold: float = 0.5
    month_shift_overlap_threshold: float = 0.10
    shift_start_sustain_weeks: int = 2
    shift_start_min_cum_qty: float = 0.01

    # Scope controls.
    run_flagged_only: bool = True
    case_key_fields: tuple[str, ...] = ("psf", "quarter_code")
    # CT simulation output window for SOIC/COWOS trigger modes.
    # - adjacent: previous/current/next output-quarter slices (default, backward compatible)
    # - full_history: all available rows for case PSF in each report
    ct_simulation_window_mode: str = "adjacent"
    # Source mode for contribution fields in RCA evidence.
    # - legacy_ratio_residual: existing ratio+residual contribution math
    # - decomp_soic_quarter: use signed SOIC decomposition quarter row
    #   (demand/ct/yield driven qty) matched by case output_quarter
    contribution_source_mode: str = "legacy_ratio_residual"

    # Deprecated score settings kept for backward compatibility.
    demand_score_weights: dict[str, float] = field(
        default_factory=lambda: {
            "material_demand_delta": 0.35,
            "soic_tracks_demand": 0.20,
            "interposer_tracks_demand": 0.20,
            "soic_egu_stable": 0.15,
            "cowos_egu_stable": 0.10,
            "demand_confirmed_bonus": 0.25,
        }
    )

    # Yield-family shared-stage components.
    yield_shared_stage_weights: dict[str, float] = field(
        default_factory=lambda: {
            "stage_changed": 0.35,
            "soic_egu_changed": 0.20,
            "cowos_egu_changed": 0.20,
            "qty_residual_material": 0.15,
            "ct_stable": 0.10,
        }
    )

    # Yield-family SOIC stage components.
    yield_soic_stage_weights: dict[str, float] = field(
        default_factory=lambda: {
            "stage_changed": 0.40,
            "soic_egu_changed": 0.25,
            "cowos_egu_stable": 0.15,
            "soic_qty_material": 0.15,
            "demand_stable": 0.05,
        }
    )

    # Yield-family Interposer stage components.
    yield_interposer_stage_weights: dict[str, float] = field(
        default_factory=lambda: {
            "stage_changed": 0.40,
            "cowos_egu_changed": 0.25,
            "soic_egu_stable": 0.15,
            "interposer_qty_material": 0.15,
            "demand_stable": 0.05,
        }
    )

    # CT-family stage components.
    ct_stage_weights: dict[str, float] = field(
        default_factory=lambda: {
            "ct_changed": 0.40,
            "timing_shift": 0.25,
            "egu_stable": 0.15,
            "demand_stable": 0.10,
            "adjacent_offset": 0.10,
        }
    )

    # Deterministic fallback for contribution ties.
    # Still contribution-first; used only when magnitudes are effectively equal.
    tie_break_precedence: tuple[str, ...] = ("CycleTime", "Yield", "Demand")
