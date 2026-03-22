"""Type structures used by the RCA engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RCACaseKey:
    """A single RCA case identifier."""

    psf: str
    quarter_code: int


@dataclass(frozen=True)
class RCAScores:
    """Family and stage-level scores for one RCA case."""

    demand_score: float
    yield_score: float
    ct_score: float
    yield_stage_scores: dict[str, float]
    ct_stage_scores: dict[str, float]
    top_yield_stage: str
    top_ct_stage: str


@dataclass(frozen=True)
class RCAEvent:
    """One detected RCA change event."""

    driver_type: str
    stage: str
    sub_stage: str | None
    field_name: str
    week_code: int | str
    old_value: float | None
    new_value: float | None
    delta_value: float | None
    notes: str


@dataclass(frozen=True)
class RCAContribution:
    """Contribution decomposition for one RCA case."""

    demand_contribution_soic_qty: float
    demand_contribution_interposer_qty: float
    yield_contribution_soic_qty: float
    yield_contribution_interposer_qty: float
    ct_shift_soic_qty: float
    ct_shift_interposer_qty: float


@dataclass(frozen=True)
class RCAResult:
    """Final RCA output for one flagged case."""

    case_key: RCACaseKey
    evidence: dict[str, Any]
    primary_driver_family: str
    primary_driver_stage: str
    secondary_driver_family: str | None
    secondary_driver_stage: str | None
    confidence: str
    explanation: str
    scores: RCAScores | None = None
    events: list[dict[str, Any]] | None = None
    contribution: dict[str, Any] | None = None
