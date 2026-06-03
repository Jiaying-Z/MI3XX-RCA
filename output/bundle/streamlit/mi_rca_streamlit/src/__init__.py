"""Phase 1 report comparison pipeline package."""

from .compare import (
    compare_quarterly_demand,
    compare_quarterly_interposer_qty,
    compare_quarterly_ivr_wafer,
    compare_quarterly_soic_wafer,
)
from .io_utils import build_ingestion_summary, load_excel_report, print_ingestion_summary
from .pipeline import Phase1PipelineResult, run_phase1_pipeline
from .rca_config import RCAConfig
from .rca_engine import (
    run_rca_for_all_flagged_cases,
    run_rca_for_case,
    run_rca_tables_for_all_flagged_cases,
)
from .summaries import (
    build_cowos_monthly_summary,
    build_demand_monthly_summary,
    build_ivr_monthly_summary,
    build_quarterly_demand_summary,
    build_quarterly_pivot_display,
    build_soic_monthly_summary,
)
from .transforms import (
    build_canonical_detail,
    normalize_headers,
    rename_columns,
    standardize_report,
    validate_required_columns,
)

__all__ = [
    "Phase1PipelineResult",
    "RCAConfig",
    "build_canonical_detail",
    "build_cowos_monthly_summary",
    "build_demand_monthly_summary",
    "build_ivr_monthly_summary",
    "build_ingestion_summary",
    "build_quarterly_demand_summary",
    "build_quarterly_pivot_display",
    "build_soic_monthly_summary",
    "compare_quarterly_demand",
    "compare_quarterly_interposer_qty",
    "compare_quarterly_ivr_wafer",
    "compare_quarterly_soic_wafer",
    "load_excel_report",
    "normalize_headers",
    "print_ingestion_summary",
    "rename_columns",
    "run_rca_for_all_flagged_cases",
    "run_rca_for_case",
    "run_rca_tables_for_all_flagged_cases",
    "run_phase1_pipeline",
    "standardize_report",
    "validate_required_columns",
]
