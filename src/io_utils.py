"""I/O helpers and ingestion diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def load_excel_report(file_path: str | Path, sheet_name: str | int = 0) -> pd.DataFrame:
    """Load a report from Excel without mutating business values."""

    return pd.read_excel(file_path, sheet_name=sheet_name)


def build_ingestion_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Build a deterministic ingestion summary for observability."""

    def _safe_min_max(series: pd.Series) -> tuple[Any, Any]:
        if series.empty:
            return None, None
        non_null = series.dropna()
        if non_null.empty:
            return None, None
        return non_null.min(), non_null.max()

    quarter_min, quarter_max = _safe_min_max(df["quarter_code"]) if "quarter_code" in df else (None, None)
    month_min, month_max = _safe_min_max(df["month_code"]) if "month_code" in df else (None, None)
    date_min, date_max = _safe_min_max(df["demand_date"]) if "demand_date" in df else (None, None)

    report_name = df["report_name"].iloc[0] if "report_name" in df and not df.empty else None

    return {
        "report_name": report_name,
        "row_count": int(len(df)),
        "psf_count": int(df["psf"].nunique(dropna=True)) if "psf" in df else 0,
        "quarter_min": quarter_min,
        "quarter_max": quarter_max,
        "month_min": month_min,
        "month_max": month_max,
        "demand_date_min": date_min,
        "demand_date_max": date_max,
    }


def print_ingestion_summary(summary: dict[str, Any]) -> None:
    """Print ingestion summary in a compact, readable format."""

    print(
        "Ingestion summary | "
        f"report_name={summary.get('report_name')} | "
        f"row_count={summary.get('row_count')} | "
        f"psf_count={summary.get('psf_count')} | "
        f"quarter_range=({summary.get('quarter_min')}, {summary.get('quarter_max')}) | "
        f"month_range=({summary.get('month_min')}, {summary.get('month_max')}) | "
        f"demand_date_range=({summary.get('demand_date_min')}, {summary.get('demand_date_max')})"
    )
