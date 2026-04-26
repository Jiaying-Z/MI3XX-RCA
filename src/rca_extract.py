"""Extraction and aggregation helpers for Phase 2 RCA."""

from __future__ import annotations

from typing import Any

import pandas as pd

from .rca_config import RCAConfig
from .schema import SchemaValidationError, find_missing_columns


RCA_REQUIRED_DETAIL_COLUMNS: list[str] = [
    "report_name",
    "quarter_code",
    "week_code",
    "psf",
    "product_demand",
    "soic_wafer_qty",
    "interposer_qty",
    "soic_out_month",
    "cowos_out_month",
    "soic_egu",
    "cowos_egu",
    "yield_board",
    "yield_tmp",
    "yield_ast",
    "yield_os",
    "yield_cow",
    "yield_interposer_bump",
    "yield_soic_aggregated",
    "ct_board_weeks",
    "ct_tmp_weeks",
    "ct_cowos_weeks",
    "ct_cps_ubump_weeks",
    "asic_required_qty",
    "tmp_required_qty",
    "cowos_required_qty",
    "soic_required_qty",
]

RCA_OPTIONAL_DETAIL_COLUMNS: list[str] = [
    "yield_ubi",
    "yield_ft",
    "yield_slt",
    "yield_fuse_pack",
    "substrate_yield",
    "yield_ivr",
    "substrate_ratio",
    "ivr_dpw",
    "ct_ivr_out_weeks",
    "ivr_qty",
    "ivr_wafer",
    "ivr_out_date",
    "ivr_out_week",
    "ivr_out_month",
]

RCA_REQUIRED_COMPARISON_COLUMNS: list[str] = [
    "psf",
    "quarter_code",
    "old_demand",
    "new_demand",
    "delta_abs",
    "delta_pct",
    "flag_gt_5pct",
]

_SUM_METRIC_FIELDS: tuple[str, ...] = (
    "product_demand",
    "soic_wafer_qty",
    "interposer_qty",
    "ivr_qty",
    "ivr_wafer",
    "asic_required_qty",
    "tmp_required_qty",
    "cowos_required_qty",
    "soic_required_qty",
)

_WEIGHTED_METRIC_FIELDS: tuple[str, ...] = (
    "soic_egu",
    "cowos_egu",
    "yield_board",
    "yield_tmp",
    "yield_ast",
    "yield_os",
    "yield_cow",
    "yield_interposer_bump",
    "yield_soic_aggregated",
    "substrate_yield",
    "yield_ivr",
    "substrate_ratio",
)

_CT_METRIC_FIELDS: tuple[str, ...] = (
    "ct_board_weeks",
    "ct_tmp_weeks",
    "ct_cowos_weeks",
    "ct_cps_ubump_weeks",
    "ct_ivr_out_weeks",
)

_CT_STAGE_NAME_BY_FIELD: dict[str, str] = {
    "ct_board_weeks": "Board",
    "ct_tmp_weeks": "TMP",
    "ct_cowos_weeks": "CoWoS",
    "ct_cps_ubump_weeks": "CPS_Ubump",
    "ct_ivr_out_weeks": "IVR_Out",
}

_CT_VALUE_EPS = 1e-9


class CTValueDiscrepancyError(SchemaValidationError):
    """Raised when CT is not fixed for a PSF within one report snapshot."""

    def __init__(self, *, psf: str, report_name: str, stages: list[str]) -> None:
        stage_text = ", ".join(stages)
        message = f"ct value discrepancy in {stage_text} stage"
        super().__init__(f"{message} (psf={psf}, report={report_name})")
        self.psf = str(psf)
        self.report_name = str(report_name)
        self.stages = list(stages)
        self.user_message = message


def validate_rca_inputs(detail_df: pd.DataFrame, comparison_df: pd.DataFrame) -> None:
    """Validate required columns for RCA processing."""

    detail_missing = find_missing_columns(detail_df.columns, RCA_REQUIRED_DETAIL_COLUMNS)
    if detail_missing:
        raise SchemaValidationError(
            f"RCA detail input missing required columns: {detail_missing}"
        )

    comparison_missing = find_missing_columns(comparison_df.columns, RCA_REQUIRED_COMPARISON_COLUMNS)
    if comparison_missing:
        raise SchemaValidationError(
            f"RCA comparison input missing required columns: {comparison_missing}"
        )


def get_flagged_cases(comparison_df: pd.DataFrame, config: RCAConfig) -> pd.DataFrame:
    """Return RCA cases to process based on configured scope."""

    required = list(config.case_key_fields)
    required.append("flag_gt_5pct")
    missing = find_missing_columns(comparison_df.columns, required)
    if missing:
        raise SchemaValidationError(f"Comparison input missing case columns: {missing}")

    cases = comparison_df.copy()
    if config.run_flagged_only:
        cases = cases[cases["flag_gt_5pct"].fillna(False)].copy()

    sort_cols = [col for col in config.case_key_fields if col in cases.columns]
    if sort_cols:
        cases = cases.sort_values(sort_cols, kind="stable")

    cases = cases.drop_duplicates(list(config.case_key_fields), keep="first").reset_index(drop=True)
    return cases


def resolve_report_pair(
    detail_df: pd.DataFrame,
    old_report_name: str | None = None,
    new_report_name: str | None = None,
) -> tuple[str, str]:
    """Resolve old/new report names deterministically from detail input."""

    available = [str(x) for x in detail_df["report_name"].dropna().unique().tolist()]
    if old_report_name and new_report_name:
        return old_report_name, new_report_name

    if len(available) != 2:
        raise SchemaValidationError(
            "Unable to infer report pair for RCA. "
            f"Expected 2 report names, found {len(available)}: {available}"
        )

    if "load_timestamp" in detail_df.columns and detail_df["load_timestamp"].notna().any():
        ts_df = detail_df.copy()
        ts_df["load_timestamp"] = pd.to_datetime(ts_df["load_timestamp"], errors="coerce")
        ts_df = ts_df.dropna(subset=["load_timestamp"])

        if not ts_df.empty:
            order = (
                ts_df.groupby("report_name", dropna=False)["load_timestamp"]
                .min()
                .sort_values()
                .index.tolist()
            )
            if len(order) == 2:
                inferred_old, inferred_new = str(order[0]), str(order[1])
                return old_report_name or inferred_old, new_report_name or inferred_new

    available_sorted = sorted(available)
    return old_report_name or available_sorted[0], new_report_name or available_sorted[1]


def shift_quarter_code(quarter_code: int, offset: int) -> int:
    """Shift quarter code (YYYYQQ) by integer quarter offset."""

    q = int(quarter_code)
    year = q // 100
    quarter = q % 100
    if quarter < 1 or quarter > 4:
        raise ValueError(f"Invalid quarter code: {quarter_code}")

    index = year * 4 + (quarter - 1) + offset
    new_year = index // 4
    new_quarter = index % 4 + 1
    return new_year * 100 + new_quarter


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    """Compute demand-weighted mean with robust fallbacks."""

    pair = pd.DataFrame({"v": pd.to_numeric(values, errors="coerce"), "w": pd.to_numeric(weights, errors="coerce")})
    pair = pair.dropna(subset=["v"])
    if pair.empty:
        return float("nan")

    weight_sum = pair["w"].fillna(0).abs().sum()
    if weight_sum > 0:
        return float((pair["v"] * pair["w"].fillna(0).abs()).sum() / weight_sum)

    return float(pair["v"].mean())


def _normalize_ct_value(value: float) -> float:
    """Normalize floating CT value to avoid tiny binary noise."""

    v = float(value)
    if abs(v) < _CT_VALUE_EPS:
        return 0.0

    nearest_int = round(v)
    if abs(v - float(nearest_int)) < _CT_VALUE_EPS:
        return float(nearest_int)

    return float(round(v, 9))


def _extract_snapshot_ct_metrics(
    report_psf_df: pd.DataFrame,
    *,
    psf: str,
    report_name: str,
) -> dict[str, float]:
    """Extract strict-unique snapshot CT metrics for one (psf, report)."""

    metrics = {field: float("nan") for field in _CT_METRIC_FIELDS}
    discrepant_stages: list[str] = []

    for field in _CT_METRIC_FIELDS:
        if field not in report_psf_df.columns:
            continue

        values = pd.to_numeric(report_psf_df[field], errors="coerce").dropna()
        if values.empty:
            continue

        normalized_values = values.map(_normalize_ct_value)
        uniques = sorted(set(float(x) for x in normalized_values.tolist()))

        if len(uniques) > 1:
            discrepant_stages.append(_CT_STAGE_NAME_BY_FIELD.get(field, field))
            continue

        metrics[field] = float(uniques[0])

    if discrepant_stages:
        raise CTValueDiscrepancyError(
            psf=str(psf),
            report_name=str(report_name),
            stages=sorted(discrepant_stages),
        )

    return metrics


def aggregate_slice_metrics(
    df: pd.DataFrame,
    *,
    ct_snapshot_metrics: dict[str, float] | None = None,
) -> dict[str, float]:
    """Aggregate one case slice into RCA metrics."""

    if df.empty:
        metrics = {field: float("nan") for field in _SUM_METRIC_FIELDS + _WEIGHTED_METRIC_FIELDS + _CT_METRIC_FIELDS}
        if ct_snapshot_metrics:
            for field in _CT_METRIC_FIELDS:
                metrics[field] = float(ct_snapshot_metrics.get(field, float("nan")))
        return metrics

    def _series_or_na(col_name: str) -> pd.Series:
        if col_name in df.columns:
            return df[col_name]
        return pd.Series([pd.NA] * len(df), index=df.index)

    metrics: dict[str, float] = {}
    for field in _SUM_METRIC_FIELDS:
        series = pd.to_numeric(_series_or_na(field), errors="coerce")
        total = series.sum(min_count=1)
        metrics[field] = float(total) if pd.notna(total) else float("nan")

    weight_series = pd.to_numeric(_series_or_na("product_demand"), errors="coerce")
    for field in _WEIGHTED_METRIC_FIELDS:
        metrics[field] = _weighted_mean(_series_or_na(field), weight_series)

    if ct_snapshot_metrics:
        for field in _CT_METRIC_FIELDS:
            metrics[field] = float(ct_snapshot_metrics.get(field, float("nan")))
    else:
        for field in _CT_METRIC_FIELDS:
            metrics[field] = _weighted_mean(_series_or_na(field), weight_series)

    return metrics


def build_month_distribution(df: pd.DataFrame, month_col: str, qty_col: str) -> dict[int, float]:
    """Build normalized month distribution for timing-shift evidence."""

    if month_col not in df.columns or qty_col not in df.columns or df.empty:
        return {}

    work = df.loc[:, [month_col, qty_col]].copy()
    work[month_col] = pd.to_numeric(work[month_col], errors="coerce").astype("Int64")
    work[qty_col] = pd.to_numeric(work[qty_col], errors="coerce")
    work = work.dropna(subset=[month_col, qty_col])
    if work.empty:
        return {}

    grouped = (
        work.groupby(month_col, dropna=False)[qty_col]
        .sum(min_count=1)
        .dropna()
        .sort_index()
    )
    total = float(grouped.sum())
    if total == 0:
        return {}

    return {int(k): float(v / total) for k, v in grouped.items()}


def extract_case_detail(
    detail_df: pd.DataFrame,
    old_report_name: str,
    new_report_name: str,
    psf: str,
    quarter_code: int,
    case_quarter_basis: str = "demand_quarter",
) -> dict[str, Any]:
    """Extract report slices for one RCA case across adjacent quarters.

    case_quarter_basis:
    - demand_quarter: use canonical quarter_code.
    - soic_output_quarter: derive quarter from soic_out_month (YYYYMM -> YYYYQQ).
    - cowos_output_quarter: derive quarter from cowos_out_month (YYYYMM -> YYYYQQ).
    - ivr_output_quarter: derive quarter from ivr_out_month (YYYYMM -> YYYYQQ).
    """

    q = int(quarter_code)
    prev_q = shift_quarter_code(q, -1)
    next_q = shift_quarter_code(q, 1)

    base = detail_df.copy()

    def _coerce_optional_int64(col_name: str) -> pd.Series:
        if col_name in base.columns:
            return pd.to_numeric(base[col_name], errors="coerce").astype("Int64")
        return pd.Series(pd.array([pd.NA] * len(base), dtype="Int64"), index=base.index)

    base["quarter_code"] = pd.to_numeric(base["quarter_code"], errors="coerce").astype("Int64")
    base["soic_out_month"] = _coerce_optional_int64("soic_out_month")
    base["cowos_out_month"] = _coerce_optional_int64("cowos_out_month")
    base["ivr_out_month"] = _coerce_optional_int64("ivr_out_month")
    base["soic_output_quarter"] = (
        (base["soic_out_month"] // 100) * 100 + ((base["soic_out_month"] % 100 - 1) // 3 + 1)
    ).astype("Int64")
    base["cowos_output_quarter"] = (
        (base["cowos_out_month"] // 100) * 100 + ((base["cowos_out_month"] % 100 - 1) // 3 + 1)
    ).astype("Int64")
    base["ivr_output_quarter"] = (
        (base["ivr_out_month"] // 100) * 100 + ((base["ivr_out_month"] % 100 - 1) // 3 + 1)
    ).astype("Int64")

    case_base = base[base["psf"].astype("string") == str(psf)]
    old_report_all = case_base[case_base["report_name"] == old_report_name].copy()
    new_report_all = case_base[case_base["report_name"] == new_report_name].copy()

    old_ct_snapshot = _extract_snapshot_ct_metrics(
        old_report_all,
        psf=str(psf),
        report_name=str(old_report_name),
    )
    new_ct_snapshot = _extract_snapshot_ct_metrics(
        new_report_all,
        psf=str(psf),
        report_name=str(new_report_name),
    )

    if case_quarter_basis == "soic_output_quarter":
        quarter_field = "soic_output_quarter"
    elif case_quarter_basis == "cowos_output_quarter":
        quarter_field = "cowos_output_quarter"
    elif case_quarter_basis == "ivr_output_quarter":
        quarter_field = "ivr_output_quarter"
    else:
        quarter_field = "quarter_code"

    def _slice(report: str, quarter: int) -> pd.DataFrame:
        return case_base[(case_base["report_name"] == report) & (case_base[quarter_field] == quarter)].copy()

    old_current = _slice(old_report_name, q)
    new_current = _slice(new_report_name, q)
    old_prev = _slice(old_report_name, prev_q)
    new_prev = _slice(new_report_name, prev_q)
    old_next = _slice(old_report_name, next_q)
    new_next = _slice(new_report_name, next_q)

    return {
        "psf": str(psf),
        "quarter_code": q,
        "prev_quarter_code": prev_q,
        "next_quarter_code": next_q,
        "old_all": old_report_all,
        "new_all": new_report_all,
        "old_current": old_current,
        "new_current": new_current,
        "old_prev": old_prev,
        "new_prev": new_prev,
        "old_next": old_next,
        "new_next": new_next,
        "old_metrics": aggregate_slice_metrics(old_current, ct_snapshot_metrics=old_ct_snapshot),
        "new_metrics": aggregate_slice_metrics(new_current, ct_snapshot_metrics=new_ct_snapshot),
        "old_prev_metrics": aggregate_slice_metrics(old_prev, ct_snapshot_metrics=old_ct_snapshot),
        "new_prev_metrics": aggregate_slice_metrics(new_prev, ct_snapshot_metrics=new_ct_snapshot),
        "old_next_metrics": aggregate_slice_metrics(old_next, ct_snapshot_metrics=old_ct_snapshot),
        "new_next_metrics": aggregate_slice_metrics(new_next, ct_snapshot_metrics=new_ct_snapshot),
        "case_quarter_basis": case_quarter_basis,
        "case_quarter_field": quarter_field,
        "old_current_row_count": int(len(old_current)),
        "new_current_row_count": int(len(new_current)),
        "old_soic_out_month_distribution": build_month_distribution(old_current, "soic_out_month", "soic_wafer_qty"),
        "new_soic_out_month_distribution": build_month_distribution(new_current, "soic_out_month", "soic_wafer_qty"),
        "old_cowos_out_month_distribution": build_month_distribution(old_current, "cowos_out_month", "interposer_qty"),
        "new_cowos_out_month_distribution": build_month_distribution(new_current, "cowos_out_month", "interposer_qty"),
        "old_ivr_out_month_distribution": build_month_distribution(old_current, "ivr_out_month", "ivr_wafer"),
        "new_ivr_out_month_distribution": build_month_distribution(new_current, "ivr_out_month", "ivr_wafer"),
    }


def aggregate_case_metrics(case_data: dict[str, Any]) -> dict[str, Any]:
    """Return aggregated old/new and adjacent-quarter metrics for a case."""

    return {
        "old_metrics": case_data["old_metrics"],
        "new_metrics": case_data["new_metrics"],
        "old_prev_metrics": case_data["old_prev_metrics"],
        "new_prev_metrics": case_data["new_prev_metrics"],
        "old_next_metrics": case_data["old_next_metrics"],
        "new_next_metrics": case_data["new_next_metrics"],
        "old_soic_out_month_distribution": case_data["old_soic_out_month_distribution"],
        "new_soic_out_month_distribution": case_data["new_soic_out_month_distribution"],
        "old_cowos_out_month_distribution": case_data["old_cowos_out_month_distribution"],
        "new_cowos_out_month_distribution": case_data["new_cowos_out_month_distribution"],
        "old_ivr_out_month_distribution": case_data["old_ivr_out_month_distribution"],
        "new_ivr_out_month_distribution": case_data["new_ivr_out_month_distribution"],
    }
