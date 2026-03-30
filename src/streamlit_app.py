"""Streamlit UI for Phase 1 report comparison pipeline.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import json
from io import BytesIO
from typing import Any

import pandas as pd
import streamlit as st

from .config import DEFAULT_DELTA_THRESHOLD, REQUIRED_PHASE1_COLUMNS
from .pipeline import Phase1PipelineResult, run_phase1_pipeline
from .rca_config import RCAConfig
from .rca_engine import run_rca_for_all_flagged_cases
from .schema import SchemaValidationError


st.set_page_config(
    page_title="MI Report - Phase 1 Summary",
    page_icon=":bar_chart:",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def _list_excel_sheets(file_bytes: bytes) -> list[str]:
    """Return sheet names from an uploaded Excel file."""

    with pd.ExcelFile(BytesIO(file_bytes)) as excel_file:
        return list(excel_file.sheet_names)


@st.cache_data(show_spinner=False)
def _read_excel_sheet(file_bytes: bytes, sheet_name: str) -> pd.DataFrame:
    """Load one sheet from uploaded Excel file bytes."""

    return pd.read_excel(BytesIO(file_bytes), sheet_name=sheet_name)


def _df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Convert a DataFrame to CSV bytes for download."""

    return df.to_csv(index=False).encode("utf-8")


def _parse_json_payload(value: Any, default: Any) -> Any:
    """Parse JSON payload from RCA evidence cell."""

    if value is None:
        return default
    if isinstance(value, float) and pd.isna(value):
        return default
    if isinstance(value, (list, dict)):
        return value

    text = str(value).strip()
    if not text:
        return default
    try:
        return json.loads(text)
    except Exception:
        return default


def _payload_to_df(value: Any) -> pd.DataFrame:
    payload = _parse_json_payload(value, [])
    if isinstance(payload, list):
        if not payload:
            return pd.DataFrame()
        if all(isinstance(x, dict) for x in payload):
            return pd.DataFrame(payload)
        return pd.DataFrame({"value": payload})
    if isinstance(payload, dict):
        return pd.DataFrame([payload])
    return pd.DataFrame()


def _render_ct_simulation_detail(case_row: pd.Series) -> None:
    """Render detailed CT simulation tables for one selected RCA case."""

    st.markdown("**CT Simulation Detail**")
    stage_df = _payload_to_df(case_row.get("ct_stage_snapshot_json"))
    if not stage_df.empty:
        st.markdown("CT Stage Snapshot")
        st.dataframe(stage_df, use_container_width=True)
    else:
        st.info("No CT simulation stage snapshot for this case.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("SOIC Output-Month Simulation")
        soic_month_df = _payload_to_df(case_row.get("ct_soic_month_table_json"))
        st.dataframe(soic_month_df, use_container_width=True)
    with c2:
        st.markdown("COWOS Output-Month Simulation")
        cowos_month_df = _payload_to_df(case_row.get("ct_cowos_month_table_json"))
        st.dataframe(cowos_month_df, use_container_width=True)

    q1, q2 = st.columns(2)
    with q1:
        st.markdown("SOIC Output-Quarter Rollup")
        soic_quarter_df = _payload_to_df(case_row.get("ct_soic_quarter_table_json"))
        st.dataframe(soic_quarter_df, use_container_width=True)
    with q2:
        st.markdown("COWOS Output-Quarter Rollup")
        cowos_quarter_df = _payload_to_df(case_row.get("ct_cowos_quarter_table_json"))
        st.dataframe(cowos_quarter_df, use_container_width=True)

    if st.checkbox("Show row-level CT simulation sample", value=False, key="show_ct_row_sample"):
        row_sample_df = _payload_to_df(case_row.get("ct_sim_rows_sample_json"))
        if row_sample_df.empty:
            st.info("No row-level simulation sample available.")
        else:
            st.dataframe(row_sample_df, use_container_width=True)

    st.markdown("Calculation Logic")
    formula_payload = _parse_json_payload(case_row.get("ct_formula_trace_json"), [])
    if isinstance(formula_payload, list) and formula_payload:
        for line in formula_payload:
            st.write(f"- {line}")
    else:
        st.info("No CT formula trace available.")

    if not stage_df.empty:
        st.download_button(
            "Download CT stage snapshot CSV",
            data=_df_to_csv_bytes(stage_df),
            file_name=f"ct_stage_snapshot_{case_row.get('psf', 'case')}_{case_row.get('quarter_code', 'q')}.csv",
            mime="text/csv",
            key="download_ct_stage_snapshot",
        )
    if not soic_month_df.empty:
        st.download_button(
            "Download SOIC CT month simulation CSV",
            data=_df_to_csv_bytes(soic_month_df),
            file_name=f"ct_soic_month_{case_row.get('psf', 'case')}_{case_row.get('quarter_code', 'q')}.csv",
            mime="text/csv",
            key="download_ct_soic_month",
        )
    if not cowos_month_df.empty:
        st.download_button(
            "Download COWOS CT month simulation CSV",
            data=_df_to_csv_bytes(cowos_month_df),
            file_name=f"ct_cowos_month_{case_row.get('psf', 'case')}_{case_row.get('quarter_code', 'q')}.csv",
            mime="text/csv",
            key="download_ct_cowos_month",
        )


def _render_ingestion_summary(result: Phase1PipelineResult) -> None:
    """Render ingestion summary section."""

    st.subheader("Ingestion Summary")
    summary_df = pd.DataFrame(result.ingestion_summaries)
    st.dataframe(summary_df, use_container_width=True)
    st.download_button(
        "Download ingestion summary CSV",
        data=_df_to_csv_bytes(summary_df),
        file_name="ingestion_summary.csv",
        mime="text/csv",
        key="download_ingestion",
    )


def _render_dataframe_block(
    title: str,
    df: pd.DataFrame,
    csv_name: str,
    key_prefix: str,
) -> None:
    """Render a DataFrame plus download button."""

    st.markdown(f"**{title}**")
    st.dataframe(df, use_container_width=True)
    st.download_button(
        label=f"Download {title} CSV",
        data=_df_to_csv_bytes(df),
        file_name=csv_name,
        mime="text/csv",
        key=f"{key_prefix}_download",
    )


def _render_comparison_table(df: pd.DataFrame) -> None:
    """Render comparison table with formatting and filters."""

    st.subheader("Quarterly Demand Comparison")

    flagged_count = int(df["flag_gt_5pct"].sum())
    new_count = int((df["change_type"] == "new").sum())
    dropped_count = int((df["change_type"] == "dropped").sum())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", len(df))
    col2.metric("Flagged (> threshold)", flagged_count)
    col3.metric("New", new_count)
    col4.metric("Dropped", dropped_count)

    show_flagged_only = st.checkbox("Show flagged rows only", value=False)
    view_df = df[df["flag_gt_5pct"]].copy() if show_flagged_only else df.copy()

    formatters: dict[str, Any] = {
        "old_demand": "{:.0f}",
        "new_demand": "{:.0f}",
        "delta_abs": "{:.0f}",
        "delta_pct": "{:.2%}",
    }

    try:
        styled = view_df.style.format(formatters).apply(
            lambda row: ["background-color: #fff3e0" if bool(row["flag_gt_5pct"]) else "" for _ in row],
            axis=1,
        )
        st.dataframe(styled, use_container_width=True)
    except Exception:
        # Fallback for environments where Styler rendering is limited.
        st.dataframe(view_df, use_container_width=True)

    st.download_button(
        "Download comparison CSV",
        data=_df_to_csv_bytes(view_df),
        file_name="quarterly_comparison.csv",
        mime="text/csv",
        key="download_comparison",
    )


def _render_rca_table(result: Phase1PipelineResult) -> None:
    """Render Phase 2 RCA table and explanations."""

    st.subheader("Root Cause Analysis (RCA)")
    st.caption("Runs deterministic RCA on flagged comparison rows (`flag_gt_5pct=True`).")

    if "phase2_rca_result" not in st.session_state:
        if not st.button("Run RCA", key="run_rca_button", type="primary"):
            st.info("Click **Run RCA** to analyze flagged quarter changes.")
            return

        try:
            with st.spinner("Running RCA engine..."):
                rca_df = run_rca_for_all_flagged_cases(
                    detail_df=result.canonical_detail,
                    comparison_df=result.comparison,
                    config=RCAConfig(run_flagged_only=True),
                )
                st.session_state["phase2_rca_result"] = rca_df
        except SchemaValidationError as exc:
            st.error(f"RCA schema validation error: {exc}")
            return
        except Exception as exc:
            st.exception(exc)
            return

    rca_df = st.session_state.get("phase2_rca_result", pd.DataFrame())
    if rca_df.empty:
        st.warning("RCA returned no rows. Check whether any flagged cases exist.")
        return

    total_cases = len(rca_df)
    mixed_cases = int((rca_df["final_driver_family"] == "Mixed").sum()) if "final_driver_family" in rca_df else 0
    timing_cases = int(rca_df["timing_shift_detected"].fillna(False).sum()) if "timing_shift_detected" in rca_df else 0

    c1, c2, c3 = st.columns(3)
    c1.metric("RCA Cases", total_cases)
    c2.metric("Mixed Cases", mixed_cases)
    c3.metric("Timing Shift Cases", timing_cases)

    family_options = ["All"]
    if "primary_driver_family" in rca_df:
        family_options.extend(sorted([str(x) for x in rca_df["primary_driver_family"].dropna().unique().tolist()]))
    family_filter = st.selectbox("Filter by primary driver family", options=family_options, index=0)

    view_df = rca_df.copy()
    if family_filter != "All":
        view_df = view_df[view_df["primary_driver_family"] == family_filter].copy()

    key_cols = [
        "psf",
        "quarter_code",
        "final_driver_family",
        "primary_driver_family",
        "primary_driver_stage",
        "secondary_driver_family",
        "confidence",
        "conclusion",
        "changed_ct_fields",
        "ct_changed_stages",
        "ct_stage_delta_weeks_json",
        "ct_impacts_soic",
        "ct_impacts_interposer",
        "ct_shift_weeks_soic",
        "ct_shift_weeks_interposer",
        "demand_contribution_soic_qty",
        "yield_contribution_soic_qty",
        "ct_shift_soic_qty",
        "demand_contribution_interposer_qty",
        "yield_contribution_interposer_qty",
        "ct_shift_interposer_qty",
        "soic_top_impact_output_quarter",
        "cowos_top_impact_output_quarter",
        "timing_shift_detected",
        "shift_direction",
        "shift_from_quarter",
        "shift_to_quarter",
    ]
    key_cols = [col for col in key_cols if col in view_df.columns]

    st.markdown("**RCA Results**")
    st.dataframe(view_df.loc[:, key_cols + [c for c in view_df.columns if c not in key_cols]], use_container_width=True)

    st.download_button(
        "Download RCA evidence CSV",
        data=_df_to_csv_bytes(view_df),
        file_name="rca_evidence.csv",
        mime="text/csv",
        key="download_rca",
    )

    if "explanation" in view_df.columns and not view_df.empty:
        st.markdown("**Case Explanation**")
        case_labels = view_df.apply(
            lambda r: f"{r.get('psf', 'NA')} | {r.get('quarter_code', 'NA')}",
            axis=1,
        ).tolist()
        selected_label = st.selectbox("Select case", options=case_labels, index=0, key="rca_case_select")
        selected_idx = case_labels.index(selected_label)
        selected_explanation = str(view_df.iloc[selected_idx]["explanation"])
        st.text_area("Explanation", value=selected_explanation, height=320)
        selected_row = view_df.iloc[selected_idx]
        _render_ct_simulation_detail(selected_row)


def _render_results(result: Phase1PipelineResult) -> None:
    """Render all output tables from the Phase 1 run."""

    st.success("Phase 1 pipeline completed successfully.")
    _render_ingestion_summary(result)

    tabs = st.tabs(
        [
            "Canonical Detail",
            "SOIC Summary",
            "COWOS Summary",
            "Quarterly Summary",
            "Comparison",
            "RCA",
        ]
    )

    with tabs[0]:
        _render_dataframe_block(
            title="Canonical detail",
            df=result.canonical_detail,
            csv_name="canonical_detail.csv",
            key_prefix="canonical",
        )

    with tabs[1]:
        _render_dataframe_block(
            title="SOIC grouped",
            df=result.soic_grouped,
            csv_name="soic_grouped.csv",
            key_prefix="soic_grouped",
        )
        _render_dataframe_block(
            title="SOIC pivot",
            df=result.soic_pivot,
            csv_name="soic_pivot.csv",
            key_prefix="soic_pivot",
        )

    with tabs[2]:
        _render_dataframe_block(
            title="COWOS grouped",
            df=result.cowos_grouped,
            csv_name="cowos_grouped.csv",
            key_prefix="cowos_grouped",
        )
        _render_dataframe_block(
            title="COWOS pivot",
            df=result.cowos_pivot,
            csv_name="cowos_pivot.csv",
            key_prefix="cowos_pivot",
        )

    with tabs[3]:
        _render_dataframe_block(
            title="Quarterly grouped",
            df=result.quarterly_grouped,
            csv_name="quarterly_grouped.csv",
            key_prefix="quarterly_grouped",
        )
        _render_dataframe_block(
            title="Quarterly pivot display",
            df=result.quarterly_pivot_display,
            csv_name="quarterly_pivot_display.csv",
            key_prefix="quarterly_pivot",
        )

    with tabs[4]:
        _render_comparison_table(result.comparison)

    with tabs[5]:
        _render_rca_table(result)


def main() -> None:
    """Render Streamlit interface and run pipeline on user input."""

    st.title("MI Report Comparison - Phase 1")
    st.caption("Upload two Excel reports to standardize, summarize, and compare demand deltas.")

    with st.expander("What this app does", expanded=False):
        st.markdown(
            "- Standardizes both reports into a canonical schema\n"
            "- Builds SOIC and COWOS monthly summaries\n"
            "- Builds quarterly demand summary and display columns (2H'25, CY26)\n"
            "- Compares old vs new quarterly demand and flags material changes\n"
            "- Keeps Phase 2 RCA fields for later analysis"
        )
        st.markdown("**Required canonical columns after rename:**")
        st.code("\n".join(REQUIRED_PHASE1_COLUMNS))

    with st.sidebar:
        st.header("Run Settings")
        threshold_pct = st.slider(
            "Material delta threshold (%)",
            min_value=1.0,
            max_value=20.0,
            value=float(DEFAULT_DELTA_THRESHOLD * 100),
            step=0.5,
            help="Rows are flagged when abs(delta_pct) exceeds this threshold.",
        )

        old_report_name = st.text_input("Old report label", value="old_report")
        new_report_name = st.text_input("New report label", value="new_report")

    col_left, col_right = st.columns(2)
    with col_left:
        old_file = st.file_uploader(
            "Upload OLD report (.xlsx/.xlsm/.xls)",
            type=["xlsx", "xlsm", "xls"],
            key="old_file",
        )
    with col_right:
        new_file = st.file_uploader(
            "Upload NEW report (.xlsx/.xlsm/.xls)",
            type=["xlsx", "xlsm", "xls"],
            key="new_file",
        )

    old_sheet = None
    new_sheet = None

    if old_file is not None:
        try:
            old_sheets = _list_excel_sheets(old_file.getvalue())
            old_sheet = st.selectbox("OLD report sheet", options=old_sheets, index=0)
        except Exception as exc:
            st.error(f"Unable to read OLD report sheets: {exc}")
            return

    if new_file is not None:
        try:
            new_sheets = _list_excel_sheets(new_file.getvalue())
            new_sheet = st.selectbox("NEW report sheet", options=new_sheets, index=0)
        except Exception as exc:
            st.error(f"Unable to read NEW report sheets: {exc}")
            return

    can_run = bool(old_file and new_file and old_sheet and new_sheet)
    run_clicked = st.button("Run Phase 1 Summary", type="primary", disabled=not can_run)

    if run_clicked:
        try:
            with st.spinner("Processing reports..."):
                old_bytes = old_file.getvalue()
                new_bytes = new_file.getvalue()

                old_raw = _read_excel_sheet(old_bytes, old_sheet)
                new_raw = _read_excel_sheet(new_bytes, new_sheet)

                result = run_phase1_pipeline(
                    old_raw_df=old_raw,
                    new_raw_df=new_raw,
                    old_report_name=old_report_name.strip() or "old_report",
                    new_report_name=new_report_name.strip() or "new_report",
                    old_source_file=old_file.name,
                    new_source_file=new_file.name,
                    threshold=threshold_pct / 100.0,
                )
                st.session_state["phase1_result"] = result
                st.session_state.pop("phase2_rca_result", None)
                st.session_state.pop("rca_case_select", None)

        except SchemaValidationError as exc:
            st.error(f"Schema validation error: {exc}")
            return
        except Exception as exc:
            st.exception(exc)
            return

    if "phase1_result" in st.session_state:
        _render_results(st.session_state["phase1_result"])


if __name__ == "__main__":
    main()
