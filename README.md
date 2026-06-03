# MI_REPORT Phase 1 Pipeline

Deterministic pandas-based pipeline for:
- loading two reports,
- standardizing into canonical schema,
- generating SOIC/COWOS monthly summaries,
- generating quarterly demand summary,
- comparing old vs new quarterly demand,
- flagging material changes (`abs(delta_pct) > threshold`) plus `new/dropped` structural changes.

## Folder Structure

- `src/config.py`: constants and schema config
- `src/schema.py`: header matching and schema error helpers
- `src/io_utils.py`: Excel loading + ingestion summary
- `src/transforms.py`: normalization, rename, validation, standardization
- `src/summaries.py`: grouped and pivot summary builders
- `src/compare.py`: full-outer quarterly comparison
- `src/pipeline.py`: reusable end-to-end Phase 1 orchestration
- `src/rca_*.py`: Phase 2 deterministic RCA engine modules
- `src/demo.py`: in-memory end-to-end runnable demo
- `src/demo_rca.py`: in-memory Phase 2 RCA demo
- `src/streamlit_app.py`: Streamlit upload UI for Phase 1 reports
- `tests/test_pipeline.py`: unit tests for key edge cases
- `tests/test_rca.py`: unit tests for RCA engine shape and scoring coverage

## Install

```bash
python3 -m pip install -r requirements.txt
```

## Run Streamlit App

```bash
streamlit run app.py
```

## Snowflake Deploy

- Snowflake deployment runbook: `docs/snowflake_deploy.md`
- Snowflake CLI project config: `snowflake.yml`
- Snowflake Streamlit dependencies: `environment.yml`
- Required grants script: `sql/streamlit_prereqs.sql`

## Run Demo

```bash
python3 -m src.demo
```

## Run RCA Demo

```bash
python3 -m src.demo_rca
```

## Run Tests

```bash
python3 -m unittest discover -s tests -p "test_*.py"
```

## Validation Notes

- Required columns are validated **after** canonical rename.
- Missing required columns fail fast via `SchemaValidationError`.
- Placeholder cells (`-`, blank, whitespace-only) are coerced to nulls before type conversion.
- Quarter/month/week codes are coerced to nullable integer dtype for deterministic sorting and joins.
- Pivot outputs fill missing cells with `0`.

## Comparison Flag Policy

- Comparable rows (`old_demand != 0`): `flag_gt_5pct = abs(delta_pct) > threshold`
- Structural rows (`new` or `dropped`): `flag_gt_5pct = True` (explicit RCA follow-up)
- `old=0,new=0`: `change_type=no_change`, not flagged

## Streamlit UX Notes

- Upload old/new Excel files and select sheet names per report.
- Configure material threshold from the sidebar.
- Review outputs in tabs (canonical, SOIC, COWOS, quarterly, comparison, RCA).
- Download each output table as CSV directly from the app.

## Phase 2 Extension Points

- Use retained RCA columns in canonical detail for attribution logic.
- Add RCA explainability module after `compare_quarterly_demand` output.
- Keep grouped outputs as computational inputs; keep pivot outputs presentation-only.
