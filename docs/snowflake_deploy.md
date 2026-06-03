# Snowflake Deployment Guide (MI RCA Streamlit)

This repo is configured to deploy a Streamlit app to Snowflake using:
- Role: `SCO_ADMIN_DEV`
- Database: `SCO_DEV`
- Schema: `JZ`
- Stage: `MI_RCA`
- Warehouse: `XSAMLL_STREAMLIT_WH`
- App object name: `MI_RCA_APP`

## 1) Pre-Deployment Checklist

1. Confirm role and object context:
   - Role: `SCO_ADMIN_DEV`
   - DB/Schema: `SCO_DEV.JZ`
2. Confirm warehouse exists and is usable:
   - `XSAMLL_STREAMLIT_WH`
3. Confirm stage exists:
   - `SCO_DEV.JZ.MI_RCA`
4. Apply required grants from [`sql/streamlit_prereqs.sql`](../sql/streamlit_prereqs.sql).

## 2) Files Used for Deploy

- [`snowflake.yml`](../snowflake.yml): Snowflake CLI project/entity definition.
- [`environment.yml`](../environment.yml): Snowflake Streamlit runtime dependencies.
- `app.py` + `src/**`: Streamlit application code.

## 3) Preferred Deploy Path (Snowflake CLI)

### 3.1 Configure connection (one-time)

```bash
snow connection add mi_rca_dev
```

Use your Snowflake account/user/auth details when prompted.

### 3.2 Verify connection

```bash
snow connection test --connection mi_rca_dev
```

### 3.3 Deploy app

From repo root:

```bash
snow streamlit deploy mi_rca_streamlit --replace --connection mi_rca_dev
```

This uses `snowflake.yml` and uploads artifacts from the `artifacts` list.

### 3.4 Validate deployment

```sql
USE ROLE SCO_ADMIN_DEV;
USE DATABASE SCO_DEV;
USE SCHEMA JZ;
SHOW STREAMLITS IN SCHEMA SCO_DEV.JZ;
DESCRIBE STREAMLIT SCO_DEV.JZ.MI_RCA_APP;
```

Open Snowsight and launch `SCO_DEV.JZ.MI_RCA_APP`.

## 4) SQL Fallback Path (Manual)

If you need a direct SQL creation path:

```sql
USE ROLE SCO_ADMIN_DEV;
USE DATABASE SCO_DEV;
USE SCHEMA JZ;
USE WAREHOUSE XSAMLL_STREAMLIT_WH;

CREATE OR REPLACE STREAMLIT SCO_DEV.JZ.MI_RCA_APP
  ROOT_LOCATION = '@SCO_DEV.JZ.MI_RCA'
  MAIN_FILE = 'app.py'
  QUERY_WAREHOUSE = XSAMLL_STREAMLIT_WH
  TITLE = 'MI RCA Streamlit';
```

Note: For manual SQL path, app files must already exist in stage `@SCO_DEV.JZ.MI_RCA`.

## 5) Dependency Management

Dependencies are controlled by [`environment.yml`](../environment.yml). Keep it aligned with app imports:
- `streamlit`
- `pandas`
- `numpy`
- `openpyxl`

Best practice:
- Pin major/minor versions (`x.y.*`) for reproducibility.
- Update dependencies in small increments and redeploy.

## 6) Operational Best Practices

1. Deploy from tagged commits for traceability.
2. Use `--replace` only from approved branches.
3. Keep role privileges minimal (DB/Schema usage, create streamlit, stage read/write, warehouse usage).
4. Grant app usage separately to viewer roles after smoke test.

## 7) Viewer Access (Post-Deploy)

Grant app usage to consumer roles after validation:

```sql
GRANT USAGE ON STREAMLIT SCO_DEV.JZ.MI_RCA_APP TO ROLE <VIEWER_ROLE>;
```

## 8) Troubleshooting

- App not listed: verify `CREATE STREAMLIT` on schema and correct DB/schema context.
- Startup package errors: verify `environment.yml` package versions.
- Warehouse errors: verify `USAGE` on `XSAMLL_STREAMLIT_WH` and warehouse state.
- Stage/artifact errors: verify `READ, WRITE` on stage `SCO_DEV.JZ.MI_RCA`.
