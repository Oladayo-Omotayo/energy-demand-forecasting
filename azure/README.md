# Azure ML scheduled retraining (sketch — not run live)

`submit_pipeline.py` shows how this project would run in **Azure Machine
Learning** on a weekly retraining schedule. It is written against the
Azure ML SDK v2 (`azure-ai-ml`) and is ready to run against a real
workspace, but it has **not** been executed live for this portfolio
project — no Azure resources were created and no results here come from
Azure. All reported metrics come from the local run of `src/analysis.py`.

## Design

```
CronTrigger (Mon 06:00 UTC)
        │
        ▼
┌──────────────────┐     ┌────────────────────────┐
│ ingest_demand    │ ──▶ │ retrain_and_backtest   │
│ src.download_data│     │ src.analysis           │
│ (NESO + weather) │     │ naive vs ETS vs GBM,   │
└──────────────────┘     │ metrics.json + figures │
                         └────────────────────────┘
```

- **Compute:** a small CPU cluster (`AZURE_COMPUTE_NAME`, default
  `cpu-cluster`) — the workload is ~90k half-hourly rows, so no GPU.
- **Environment:** `environment.yml` pins the same packages as
  `requirements.txt`; register it once as `energy-demand-env:1`.
- **Config:** subscription / resource group / workspace come from
  environment variables; credentials via `DefaultAzureCredential`
  (managed identity in Azure, `az login` locally). No secrets in code.
- **Schedule:** `CronTrigger` via `JobSchedule`, expression overridable
  with `RETRAIN_CRON`.
- **Production note:** NESO historic demand is published ~21 days in
  arrears, so a live system would swap the ingest step for the Elexon
  BMRS demand-outturn API (also open, no key) and add a weather-forecast
  feed so temperature could become a legitimate forecast feature.
  Model registration / endpoint deployment would follow the same
  pattern as a `client.models.create_or_update(...)` step after the
  backtest gate (e.g. only register if MAE beats the seasonal-naive
  baseline by a set margin).

## To run it for real

```bash
pip install -r requirements-azure.txt
export AZURE_SUBSCRIPTION_ID=... AZURE_RESOURCE_GROUP=... AZURE_WORKSPACE_NAME=...
az login
python azure/submit_pipeline.py            # one-off pipeline run
python azure/submit_pipeline.py --schedule # weekly retraining schedule
```
