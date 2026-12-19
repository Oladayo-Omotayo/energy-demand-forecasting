"""Azure ML scheduled-retraining pipeline — READY-TO-RUN SKETCH, NOT RUN LIVE.

This shows how the local backtest/training code in ``src/`` would be put on
a weekly retraining schedule in Azure Machine Learning (SDK v2,
``azure-ai-ml``). It has not been executed against a live Azure workspace
for this portfolio project; it is written to run unchanged once the
environment variables below point at a real workspace.

Required environment variables:
    AZURE_SUBSCRIPTION_ID, AZURE_RESOURCE_GROUP, AZURE_WORKSPACE_NAME
Optional:
    AZURE_COMPUTE_NAME   (default: "cpu-cluster")
    RETRAIN_CRON         (default: "0 6 * * 1" — Mondays 06:00 UTC, after the
                          weekend demand pattern is in; NESO historic data
                          is published ~21 days in arrears, so in production
                          the ingest step would pull the Elexon BMRS
                          demand-outturn API for fresher data instead)

Usage (with an Azure workspace + `pip install -r requirements-azure.txt`):
    python azure/submit_pipeline.py            # submit one pipeline run
    python azure/submit_pipeline.py --schedule # also create the weekly schedule
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def get_client():
    from azure.ai.ml import MLClient
    from azure.identity import DefaultAzureCredential

    missing = [v for v in ("AZURE_SUBSCRIPTION_ID", "AZURE_RESOURCE_GROUP", "AZURE_WORKSPACE_NAME")
               if not os.environ.get(v)]
    if missing:
        raise SystemExit(f"Set these environment variables first: {', '.join(missing)}")
    return MLClient(
        DefaultAzureCredential(),
        os.environ["AZURE_SUBSCRIPTION_ID"],
        os.environ["AZURE_RESOURCE_GROUP"],
        os.environ["AZURE_WORKSPACE_NAME"],
    )


def build_pipeline(compute: str):
    """Two-component pipeline: ingest fresh demand data -> retrain + backtest."""
    from azure.ai.ml import Input, Output, dsl
    from azure.ai.ml import command as ml_command

    environment = "azureml:energy-demand-env:1"  # built from azure/environment.yml

    ingest = ml_command(
        name="ingest_demand",
        display_name="Download NESO historic demand + Open-Meteo temperature",
        code=str(ROOT),
        command="python -m src.download_data --years 2021 2022 2023 2024 2025 2026 "
                "&& cp -r data/raw ${{outputs.raw_data}}",
        environment=environment,
        compute=compute,
        outputs={"raw_data": Output(type="uri_folder")},
    )
    train = ml_command(
        name="retrain_and_backtest",
        display_name="Rolling-origin backtest (naive vs ETS vs gradient boosting)",
        code=str(ROOT),
        command="mkdir -p data && cp -r ${{inputs.raw_data}} data/raw "
                "&& python -m src.analysis && cp -r results figures ${{outputs.report}}",
        environment=environment,
        compute=compute,
        inputs={"raw_data": Input(type="uri_folder")},
        outputs={"report": Output(type="uri_folder")},
    )

    @dsl.pipeline(name="energy_demand_retraining", description="Weekly demand-forecast retraining")
    def pipeline():
        raw = ingest()
        return {"report": train(raw_data=raw.outputs.raw_data).outputs.report}

    return pipeline()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", action="store_true",
                        help="Also register a recurring schedule (RETRAIN_CRON)")
    args = parser.parse_args()

    client = get_client()
    compute = os.environ.get("AZURE_COMPUTE_NAME", "cpu-cluster")
    job = build_pipeline(compute)

    if args.schedule:
        from azure.ai.ml.entities import CronTrigger, JobSchedule

        schedule = JobSchedule(
            name="energy-demand-weekly-retrain",
            trigger=CronTrigger(expression=os.environ.get("RETRAIN_CRON", "0 6 * * 1"),
                                time_zone="UTC"),
            create_job=job,
        )
        client.schedules.begin_create_or_update(schedule).result()
        print("Weekly retraining schedule registered.")
    else:
        submitted = client.jobs.create_or_update(job)
        print(f"Pipeline submitted: {submitted.name} — {submitted.studio_url}")


if __name__ == "__main__":
    main()
