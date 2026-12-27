# Forecasting Britain's Electricity Demand

## In plain English

**The problem.** Every day, someone has to decide how much electricity Britain
will need next week — how much power to buy, which power stations to run, and
how much to budget for energy. Guess too low and supply gets tight and
expensive; guess too high and money is wasted on power nobody uses. The same
problem faces any large energy user: a factory, a hospital, a council or a
retail chain planning its energy costs and staffing.

**The data.** Five years of real, official records of how much electricity
Great Britain actually used, measured every half hour from 2021 to 2025
(87,648 readings), published free of charge by the National Energy System
Operator (NESO). I combined this with daily temperatures for London,
Manchester and Glasgow from the open weather archive Open-Meteo. No data is
stored in this repository — a script downloads it fresh from the source.

**What I did, step by step:**

1. **Collected the data** automatically from the official open sources above.
2. **Cleaned and summarised it** — checked for gaps and duplicates (there were
   none), handled the clock-change days and the inconsistent date formats
   between year files, and turned the half-hourly readings into one
   easy-to-read value per day.
3. **Looked for patterns** — how demand changes through the day, across the
   week, across the seasons, and with temperature.
4. **Built three forecasting methods and tested them fairly** — each week
   through 2025, every method had to predict the following seven days using
   only data from before each origin (in live use, NESO publication lag would also need handling), and its predictions were then
   checked against what really happened. This was repeated 52 times, so the
   results below cover a full year of genuine out-of-sample forecasts.
5. **Compared the methods against a simple rule of thumb** ("next Tuesday will
   look like last Tuesday") so it is clear whether the smarter methods
   actually earn their keep.

![Workflow](figures/workflow.svg)

**What I found.**

- Electricity demand is strongly patterned. It peaks in the early evening
  (around 18:00) and bottoms out at about 04:30 — a swing of roughly
  12.6 GW, nearly half of average demand. Weekends use about **11% less**
  electricity than weekdays, and winter days use about **36% more** than
  summer days.
- Temperature matters a lot: colder days mean more heating and more demand.
  Below about 15.5 °C, every extra degree of cold adds roughly **0.8 GW** of
  demand — about the output of a large power station, per degree.
- The best forecasting method (a machine-learning model that learns from the
  calendar, bank holidays and recent demand) predicted each day of the week
  ahead to within about **1.4 GW on average — roughly 5% of daily demand**.
  That is **24% more accurate** than the "same as last week" rule of thumb,
  and also beat a well-established statistical forecasting method (ETS),
  which was 19% better than the rule of thumb.

**What this means for a business or client decision.** A 24% cut in forecast
error is real money: less power bought at short notice at premium prices,
less paid for energy that goes unused, and tighter, more confident budgets
for the week ahead. The patterns found also translate directly into planning
decisions — for example, scheduling energy-hungry work away from winter
weekday evenings, and expecting demand (and prices) to jump during cold
snaps. The same approach — clean the data, understand the patterns, test
forecasts honestly against a simple baseline before trusting them — applies
to sales, staffing, stock or any other quantity a business needs to predict.

![Forecast test through 2025](figures/forecast_backtest.svg)

---

## Technical detail

### Data sources and licences

| Source | What | Licence |
|---|---|---|
| [NESO Open Data Portal — Historic Demand Data](https://www.neso.energy/data-portal) (CKAN API: `api.neso.energy`) | Half-hourly GB National Demand (ND, MW), settlement periods, 2021–2025, one CSV per year | [NESO Open Data Licence](https://www.neso.energy/data-portal/ngeso-open-licence) |
| [Open-Meteo Historical Weather API](https://open-meteo.com) (ERA5 reanalysis) | Daily mean 2 m temperature, London / Manchester / Glasgow averaged as a GB proxy | CC BY 4.0 |

Both download **without an account or API key** (`src/download_data.py`
queries the NESO CKAN API at runtime rather than hard-coding resource URLs).
Raw files land in `data/raw/` and are git-ignored — **no data is committed**.

Data quality (computed, see `results/metrics.json`): 87,648 half-hourly rows,
2021-01-01 to 2025-12-31 (1,826 days), zero duplicates, zero missing or
non-positive ND values, zero missing days. Ten days have 46/50 settlement
periods (clock changes). One real cleaning trap: the date format differs by
year file (`01-JAN-2024`, `01-Jan-23`, ISO `2025-01-01`) — each format is
parsed explicitly, because a blanket `dayfirst=True` silently swaps
month/day in the ISO dates.

### Approach

- **Target:** daily mean National Demand (MW).
- **Seasonality analysis:** intraday profile by season, day-of-week and
  month effects, temperature relationship (correlation with heating degree
  days, base 15.5 °C, is 0.81).
- **Backtest design:** rolling-origin evaluation through 2025 — 52 weekly
  origins, each forecasting horizons 1–7 days (364 forecast days,
  2025-01-01 to 2025-12-30), models refit at every origin on data up to
  that origin only. All features use lags ≥ 7 days, so nothing leaks from
  the forecast week; actual temperature is deliberately **excluded** as a
  feature (in production it would need to come from a weather forecast)
  and used for exploratory analysis only.
- **Models:** (1) seasonal-naive baseline (same day last week);
  (2) ETS / Holt-Winters with damped trend and weekly seasonality
  (statsmodels, most recent 364 days); (3) `HistGradientBoostingRegressor`
  (scikit-learn) with calendar features (day of week, month, weekend,
  England & Wales bank holidays, annual Fourier terms), lags
  (7/14/21/28/364 days) and rolling means/std ending 7 days before the
  target day.

### Results (real, from `results/metrics.json`)

| Model | MAE (MW) | RMSE (MW) | MAPE | MAE vs baseline |
|---|---:|---:|---:|---:|
| Seasonal naive (baseline) | 1,832 | 2,412 | 6.90% | — |
| ETS (Holt-Winters) | 1,488 | 2,090 | 5.72% | −18.8% |
| Gradient boosting | **1,386** | **1,746** | **5.24%** | **−24.3%** |

Mean daily ND over 2021–2025 was 26,693 MW; the highest half-hourly ND was
46,433 MW (2021-01-07 17:00). ETS is most accurate at horizon 1
(MAE 865 MW) but degrades faster; gradient boosting is the most consistent
across horizons 1–7 (1,166–1,538 MW). Full per-horizon errors are in
`results/metrics.json`; every individual forecast is in
`results/backtest_predictions.csv`.

![Daily demand 2021–2025](figures/daily_demand.svg)
![Seasonality](figures/seasonality.svg)
![Temperature vs demand](figures/temperature_vs_demand.svg)

### Azure Machine Learning

[`azure/`](azure/) contains a ready-to-run sketch of this project as a
**scheduled retraining pipeline in Azure Machine Learning** (SDK v2,
`azure-ai-ml`): a weekly `CronTrigger` schedule runs an ingest component
(`src/download_data.py`) followed by a retrain/backtest component
(`src/analysis.py`) on a CPU cluster, with subscription/resource-group/
workspace supplied via environment variables and credentials via
`DefaultAzureCredential`. It is written to run unchanged against a real
workspace but has **not been run live** — no Azure resources were created
and all results above come from the local run. See
[`azure/README.md`](azure/README.md); Azure-only dependencies are in
`requirements-azure.txt`.

### How to run

```bash
pip install -r requirements.txt
python -m src.download_data   # downloads NESO demand + Open-Meteo temperature
python -m src.analysis        # EDA, backtest, figures/*.svg, results/metrics.json
```

### Limitations

- Daily mean demand only — intraday (half-hourly) forecasting, which grid
  operators ultimately need, is future work.
- Temperature is a three-city average, not population-weighted, and is not
  used as a forecast feature (no weather-forecast feed), so cold-snap weeks
  are where errors concentrate.
- Bank holidays are England & Wales only; Scotland's differ slightly.
- NESO historic demand is published ~21 days in arrears, so a live system
  would ingest the Elexon BMRS demand-outturn API instead (also open).
- One backtest year (2025); hyperparameters were fixed a priori, not tuned
  on the test year.

### Author

**Oladayo Omotayo** — MSc Data Science, University of Aberdeen.
GitHub: [Oladayo-Omotayo](https://github.com/Oladayo-Omotayo)
