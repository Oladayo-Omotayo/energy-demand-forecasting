"""EDA, seasonality analysis and rolling-origin forecast backtest.

Backtest design (all models, identical conditions):
  * Target: daily mean National Demand (MW), GB.
  * Origins: every 7 days through 2025 (first origin 2024-12-31); each
    origin forecasts the next 7 days (horizons 1-7).
  * Models refit at every origin on data up to that origin (expanding
    window; ETS uses the most recent 364 days for speed/stability).
  * Models: seasonal-naive (same day last week), ETS/Holt-Winters
    (weekly seasonality), HistGradientBoosting with calendar + lag features.
  * Features only use information available at the origin (lags >= 7 days),
    so there is no leakage; actual temperature is excluded for that reason.

Outputs: figures/*.svg and results/metrics.json (real, computed numbers).

Usage:  python -m src.analysis
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from src.features import FEATURES, daily_demand, load_half_hourly, load_temperature, make_features

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"
TEST_YEAR = 2025
MODELS = ["seasonal_naive", "ets", "gradient_boosting"]
LABELS = {"seasonal_naive": "Seasonal naive (lag 7)", "ets": "ETS (Holt-Winters)", "gradient_boosting": "Gradient boosting"}
plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})


def metrics(actual: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - actual
    return {
        "mae_mw": float(np.mean(np.abs(err))),
        "rmse_mw": float(np.sqrt(np.mean(err**2))),
        "mape_pct": float(np.mean(np.abs(err / actual)) * 100),
        "bias_mw": float(np.mean(err)),
    }


def backtest(feat: pd.DataFrame) -> pd.DataFrame:
    """Weekly rolling-origin, 7-day-ahead forecasts across TEST_YEAR."""
    feat = feat.set_index("date")
    first_origin = pd.Timestamp(f"{TEST_YEAR - 1}-12-31")
    origins = pd.date_range(first_origin, f"{TEST_YEAR}-12-24", freq="7D")
    rows = []
    for origin in origins:
        targets = pd.date_range(origin + pd.Timedelta(days=1), periods=7, freq="D")
        targets = targets[targets.year == TEST_YEAR]
        if len(targets) == 0:
            continue
        train = feat.loc[:origin].dropna(subset=FEATURES)
        test = feat.loc[targets]

        gbm = HistGradientBoostingRegressor(
            max_iter=150, learning_rate=0.06, max_leaf_nodes=15,
            min_samples_leaf=15, l2_regularization=0.1, random_state=42,
        ).fit(train[FEATURES], train["mean_nd_mw"])

        ets_series = feat.loc[:origin, "mean_nd_mw"].iloc[-364:]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ets_fit = ExponentialSmoothing(
                ets_series, trend="add", damped_trend=True,
                seasonal="add", seasonal_periods=7,
            ).fit(optimized=True, use_brute=False)
        ets_pred = np.asarray(ets_fit.forecast(7))[: len(targets)]

        preds = {
            "seasonal_naive": test["lag7"].to_numpy(),
            "ets": ets_pred,
            "gradient_boosting": gbm.predict(test[FEATURES]),
        }
        for h, day in enumerate(targets, start=1):
            row = {"origin": origin, "date": day, "horizon": h, "actual": float(test.loc[day, "mean_nd_mw"])}
            row.update({m: float(preds[m][h - 1]) for m in MODELS})
            rows.append(row)
        print(f"origin {origin.date()} done")
    return pd.DataFrame(rows)


def seasonality_stats(half_hourly: pd.DataFrame, daily: pd.DataFrame) -> dict:
    hh = half_hourly.copy()
    hh["hour"] = (hh["SETTLEMENT_PERIOD"] - 1) / 2
    profile = hh.groupby("hour")["nd_mw"].mean()
    daily = daily.copy()
    daily["dow"] = daily["date"].dt.day_name()
    daily["month"] = daily["date"].dt.month
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    by_dow = daily.groupby("dow")["mean_nd_mw"].mean().reindex(dow_order)
    by_month = daily.groupby("month")["mean_nd_mw"].mean()
    weekday = daily[daily["date"].dt.dayofweek < 5]["mean_nd_mw"].mean()
    weekend = daily[daily["date"].dt.dayofweek >= 5]["mean_nd_mw"].mean()
    return {
        "mean_daily_nd_mw": float(daily["mean_nd_mw"].mean()),
        "peak_half_hourly_nd_mw": float(half_hourly["nd_mw"].max()),
        "peak_timestamp": str(half_hourly.loc[half_hourly["nd_mw"].idxmax(), "timestamp"]),
        "intraday_trough_hour": float(profile.idxmin()),
        "intraday_peak_hour": float(profile.idxmax()),
        "intraday_peak_to_trough_mw": float(profile.max() - profile.min()),
        "by_day_of_week_mw": {k: float(v) for k, v in by_dow.items()},
        "weekend_vs_weekday_pct": float((weekend / weekday - 1) * 100),
        "by_month_mw": {int(k): float(v) for k, v in by_month.items()},
        "winter_vs_summer_pct": float(
            (by_month.loc[[12, 1, 2]].mean() / by_month.loc[[6, 7, 8]].mean() - 1) * 100
        ),
    }


def temperature_stats(daily: pd.DataFrame, temp: pd.DataFrame) -> dict:
    df = daily.merge(temp, on="date", how="inner").dropna(subset=["temp_c"])
    df["hdd"] = (15.5 - df["temp_c"]).clip(lower=0)  # heating degree days, base 15.5C
    cold = df[df["temp_c"] < 15.5]
    slope, intercept = np.polyfit(cold["temp_c"], cold["mean_nd_mw"], 1)
    return {
        "days": int(len(df)),
        "corr_temp_demand_all": float(df["temp_c"].corr(df["mean_nd_mw"])),
        "corr_hdd_demand": float(df["hdd"].corr(df["mean_nd_mw"])),
        "corr_temp_demand_below_15_5c": float(cold["temp_c"].corr(cold["mean_nd_mw"])),
        "slope_mw_per_degC_below_15_5c": float(slope),
        "intercept_mw": float(intercept),
    }


# ---------------------------------------------------------------- figures
def fig_daily_series(daily: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(daily["date"], daily["mean_nd_mw"] / 1000, lw=0.5, alpha=0.55, label="Daily mean ND")
    ax.plot(daily["date"], daily["mean_nd_mw"].rolling(28).mean() / 1000, lw=1.8, label="28-day rolling mean")
    ax.set_ylabel("National Demand (GW)")
    ax.set_title("GB daily mean National Demand, 2021-2025 (NESO Historic Demand Data)")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout(); fig.savefig(FIGURES / "daily_demand.svg"); plt.close(fig)


def fig_seasonality(half_hourly: pd.DataFrame, daily: pd.DataFrame) -> None:
    hh = half_hourly.copy()
    hh["hour"] = (hh["SETTLEMENT_PERIOD"] - 1) / 2
    hh["season"] = hh["date"].dt.month.map(
        lambda m: "Winter (Dec-Feb)" if m in (12, 1, 2) else "Summer (Jun-Aug)" if m in (6, 7, 8) else "Spring/autumn"
    )
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for season, grp in hh.groupby("season"):
        axes[0].plot(grp.groupby("hour")["nd_mw"].mean() / 1000, label=season)
    axes[0].set_xlabel("Hour of day"); axes[0].set_ylabel("Mean ND (GW)")
    axes[0].set_title("Intraday profile by season"); axes[0].legend(frameon=False, fontsize=8)

    dow = daily.assign(dow=daily["date"].dt.dayofweek).groupby("dow")["mean_nd_mw"].mean() / 1000
    axes[1].bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], dow)
    axes[1].set_ylabel("Mean daily ND (GW)"); axes[1].set_title("Weekly seasonality")

    monthly = daily.assign(month=daily["date"].dt.month).groupby("month")["mean_nd_mw"].mean() / 1000
    axes[2].bar(monthly.index, monthly)
    axes[2].set_xticks(range(1, 13)); axes[2].set_xlabel("Month")
    axes[2].set_ylabel("Mean daily ND (GW)"); axes[2].set_title("Annual seasonality")
    fig.tight_layout(); fig.savefig(FIGURES / "seasonality.svg"); plt.close(fig)


def fig_temperature(daily: pd.DataFrame, temp: pd.DataFrame) -> None:
    df = daily.merge(temp, on="date", how="inner").dropna(subset=["temp_c"])
    bins = pd.cut(df["temp_c"], bins=np.arange(-5, 31, 2.5))
    binned = df.groupby(bins, observed=True).agg(t=("temp_c", "mean"), nd=("mean_nd_mw", "mean"))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.scatter(df["temp_c"], df["mean_nd_mw"] / 1000, s=4, alpha=0.25, label="Daily observations")
    ax.plot(binned["t"], binned["nd"] / 1000, "o-", color="crimson", lw=2, label="Mean in 2.5C bins")
    ax.axvline(15.5, ls="--", color="grey", label="15.5C heating threshold")
    ax.set_xlabel("Mean temperature, London/Manchester/Glasgow average (C)")
    ax.set_ylabel("Daily mean ND (GW)")
    ax.set_title("Temperature vs GB electricity demand, 2021-2025")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "temperature_vs_demand.svg"); plt.close(fig)


def fig_forecast(bt: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=False)
    ax = axes[0]
    ax.plot(bt["date"], bt["actual"] / 1000, color="black", lw=1.4, label="Actual")
    for model in MODELS:
        ax.plot(bt["date"], bt[model] / 1000, lw=0.9, alpha=0.8, label=LABELS[model])
    ax.set_ylabel("Daily mean ND (GW)")
    ax.set_title(f"{TEST_YEAR} backtest: 7-day-ahead forecasts from weekly origins")
    ax.legend(frameon=False, ncol=4, fontsize=8)

    ax = axes[1]
    for model in MODELS:
        mae_by_h = bt.groupby("horizon").apply(
            lambda g: np.mean(np.abs(g[model] - g["actual"])), include_groups=False
        )
        ax.plot(mae_by_h.index, mae_by_h / 1000, "o-", label=LABELS[model])
    ax.set_xlabel("Forecast horizon (days ahead)"); ax.set_ylabel("MAE (GW)")
    ax.set_xticks(range(1, 8)); ax.set_title("Error growth with horizon")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "forecast_backtest.svg"); plt.close(fig)


def main() -> None:
    FIGURES.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
    half_hourly, quality = load_half_hourly()
    daily = daily_demand(half_hourly)
    quality["missing_days_interpolated"] = daily.attrs["missing_days"]
    temp = load_temperature()
    print("Data quality:", json.dumps(quality, indent=2))

    feat = make_features(daily)
    bt = backtest(feat)
    bt.to_csv(RESULTS / "backtest_predictions.csv", index=False)

    results = {
        "data_quality": quality,
        "seasonality": seasonality_stats(half_hourly, daily),
        "temperature": temperature_stats(daily, temp),
        "backtest": {
            "design": f"Weekly rolling origins in {TEST_YEAR}, 7-day-ahead, refit each origin",
            "origins": int(bt["origin"].nunique()),
            "forecast_days": int(len(bt)),
            "evaluation_period": [str(bt["date"].min().date()), str(bt["date"].max().date())],
            "models": {m: metrics(bt["actual"].to_numpy(), bt[m].to_numpy()) for m in MODELS},
            "mae_by_horizon_mw": {
                m: {int(h): float(np.mean(np.abs(g[m] - g["actual"])))
                    for h, g in bt.groupby("horizon")}
                for m in MODELS
            },
        },
    }
    base = results["backtest"]["models"]["seasonal_naive"]["mae_mw"]
    for m in MODELS:
        results["backtest"]["models"][m]["mae_improvement_vs_naive_pct"] = float(
            (1 - results["backtest"]["models"][m]["mae_mw"] / base) * 100
        )
    (RESULTS / "metrics.json").write_text(json.dumps(results, indent=2))

    fig_daily_series(daily)
    fig_seasonality(half_hourly, daily)
    fig_temperature(daily, temp)
    fig_forecast(bt)
    print(json.dumps(results["backtest"]["models"], indent=2))
    print(f"Wrote {RESULTS / 'metrics.json'} and figures to {FIGURES}/")


if __name__ == "__main__":
    main()
